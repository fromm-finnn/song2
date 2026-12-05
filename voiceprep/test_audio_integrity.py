"""Synthetic PCM and AAC regressions only. Never read user recordings."""
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
import soundfile as sf

from .audio import decode, run_tool, save_wav, reference_audio, analysis_audio
from .common import PrepError, digest

CONFIG = {'ffmpeg': 'C:/ffmpeg/bin/ffmpeg.exe', 'ffprobe': 'C:/ffmpeg/bin/ffprobe.exe',
          'ffplay': 'C:/ffmpeg/bin/ffplay.exe'}


class AudioIntegrityTests(unittest.TestCase):
    def test_windows_playback_uses_sync_filename_and_no_default_sound(self):
        from . import audio as module
        # Python 3.11 has no SND_SYNC constant; sync is the default (flag 0).
        sound = SimpleNamespace(PlaySound=Mock(), SND_FILENAME=0x20000,
                                SND_NODEFAULT=2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'owned.wav'
            save_wav(path, np.zeros(8000, dtype='float32'), 8000)
            with patch.object(module, 'sys', SimpleNamespace(platform='win32')), patch.dict(
                    'sys.modules', {'winsound': sound}):
                module.play_windows_wav(path)
            sound.PlaySound.assert_called_once_with(str(path.resolve()), 0x20002)

    def test_windows_playback_errors_do_not_leak_private_paths(self):
        from . import audio as module
        sound = SimpleNamespace(PlaySound=Mock(side_effect=RuntimeError('private-path-placeholder')),
                                SND_FILENAME=0x20000, SND_NODEFAULT=2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'owned.wav'
            save_wav(path, np.zeros(8000, dtype='float32'), 8000)
            with patch.object(module, 'sys', SimpleNamespace(platform='win32')), patch.dict(
                    'sys.modules', {'winsound': sound}):
                with self.assertRaisesRegex(PrepError, '^WINDOWS_PLAYBACK_FAILED$'):
                    module.play_windows_wav(path)

    def test_windows_playback_rejects_non_windows_without_import(self):
        from . import audio as module
        with patch.object(module, 'sys', SimpleNamespace(platform='linux')):
            with self.assertRaisesRegex(PrepError, '^WINDOWS_PLAYBACK_REQUIRED$'):
                module.play_windows_wav(Path('not-opened.wav'))

    def test_invalid_integer_nan_stereo_empty_rejected_without_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bad.wav'
            for audio in (np.array([0, 32767], dtype='int16'), np.array([np.nan], dtype='float32'),
                          np.array([np.inf], dtype='float32'), np.zeros((12, 2), dtype='float32'),
                          np.array([], dtype='float32')):
                with self.assertRaises(PrepError):
                    save_wav(path, audio, 48000)
                self.assertFalse(path.exists())

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'safe.wav'
            save_wav(path, np.zeros(80, dtype='float32'), 8000)
            before = digest(path)
            with self.assertRaisesRegex(PrepError, 'OUTPUT_EXISTS'):
                save_wav(path, np.ones(80, dtype='float32'), 8000)
            self.assertEqual(digest(path), before)

    def test_analysis_and_reference_rates_are_independent(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'source.wav'
            sf.write(path, np.zeros(48000 * 2, dtype='float32'), 48000, subtype='FLOAT')
            analysis = analysis_audio(path, CONFIG)
            reference, rate = reference_audio(path, CONFIG, start=0.25, end=1.25)
            self.assertEqual(len(analysis), 16000 * 2)
            self.assertEqual(rate, 48000)
            self.assertEqual(len(reference), 48000)

    def test_reference_only_resamples_when_qwen_cap_requires_it(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'source.wav'
            sf.write(path, np.zeros(192000, dtype='float32'), 192000, subtype='FLOAT')
            _, native = reference_audio(path, CONFIG, start=0, end=1)
            capped, capped_rate = reference_audio(path, CONFIG, start=0, end=1, max_rate=96000)
            self.assertEqual(native, 192000)
            self.assertEqual(capped_rate, 96000)
            self.assertEqual(len(capped), 96000)

    def test_explicit_stereo_channel_no_amplitude_doubling(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'stereo.wav'
            stereo = np.column_stack([np.full(8000, 0.25), np.full(8000, -0.5)]).astype('float32')
            sf.write(path, stereo, 8000, subtype='FLOAT')
            for channel, expected in ((0, 0.25), (1, -0.5)):
                audio, rate = reference_audio(path, CONFIG, start=0, end=1, channel=channel)
                self.assertEqual(rate, 8000)
                np.testing.assert_allclose(audio, expected, atol=1e-7)

    def test_diagnostics_matches_independent_ffmpeg_within_two_lsb(self):
        from .diagnose import compare_interval
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'overrange.wav'
            samples = (1.15 * np.sin(np.arange(16000 * 2) * 0.17)).astype('float32')
            sf.write(source, samples, 16000, subtype='FLOAT')
            before = digest(source)
            report = compare_interval(source, CONFIG, folder / 'new', start=0.25, end=1.25)
            self.assertEqual(digest(source), before)
            self.assertTrue(report['source_unchanged'])
            self.assertLess(report['encoding']['applied_gain'], 1)
            self.assertEqual(report['comparisons']['float_decode_vs_direct']['max_abs_error'], 0)
            self.assertLessEqual(report['comparisons']['pipeline_vs_direct_same_gain']['max_abs_error'], 2 / 32768)
            self.assertEqual(report['concatenated_intervals'], 1)

    def test_float_overrange_never_wraps_polarity(self):
        # AAC synthesis/decoding can produce finite peaks beyond normalized PCM range.
        samples = np.array([0.0, 0.5, 1.01, 1.2, -0.5, -1.01, -1.2], dtype='float32')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'overrange.wav'
            save_wav(path, samples, 48000)
            actual, rate = sf.read(path, dtype='float32')
        np.testing.assert_array_equal(np.sign(actual), np.sign(samples))
        # A single gain preserves waveform shape rather than hard clipping peaks.
        np.testing.assert_allclose(actual / actual[1], samples / samples[1], atol=0.0002)

    def test_pcm16_nominal_signal_and_header(self):
        samples = (0.4 * np.sin(np.arange(24000) * 2 * np.pi * 330 / 24000)).astype('float32')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'nominal.wav'
            save_wav(path, samples, 24000)
            actual, rate = sf.read(path, dtype='float32')
            info = sf.info(path)
        self.assertEqual(rate, 24000)
        self.assertEqual(info.channels, 1)
        self.assertEqual(info.subtype, 'PCM_16')
        self.assertEqual(len(actual), len(samples))
        self.assertLess(np.max(np.abs(actual - samples)), 1.1 / 32768)

    def test_aac_native_rate_trim_matches_direct_ffmpeg(self):
        for rate in (8000, 16000, 22050, 24000, 32000, 44100, 48000):
            with self.subTest(rate=rate), tempfile.TemporaryDirectory() as folder:
                folder = Path(folder)
                source, compressed, direct = folder / 'tone.wav', folder / 'tone.m4a', folder / 'direct.wav'
                samples = (0.4 * np.sin(np.arange(rate * 2) * 2 * np.pi * 330 / rate)).astype('float32')
                sf.write(source, samples, rate, subtype='FLOAT')
                run_tool(CONFIG['ffmpeg'], ['-nostdin', '-v', 'quiet', '-n', '-i', source,
                    '-c:a', 'aac', compressed])
                run_tool(CONFIG['ffmpeg'], ['-nostdin', '-v', 'quiet', '-n', '-i', compressed,
                    '-ss', '0.25', '-t', '1', '-ac', '1', '-c:a', 'pcm_f32le', direct])
                expected, actual_rate = sf.read(direct, dtype='float32')
                actual = decode(compressed, CONFIG, start=0.25, end=1.25)
                self.assertEqual(actual_rate, rate)
                self.assertEqual(len(actual), len(expected))
                np.testing.assert_allclose(actual, expected, atol=1e-7)
                reference, reference_rate = reference_audio(compressed, CONFIG, start=0.25, end=1.25)
                self.assertEqual(reference_rate, rate)
                np.testing.assert_array_equal(reference, expected)


if __name__ == '__main__':
    unittest.main()
