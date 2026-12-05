"""Offline stdlib tests: never load a model, touch a GPU or contact the network."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from local_tts.smoke_test import save_report, timed_cuda, validate_reference


class SmokeSafetyTests(unittest.TestCase):
    def make_reference(self, directory, **changes):
        audio = Path(directory) / 'reference.wav'
        audio.write_bytes(b'unit-test-not-real-speech')
        record = {'reference_id': 'test', 'audio': audio.name, 'kind': 'synthetic_formant',
                  'human_voice': False, 'permission_verified': True, 'voice_cloning_allowed': True,
                  'permission_sources': ['https://example.invalid/test'], 'permission_basis': 'test only',
                  'transcript': 'unit test', 'sha256': hashlib.sha256(audio.read_bytes()).hexdigest()}
        record.update(changes)
        manifest = Path(directory) / 'reference.json'
        manifest.write_text(json.dumps(record), encoding='utf-8')
        return manifest

    def test_reference_requires_verified_permission(self):
        with TemporaryDirectory() as directory:
            manifest = self.make_reference(directory, permission_verified=False)
            with self.assertRaisesRegex(ValueError, 'permission'):
                validate_reference(manifest)

    def test_reference_rejects_human_audio_this_phase(self):
        with TemporaryDirectory() as directory:
            manifest = self.make_reference(directory, human_voice=True)
            with self.assertRaisesRegex(ValueError, 'synthetic'):
                validate_reference(manifest)

    def test_reference_rejects_hash_mismatch(self):
        with TemporaryDirectory() as directory:
            manifest = self.make_reference(directory, sha256='changed')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                validate_reference(manifest)

    def test_reference_rejects_missing_transcript(self):
        with TemporaryDirectory() as directory:
            manifest = self.make_reference(directory, transcript=' ')
            with self.assertRaisesRegex(ValueError, 'transcript'):
                validate_reference(manifest)

    def test_reference_rejects_path_escape(self):
        with TemporaryDirectory() as directory:
            manifest = self.make_reference(directory, audio='../outside.wav')
            with self.assertRaisesRegex(ValueError, 'directory'):
                validate_reference(manifest)

    def test_reference_accepts_reviewed_synthetic_metadata(self):
        with TemporaryDirectory() as directory:
            record, path = validate_reference(self.make_reference(directory))
            self.assertEqual(record['reference_id'], 'test')
            self.assertTrue(path.is_file())

    def test_timing_synchronizes_both_boundaries(self):
        calls = []
        cuda = SimpleNamespace(synchronize=lambda: calls.append('sync'),
                               reset_peak_memory_stats=lambda: calls.append('reset'),
                               memory_allocated=lambda: 10, memory_reserved=lambda: 20,
                               max_memory_allocated=lambda: 30, max_memory_reserved=lambda: 40)
        value, measure = timed_cuda(SimpleNamespace(cuda=cuda), lambda: calls.append('run') or 123)
        self.assertEqual(value, 123)
        self.assertEqual(calls, ['sync', 'reset', 'run', 'sync'])
        self.assertGreaterEqual(measure['seconds'], 0)

    def test_report_does_not_invent_audio_or_quality(self):
        with TemporaryDirectory() as directory:
            report = {'status': 'failed', 'inferences': [], 'quality': None}
            save_report(Path(directory), report)
            self.assertEqual(json.loads((Path(directory) / 'metrics.json').read_text()), report)
            self.assertFalse((Path(directory) / 'metrics.csv').exists())


if __name__ == '__main__':
    unittest.main()
