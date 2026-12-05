"""Offline same-interval audio A/B. Private-media agent runs require explicit
user authorization and sanitized statistics only, never raw private content.
"""
import json
import math
from pathlib import Path
import shutil
import uuid

from .common import ROOT, offline, quiet, require, PrepError, configuration, inside, write_json, digest
from .audio import (reference_audio, decode, save_wav, run_tool, probe)


def direct_extract(source, config, destination, *, start, end, channel=None, pcm16=False, gain=1.0):
    require(math.isfinite(start) and math.isfinite(end) and 0 <= start < end and end - start <= 31,
            'REFERENCE_INTERVAL_INVALID')
    require(math.isfinite(gain) and 0 < gain <= 1, 'GAIN_INVALID')
    destination = inside(destination, destination.parent)
    require(not destination.exists(), 'OUTPUT_EXISTS')
    args = ['-nostdin', '-v', 'quiet', '-n', '-protocol_whitelist', 'file',
        '-format_whitelist', 'wav,mov,mp3,flac', '-i', source, '-map', '0:a:0', '-vn', '-sn', '-dn',
        '-ss', format(start, '.6f'), '-t', format(end - start, '.6f')]
    filters = []
    if channel is not None:
        require(type(channel) is int and channel in (0, 1), 'CHANNEL_INVALID')
        filters.append('pan=mono|c0=c' + str(channel))
    if gain != 1:
        filters.append('volume=' + format(gain, '.17g') + ':precision=double')
    if filters:
        args += ['-af', ','.join(filters)]
    args += ['-ac', '1', '-map_metadata', '-1', '-c:a', 'pcm_s16le' if pcm16 else 'pcm_f32le',
             '-f', 'wav', destination]
    run_tool(config['ffmpeg'], args)


def wav_stats(path):
    import numpy as np
    import soundfile as sf
    require(path.stat().st_size <= 32 * 1024 * 1024, 'DIAGNOSTIC_WAV_TOO_LARGE')
    header = sf.info(path)
    samples, rate = sf.read(path, dtype='float32', always_2d=True)
    require(samples.size and np.isfinite(samples).all(), 'DIAGNOSTIC_WAV_INVALID')
    steps = np.abs(np.diff(samples.astype('float64'), axis=0))
    return {'sample_rate': rate, 'channels': header.channels, 'frames': len(samples),
        'duration_s': len(samples) / rate, 'format': header.format, 'subtype': header.subtype,
        'sample_peak': float(np.max(np.abs(samples))),
        'rms': float(np.sqrt(np.mean(samples.astype('float64') ** 2))),
        'near_full_scale_fraction': float(np.mean(np.abs(samples) >= 32767 / 32768)),
        'max_adjacent_step': float(np.max(steps)) if steps.size else 0.0}


def difference(first, second):
    import numpy as np
    import soundfile as sf
    a, ar = sf.read(first, dtype='float32', always_2d=True)
    b, br = sf.read(second, dtype='float32', always_2d=True)
    same = ar == br and a.shape == b.shape
    value = {'same_rate_channels_frames': same, 'max_abs_error': None, 'rmse': None}
    if same and a.size:
        delta = a.astype('float64') - b.astype('float64')
        value.update(max_abs_error=float(np.max(np.abs(delta))), rmse=float(np.sqrt(np.mean(delta ** 2))))
    return value


def compare_interval(source, config, folder, *, start, end, channel=None, existing=None):
    """NEW files only; all unfiltered detail stays in the local diagnostic folder."""
    import numpy as np
    import soundfile as sf
    require(not folder.exists(), 'OUTPUT_EXISTS')
    folder.mkdir(parents=True)
    source_before = digest(source)
    audio, rate = reference_audio(source, config, start=start, end=end, channel=channel)
    encoding = save_wav(folder / 'pipeline_fixed.wav', audio, rate)
    direct_extract(source, config, folder / 'ffmpeg_direct_float.wav', start=start, end=end, channel=channel)
    direct_extract(source, config, folder / 'ffmpeg_direct_pcm16.wav', start=start, end=end,
                   channel=channel, pcm16=True, gain=encoding['applied_gain'])
    report = {'diagnostic_id': folder.name, 'start_s': start, 'end_s': end,
        'source': probe(source, config), 'encoding': encoding,
        'raw_float_overrange_fraction': float(np.mean(np.abs(audio) > 1.0)),
        'reference_sample_rate': rate,
        'analysis_16k_samples_in_same_interval': len(decode(source, config, start=start, end=end,
                                                          channel=channel, sample_rate=16000)),
        'concatenated_intervals': 1, 'files': {}, 'comparisons': {}}
    if existing is not None and existing.is_file():
        require(existing.stat().st_size <= 32 * 1024 * 1024, 'DIAGNOSTIC_WAV_TOO_LARGE')
        shutil.copyfile(existing, folder / 'existing_preview.wav')
    for path in folder.glob('*.wav'):
        try:
            report['files'][path.name] = wav_stats(path)
        except Exception:
            report['files'][path.name] = {'error': 'WAV_READ_FAILED'}
    report['comparisons']['pipeline_vs_direct_same_gain'] = difference(
        folder / 'pipeline_fixed.wav', folder / 'ffmpeg_direct_pcm16.wav')
    # Reference float decoder should match the independently written FFmpeg float WAV.
    direct, direct_rate = sf.read(folder / 'ffmpeg_direct_float.wav', dtype='float32')
    match = direct_rate == rate and direct.shape == audio.shape
    report['comparisons']['float_decode_vs_direct'] = {'same_rate_frames': match,
        'max_abs_error': float(np.max(np.abs(direct - audio))) if match else None}
    original = folder / 'existing_preview.wav'
    if original.exists() and 'error' not in report['files'][original.name]:
        report['comparisons']['existing_vs_fixed'] = difference(original, folder / 'pipeline_fixed.wav')
    report['source_unchanged'] = source_before == digest(source)
    write_json(folder / 'report.private.json', report, exclusive=True)
    return report


def summary(report):
    pair = report['comparisons']['pipeline_vs_direct_same_gain']
    return {'diagnostic_id': report['diagnostic_id'], 'reference_sample_rate': report['reference_sample_rate'],
        'decoded_peak': report['encoding']['input_peak'], 'applied_gain': report['encoding']['applied_gain'],
        'raw_float_overrange_fraction': report['raw_float_overrange_fraction'],
        'direct_pcm16_same_format': pair['same_rate_channels_frames'],
        'direct_pcm16_max_abs_error': pair['max_abs_error'], 'source_unchanged': report['source_unchanged']}


def synthetic_check():
    """Owned signal with legal-range PCM input and lossy-codec transient overshoot."""
    import numpy as np
    import soundfile as sf
    from .common import read_json
    config = read_json(ROOT / 'config.example.json')
    root = ROOT / 'outputs' / 'audio_checks' / uuid.uuid4().hex
    root.mkdir(parents=True)
    rate = 48000
    t = np.arange(rate * 3) / rate
    signal = (0.98 * np.sin(2 * np.pi * 997 * t)).astype('float32')
    # Intermittent tone gates stress a lossy codec without illegal source amplitude.
    signal[(t % 0.18) > 0.12] = 0
    sf.write(root / 'original.wav', signal, rate, subtype='FLOAT')
    run_tool(config['ffmpeg'], ['-nostdin', '-v', 'quiet', '-n', '-i', root / 'original.wav',
        '-c:a', 'aac', '-b:a', '64k', root / 'original.m4a'])
    source = root / 'original.m4a'
    old = root / 'legacy_pcm16.wav'
    # Deliberately reproduce the OLD writer on synthetic data only.
    decoded = decode(source, config, start=0.25, end=2.25)
    sf.write(old, decoded, rate, subtype='PCM_16')
    report = compare_interval(source, config, root / 'comparison', start=0.25, end=2.25, existing=old)
    sf.write(root / 'expected_gain_float.wav', decoded * report['encoding']['applied_gain'], rate, subtype='FLOAT')
    legacy, _ = sf.read(old, dtype='float32')
    fixed, _ = sf.read(root / 'comparison' / 'pipeline_fixed.wav', dtype='float32')
    expected = decoded * report['encoding']['applied_gain']
    report['synthetic_only'] = True
    report['known_original_pcm_peak'] = float(np.max(np.abs(signal)))
    report['legacy_vs_decoded_rmse'] = float(np.sqrt(np.mean((legacy.astype('float64') - decoded) ** 2)))
    report['fixed_vs_gain_expected_rmse'] = float(np.sqrt(np.mean((fixed.astype('float64') - expected) ** 2)))
    write_json(root / 'synthetic_metrics.json', report)
    print(json.dumps({'synthetic_run_id': root.name, **summary(report),
        'legacy_vs_decoded_rmse': report['legacy_vs_decoded_rmse'],
        'fixed_vs_gain_expected_rmse': report['fixed_vs_gain_expected_rmse']}), flush=True)


def main(argv=None):
    from .pipeline import SafeParser, record, diarization, representative_intervals, stage_paths
    from .common import local_path
    try:
        offline()
        parser = SafeParser(description=__doc__)
        sources = parser.add_mutually_exclusive_group(required=True)
        sources.add_argument('--config', type=Path)
        sources.add_argument('--synthetic', action='store_true', help='Owned signals only; no private input')
        parser.add_argument('--recording')
        parser.add_argument('--speaker')
        parser.add_argument('--start', type=float)
        parser.add_argument('--end', type=float)
        args = parser.parse_args(argv)
        if args.synthetic:
            require(not args.recording and not args.speaker and args.start is None and args.end is None,
                    'SYNTHETIC_ARGUMENT_INVALID')
            with quiet():
                # Preserve a one-line safe summary after running library operations.
                import io
                from contextlib import redirect_stdout
                captured = io.StringIO()
                with redirect_stdout(captured):
                    synthetic_check()
                output = json.loads(captured.getvalue())
            print(json.dumps(output), flush=True)
            return 0
        config = configuration(args.config)
        data = record(config, args.recording)
        result = diarization(config, data)
        if args.speaker:
            require(args.start is None and args.end is None, 'CHOOSE_SPEAKER_OR_INTERVAL')
            interval = representative_intervals(result).get(args.speaker)
            require(interval, 'REPRESENTATIVE_UNAVAILABLE')
            start, end = interval
            saved = result.get('representatives', {}).get(args.speaker)
            existing = inside(local_path(saved, config['_workspace']), stage_paths(config)['segments']) if saved else None
        else:
            require(args.start is not None and args.end is not None, 'INTERVAL_OR_SPEAKER_REQUIRED')
            start, end, existing = args.start, args.end, None
        require(0 <= start < end <= data['media']['duration_s'], 'REFERENCE_INTERVAL_INVALID')
        folder = inside(config['_workspace'] / 'processed' / 'diagnostics' / uuid.uuid4().hex,
                        config['_workspace'])
        with quiet():
            report = compare_interval(data['_source'], config, folder, start=start, end=end,
                channel=result['channel'], existing=existing)
        print(json.dumps(summary(report)), flush=True)
        return 0
    except PrepError as error:
        print(json.dumps({'error': str(error)}), flush=True)
    except KeyboardInterrupt:
        print('{"error":"INTERRUPTED"}', flush=True)
    except Exception:
        print('{"error":"AUDIO_DIAGNOSTIC_FAILED"}', flush=True)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
