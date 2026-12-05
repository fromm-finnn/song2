"""Bounded, local-only Fixed vs Emotion-reference experiment. No LLM/API calls.

Targets and intended emotions below are experimental stimuli, not inferred
ground truth. Missing emotion references are retained as fallback control pairs.
Private WAVs/results never leave the supplied outside-project workspace.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time
import uuid

from core.schemas import CharacterResponse

PROJECT = Path(__file__).resolve().parent.parent
CASES = [
    ('neutral', '안녕, 오늘 하루는 어떻게 보냈어?', 0.3, 'relaxed, conversational'),
    ('happy', '정말? 너무 잘됐다! 축하해.', 0.8, 'bright, cheerful'),
    ('shy', '갑자기 그렇게 말하면 나도 좀 부끄럽잖아.', 0.6, 'soft, bashful'),
    ('angry', '약속을 또 잊었다니, 이번에는 정말 서운해.', 0.65, 'firm, restrained'),
    ('worried', '괜찮아? 요즘 너무 무리하는 것 같아서 걱정돼.', 0.65, 'gentle, concerned'),
    ('surprised', '정말 내일 떠나는 거야? 갑자기 들어서 놀랐어.', 0.8, 'surprised, natural'),
]


def _numeric(value):
    import math
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _summary(rows):
    values = lambda key: [row[key] for row in rows if _numeric(row.get(key))]
    result = {'synthesis_calls': len(rows), 'completed_pairs': len(rows) // 2,
              'fallback_calls': sum(row.get('fallback') is True for row in rows),
              'cache_hit_rate': None, 'speaker_similarity': None,
              'emotion_alignment': None, 'naturalness': None,
              'baseline_neutral_human_verified': all(row.get('baseline_neutral_verified') is True
                  for row in rows if row['condition'] == 'baseline') if rows else False,
              'same_reference_pairs': 0}
    hits = [row['cache_hit'] for row in rows if type(row.get('cache_hit')) is bool]
    if hits:
        result['cache_hit_rate'] = sum(hits) / len(hits)
    for field in ('synthesis_s', 'provider_latency_ms', 'rtf', 'peak_allocated_mib', 'peak_reserved_mib'):
        sample = values(field)
        result[field] = {'count': len(sample), 'mean': statistics.mean(sample),
                         'min': min(sample), 'max': max(sample)} if sample else None
    groups = {}
    for row in rows:
        groups.setdefault(row['case_id'], []).append(row)
    result['same_reference_pairs'] = sum(len(group) == 2 and group[0].get('reference_id') is not None
        and group[0]['reference_id'] == group[1].get('reference_id') for group in groups.values())
    return result


def run_comparison(broker, private_root, provider_factory=None, cases=None, emit=None):
    if provider_factory is None:
        from core.local_tts import LocalTTSProvider
        provider_factory = LocalTTSProvider
    from voiceprep.common import inside, local_path, require, write_json
    root = local_path(str(private_root), PROJECT)
    require(not root.is_relative_to(PROJECT), 'PRIVATE_FILES_OUTSIDE_PROJECT_REQUIRED')
    run_id = uuid.uuid4().hex
    directory = inside(root / 'processed' / 'local_evaluation' / run_id, root)
    directory.mkdir(parents=True, exist_ok=False)
    report = {'schema': 'songi-local-reference-experiment-v1', 'run_id': run_id,
              'created_at': datetime.now(timezone.utc).isoformat(), 'status': 'running',
              'timing_scope': 'Provider dispatch to validated WAV; no LLM, browser, playback or network.',
              'rtf_definition': 'synthesis_s / generated_audio_duration_s; excludes load/prompt/save',
              'baseline_definition': 'Fixed human-selected default; neutral only if separately human verified.',
              'emotion_labels': 'Heuristic pseudo-labels unless separately bound human verification exists.',
              'supports_emotion_instruction': False,
              'bank_summary': broker.build_bank(), 'rows': [], 'summary': None, 'error': None}
    providers = {'baseline': provider_factory(broker, reference_mode='fixed'),
                 'proposed': provider_factory(broker, reference_mode='emotion')}
    settings = None
    try:
        for index, (emotion, dialogue, intensity, style) in enumerate(CASES if cases is None else cases):
            response = CharacterResponse(dialogue=dialogue, emotion=emotion, intensity=intensity, voice_style=style)
            pair = []
            for condition, provider in providers.items():
                began = time.perf_counter()
                # Both requests have the SAME immutable dialogue and other conditions.
                # "proposed" here is the provider API's normal synthesis mode; fixed
                # provider selection implements this experiment's baseline condition.
                output = provider.generate(response, 'proposed')
                duration_ms = (time.perf_counter() - began) * 1000
                audio = output.to_dict()
                local = audio.get('local') or {}
                selection, metrics = local.get('selection') or {}, local.get('metrics') or {}
                parameters = metrics.get('generation_options') or local.get('generation_parameters')
                runtime = metrics.get('runtime') or {}
                current = {'model': audio['model'], 'voice': audio['voice'],
                           'seed': local.get('seed', 20261205), 'generation_parameters': parameters,
                           'revision': runtime.get('revision') or local.get('revision')}
                if settings is None:
                    settings = current
                require(current == settings, 'COMPARISON_SETTINGS_CHANGED')
                memory = metrics.get('synthesis_memory') or {}
                row = {'case_id': 'local_' + emotion + '_' + str(index), 'condition': condition,
                       'intended_emotion': emotion, 'dialogue': dialogue, 'intensity': intensity,
                       'voice_style': style, **current, 'reference_id': selection.get('reference_id'),
                       'reference_emotion': selection.get('reference_emotion'),
                       'emotion_source': selection.get('emotion_source'),
                       'fallback': selection.get('fallback'), 'fallback_reason': selection.get('fallback_reason'),
                       'baseline_neutral_verified': selection.get('baseline_neutral_verified', False),
                       'provider_latency_ms': audio.get('latency_ms'), 'measured_dispatch_to_wav_ms': duration_ms,
                       'synthesis_s': metrics.get('synthesis_s'), 'audio_duration_s': metrics.get('audio_duration_s'),
                       'rtf': metrics.get('rtf'), 'cache_hit': metrics.get('cache_hit'),
                       'model_load_s': metrics.get('model_load_s'), 'prompt_build_s': metrics.get('prompt_build_s'),
                       'peak_allocated_mib': memory.get('peak_allocated_mib'),
                       'peak_reserved_mib': memory.get('peak_reserved_mib'),
                       'speaker_similarity': None, 'emotion_alignment': None, 'naturalness': None,
                       'wav': audio['path'], 'details': local}
                require(row['reference_id'] is not None and parameters is not None, 'COMPARISON_SETTINGS_CHANGED')
                report['rows'].append(row)
                pair.append(row)
                write_json(directory / 'results.private.json', report)
                if emit:
                    emit({key: row[key] for key in ('case_id', 'condition', 'synthesis_s', 'rtf', 'cache_hit')})
            pair[0]['same_reference_control'] = pair[1]['same_reference_control'] = (
                pair[0]['reference_id'] == pair[1]['reference_id'])
        report['status'] = 'completed'
    except Exception:
        report.update(status='failed', error='LOCAL_COMPARISON_FAILED')
        raise
    finally:
        report['settings'] = settings
        report['summary'] = _summary(report['rows'])
        write_json(directory / 'results.private.json', report)
        fields = ['case_id', 'condition', 'intended_emotion', 'reference_id', 'reference_emotion',
                  'emotion_source', 'fallback', 'fallback_reason', 'baseline_neutral_verified',
                  'synthesis_s', 'provider_latency_ms', 'audio_duration_s', 'rtf', 'cache_hit',
                  'peak_allocated_mib', 'peak_reserved_mib', 'same_reference_control',
                  'speaker_similarity', 'emotion_alignment', 'naturalness', 'wav']
        with (directory / 'results.private.csv').open('x', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(report['rows'])
    return report


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message):
            raise ValueError()
    broker = None
    try:
        parser = Parser(add_help=False)
        parser.add_argument('--private-root', type=Path, default=PROJECT.parent / 'SONGI_PRIVATE_VOICE')
        parser.add_argument('--recording', required=True)
        parser.add_argument('--run', action='store_true')
        args = parser.parse_args(argv)
        if not args.run:
            print('{"status":"READY","max_local_synthesis_calls":12,"external_api_calls":0}')
            return 0
        from core.local_tts import LocalTTSBroker
        broker = LocalTTSBroker(args.private_root / 'metadata/config.private.json',
                               args.recording, args.private_root)
        report = run_comparison(broker, args.private_root,
            emit=lambda value: print(json.dumps(value, ensure_ascii=True), flush=True))
        print(json.dumps({'status': report['status'], **report['summary']}, ensure_ascii=True), flush=True)
        return 0
    except Exception:
        print('{"status":"LOCAL_COMPARISON_FAILED"}', flush=True)
        return 1
    finally:
        if broker is not None:
            try:
                broker.close()
            except Exception:
                pass


if __name__ == '__main__':
    raise SystemExit(main())
