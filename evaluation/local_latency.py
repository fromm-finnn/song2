"""Private, numeric-only profiling. No media/transcript values leave this process."""
import argparse
import cProfile
import json
import math
from pathlib import Path
import statistics
import time
import uuid

PROJECT = Path(__file__).resolve().parent.parent
TARGET = '정말 축하해! 내가 다 기쁘다, 그동안 진짜 고생 많았어. 오늘 저녁에 맛있는 거라도 먹으면서 축하해야겠다.'
PUBLIC_INPUT = '지연시간 비교 테스트야. 다른 말은 덧붙이지 말고 다음 대사만 그대로 말해줘: ' + TARGET


def distribution(values):
    return {'count': len(values), 'mean': statistics.mean(values),
            'median': statistics.median(values), 'min': min(values),
            'max': max(values)} if values else None


def bank_profile(config, recording):
    from voiceprep.common import offline, quiet
    from voiceprep.reference_bank import ReferenceBank
    offline()
    profiler = cProfile.Profile()
    with quiet():
        bank = ReferenceBank(config, recording)
        profiler.enable()
        start = time.perf_counter()
        summary = bank.summary()
        selection = bank.select('happy', .8, 'bright, cheerful')
        bank.resolve(selection)
        elapsed = time.perf_counter() - start
        profiler.disable()
    allowed = {'digest', 'record', 'selected', 'candidates', 'approval_payload',
               '_approved', 'reference', '_current', '_ratings', 'resolve',
               'read_json', 'local_path'}
    import pstats
    totals = {}
    for (filename, _, name), value in pstats.Stats(profiler).stats.items():
        if name in allowed:
            if name == 'resolve' and Path(filename).name != 'reference_bank.py':
                continue
            entry = totals.setdefault(name, {'calls': 0, 'self_s': 0, 'cumulative_s': 0})
            entry['calls'] += value[1]
            entry['self_s'] += value[2]
            entry['cumulative_s'] += value[3]
    return {'scope': 'bank_summary_select_resolve_no_model', 'elapsed_s': elapsed,
            'calls': totals, 'coverage': summary.get('coverage'),
            'fallback': selection.get('fallback')}


def synthesis_benchmark(config, recording, private_root, repeats=5):
    """Cold + >=5 warm dispatches, NOT live Gemini/browser end-to-end latency.

    The target is the previous successful 7-second chat response, not a shorter
    stimulus substituted to meet a latency target. Each request really synthesizes.
    """
    from core.local_tts import LocalTTSBroker
    from core.schemas import CharacterResponse
    from voiceprep.common import inside, local_path, require, write_json
    root = local_path(str(private_root), PROJECT)
    require(not root.is_relative_to(PROJECT) and 5 <= repeats <= 10, 'ARGUMENT_INVALID')
    run_id = uuid.uuid4().hex
    folder = inside(root / 'processed' / 'latency' / run_id, root)
    folder.mkdir(parents=True, exist_ok=False)
    broker = LocalTTSBroker(config, recording, root)
    response = CharacterResponse(dialogue=TARGET, emotion='happy', intensity=.8,
                                 voice_style='bright, cheerful')
    report = {'schema': 'songi-latency-v1', 'run_id': run_id,
              'scope': 'Controlled provider pipeline; no Gemini, browser or playback.',
              'target': TARGET, 'rows': [], 'summary': None, 'status': 'running'}
    from voiceprep.common import digest
    report['source_sha256'] = {name: digest(PROJECT / name) for name in
        ('local_tts/persistent.py', 'local_tts/integration_worker.py',
         'voiceprep/reference_bank.py', 'voiceprep/validation_store.py')}
    started = time.perf_counter()
    settings = None
    try:
        for index in range(repeats + 1):
            mode = 'fixed' if index % 2 == 0 else 'emotion'
            began = time.perf_counter()
            audio = broker.synthesize(response, reference_mode=mode)
            elapsed = time.perf_counter() - began
            local = audio.local
            condition = {key: local[key] for key in ('seed', 'revision', 'generation_parameters')}
            require(settings is None or settings == condition, 'COMPARISON_SETTINGS_CHANGED')
            settings = condition
            metrics = local['metrics']
            row = {'index': index, 'state': 'cold' if index == 0 else 'warm',
                   'reference_mode': mode, 'pipeline_s': elapsed,
                   'benchmark_start_to_first_wav_s': time.perf_counter() - started if index == 0 else None,
                   'metrics': metrics, 'selection': local['selection'], 'wav': audio.path}
            report['rows'].append(row)
            write_json(folder / 'results.private.json', report)
            print(json.dumps({'index': index, 'state': row['state'],
                'pipeline_s': elapsed, 'synthesis_s': metrics.get('synthesis_s'),
                'duration_s': metrics.get('audio_duration_s'), 'cache_hit': metrics.get('cache_hit'),
                'fallback': row['selection'].get('fallback')}), flush=True)
        warm = report['rows'][1:]
        report['summary'] = {
            'warm_pipeline_s': distribution([x['pipeline_s'] for x in warm]),
            'warm_synthesis_s': distribution([x['metrics']['synthesis_s'] for x in warm]),
            'warm_rtf': distribution([x['metrics']['rtf'] for x in warm]),
            'warm_cache_hits': sum(x['metrics'].get('cache_hit') is True for x in warm),
            'same_reference_all': len({x['selection']['reference_id'] for x in report['rows']}) == 1,
            'warm_under_10_s': all(x['pipeline_s'] <= 10 for x in warm),
            'model_load_count': report['rows'][-1]['metrics'].get('model_load_count'),
            'prompt_build_count': report['rows'][-1]['metrics'].get('prompt_build_count'),
            'peak_allocated_mib': max(x['metrics'].get('peak_allocated_mib', 0) for x in report['rows']),
            'peak_reserved_mib': max(x['metrics'].get('peak_reserved_mib', 0) for x in report['rows']),
            'emotion_alignment': None, 'naturalness': None}
        report['settings'], report['status'] = settings, 'completed'
        print(json.dumps({'status': 'LATENCY_COMPLETE', **report['summary']}), flush=True)
        return report
    except Exception:
        report['status'] = 'failed'
        raise
    finally:
        try:
            broker.close()
        finally:
            write_json(folder / 'results.private.json', report)


def cache_switch(config, recording):
    """Dedicated model process; only existing, human-approved exports are used."""
    from voiceprep.common import offline, quiet, inside, require, write_json
    from voiceprep.reference_bank import ReferenceBank
    from local_tts.persistent import PersistentSession, load_config
    offline()
    session = None
    with quiet():
        bank = ReferenceBank(config, recording)
        chosen = bank.select('happy', .8, 'bright, cheerful', fixed=True)
        store = bank.store
        cfg = store.config()
        _, registry = store._registry(cfg)
        alternative = next(cid for cid in registry['exports'] if cid != chosen['candidate_id'])
        identities = {'A': chosen['candidate_id'], 'B': alternative}
        # This is a cache diagnostic, not an emotion-label comparison.
        folder = inside(cfg['_workspace'] / 'processed' / 'latency' / uuid.uuid4().hex,
                        cfg['_workspace'])
        folder.mkdir(parents=True, exist_ok=False)
        report = {'scope': 'PersistentSession preload and approved-reference switching; no LLM/browser.',
                  'rows': [], 'status': 'running', 'preload': None}
        session = PersistentSession(prompt_cache_capacity=4)
        try:
            entry = store.reference(identities['A'])
            reference = load_config(entry['session_path']).reference
            stamp = session.reference_stamp(reference)
            began = time.perf_counter()
            report['preload'] = session.preload(reference)
            report['preload_wall_s'] = time.perf_counter() - began
            store.reference(identities['A'], entry['approval_binding'])
            require(stamp == session.reference_stamp(reference), 'REFERENCE_CHANGED')
            for index, alias in enumerate(('A', 'A', 'B', 'A')):
                began = time.perf_counter()
                entry = store.reference(identities[alias])
                reference = load_config(entry['session_path']).reference
                stamp = session.reference_stamp(reference)
                profiler = cProfile.Profile() if index == 3 else None
                if profiler:
                    profiler.enable()
                metrics = session.generate(reference, TARGET, 'Korean', folder / (str(index) + '.wav'))
                if profiler:
                    profiler.disable()
                    import pstats
                    # Function names only; never serialize stack frames/arguments,
                    # text, arrays, model prompts or a full profiler trace.
                    report['python_hotspots'] = sorted([
                        {'function': key[2], 'calls': value[1], 'self_s': value[2],
                         'cumulative_s': value[3]} for key, value in pstats.Stats(profiler).stats.items()
                    ], key=lambda value: value['self_s'], reverse=True)[:12]
                store.reference(identities[alias], entry['approval_binding'])
                require(stamp == session.reference_stamp(reference), 'REFERENCE_CHANGED')
                report['rows'].append({'reference_alias': alias, 'pipeline_s': time.perf_counter() - began,
                                       'metrics': metrics})
            report['status'] = 'completed'
        except Exception:
            report['status'] = 'failed'
            raise
        finally:
            try:
                session.close()
            finally:
                write_json(folder / 'cache-switch.private.json', report)
    summary = {'status': 'CACHE_SWITCH_COMPLETE', 'preload_wall_s': report['preload_wall_s'],
               'preload_model_s': report['preload'].get('model_load_s'),
               'preload_prompt_s': report['preload'].get('prompt_build_s'),
               'python_hotspots': report.get('python_hotspots'),
               'rows': [{key: row[key] for key in ('reference_alias', 'pipeline_s')} |
                        {key: row['metrics'].get(key) for key in
                            ('cache_hit', 'synthesis_s', 'prompt_build_s', 'model_load_count',
                             'prompt_build_count', 'audio_duration_s', 'rtf', 'steady_memory')}
                        for row in report['rows']]}
    print(json.dumps(summary), flush=True)
    return report


def app_stats(private_root):
    """Allowlist numeric fields from this operator's PUBLIC fixture turns only."""
    from voiceprep.common import PROJECT as project, local_path, quiet, read_json, require
    from local_tts.integration_worker import NUMERIC_METRICS
    private_root = local_path(str(private_root), PROJECT)
    require(not private_root.is_relative_to(project) and not project.is_relative_to(private_root),
            'PRIVATE_FILES_OUTSIDE_PROJECT_REQUIRED')
    stage_keys = {'handler_text_image_yield_ms', 'handler_audio_ready_ms', 'handler_pre_persist_ms',
                  'handler_final_yield_ms', 'record_persist_ms', 'local_provider_init_ms',
                  'broker_generate_ms', 'gradio_wav_validate_copy_ms'}
    stages = lambda value: {k: v for k, v in (value or {}).items()
                           if k in stage_keys and type(v) in (int, float) and math.isfinite(v) and v >= 0}
    rows = []
    with quiet():
        directory = private_root / 'metadata' / 'songi_records'
        for path in sorted(directory.glob('*.json'), key=lambda value: value.stat().st_mtime):
            record = read_json(path)
            if record.get('user_input') != PUBLIC_INPUT:
                continue
            audio = record.get('proposed') or {}
            metrics = (audio.get('local') or {}).get('metrics') or {}
            row = {'exact_target': record.get('dialogue') == TARGET,
                   'llm_latency_ms': record.get('llm_latency_ms'),
                   'end_to_end_latency_ms': record.get('end_to_end_latency_ms'),
                   'provider_latency_ms': audio.get('latency_ms'),
                   'handler_stages_ms': stages(record.get('server_stages_ms')),
                   'audio_stages_ms': stages(audio.get('server_stages_ms')),
                   'metrics': {key: value for key, value in metrics.items()
                               if key in NUMERIC_METRICS | {'cache_hit'}
                               and type(value) in (int, float, bool) and math.isfinite(value)},
                   'error': bool(record.get('error') or audio.get('error'))}
            baseline = record.get('baseline') or {}
            if baseline:
                b_local, p_local = baseline.get('local') or {}, audio.get('local') or {}
                b_selection, p_selection = b_local.get('selection') or {}, p_local.get('selection') or {}
                b_metrics = b_local.get('metrics') or {}
                row['comparison'] = {
                    'same_reference': bool(b_selection.get('reference_id')) and
                        b_selection.get('reference_id') == p_selection.get('reference_id'),
                    'same_seed_and_options': all(b_local.get(k) == p_local.get(k)
                        for k in ('seed', 'revision', 'generation_parameters')),
                    'baseline_neutral_verified': b_selection.get('baseline_neutral_verified') is True,
                    'baseline_cache_hit': b_metrics.get('cache_hit') is True,
                    'baseline_synthesis_s': b_metrics.get('synthesis_s'),
                    'baseline_provider_ms': baseline.get('latency_ms'),
                    'model_load_count': b_metrics.get('model_load_count'),
                    'prompt_build_count': b_metrics.get('prompt_build_count'),
                    'error': bool(baseline.get('error'))}
            rows.append(row)
    warm = [row for row in rows if row['metrics'].get('cache_hit') is True]
    summary = {'warm_count': len(warm), 'exact_target_all': all(row['exact_target'] for row in rows)}
    for name in ('llm_latency_ms', 'end_to_end_latency_ms', 'provider_latency_ms'):
        summary[name] = distribution([row[name] for row in warm if type(row.get(name)) in (int, float)])
    for name in ('synthesis_s', 'rtf', 'reference_selection_s', 'reference_validation_before_s',
                 'reference_validation_after_s', 'wav_save_s'):
        summary[name] = distribution([row['metrics'][name] for row in warm if name in row['metrics']])
    return {'scope': 'Actual Live Gemini app; public operator fixture only.', 'rows': rows, 'summary': summary}


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message):
            raise ValueError()
    try:
        parser = Parser(add_help=False)
        parser.add_argument('action', choices=['bank-profile', 'synthesis-benchmark', 'cache-switch', 'app-stats'])
        parser.add_argument('--recording', default='')
        parser.add_argument('--config', type=Path,
            default=PROJECT.parent / 'SONGI_PRIVATE_VOICE/metadata/config.private.json')
        parser.add_argument('--private-root', type=Path, default=PROJECT.parent / 'SONGI_PRIVATE_VOICE')
        args = parser.parse_args(argv)
        if args.action == 'bank-profile':
            result = bank_profile(args.config, args.recording)
            print(json.dumps(result), flush=True)
        elif args.action == 'synthesis-benchmark':
            synthesis_benchmark(args.config, args.recording, args.private_root)
        elif args.action == 'cache-switch':
            cache_switch(args.config, args.recording)
        else:
            print(json.dumps(app_stats(args.private_root)), flush=True)
        return 0
    except Exception:
        print('{"status":"LATENCY_PROFILE_FAILED"}', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
