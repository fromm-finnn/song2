"""Private child worker. Launch via python -m local_tts.launch_session."""
import csv
from datetime import datetime, timezone
import faulthandler
import json
import os
from pathlib import Path
import sys
import time
import uuid

ENTRY_TIME = time.perf_counter()

from .persistent import (PersistentSession, PrivateError, block_network, load_config,
                         synthetic_config)
from .launch_session import PrivateParser


def emit(kind, **values):
    print(json.dumps({'kind': kind, **values}, ensure_ascii=True, allow_nan=False), flush=True)


def write_report(directory, report):
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / 'metrics.tmp'
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, directory / 'metrics.json')
    rows = report['requests']
    if rows:
        fields = ['request_index', 'cache_hit', 'model_load_s', 'prompt_build_s', 'synthesis_s',
                  'audio_duration_s', 'rtf', 'sample_rate', 'frames', 'wav_save_s',
                  'request_total_s', 'seed', 'wav']
        with (directory / 'metrics.csv').open('w', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)


def run(config_loader, mode, run_id):
    config = config_loader()
    directory = config.output_root / run_id
    directory.mkdir(parents=True, exist_ok=False)  # Never reuse old experiment directories.
    session = PersistentSession()
    report = {'schema': 'persistent-private-v1', 'timestamp': datetime.now(timezone.utc).isoformat(),
              'run_id': run_id, 'mode': mode, 'reference_type': 'synthetic' if config.reference.synthetic else 'authorized_voice',
              'process_to_first_wav_s': None, 'worker_entry_to_first_wav_s': None,
              'requests': [], 'errors': [], 'events': [], 'quality': None,
              'timing_definition': 'Synchronized CUDA wall time; model/prompt/WAV IO separate. '
                  'Cache key verifies file bytes+transcript every request; prompt is RAM-only and bounded to one. '
                  'Benchmark repeats identical reference, target, language, seed, sampling options. '
                  'Process-to-first-WAV measured by parent before Popen to first WAV-ready IPC event, '
                  'including startup/import/consent/read/model/prompt/synthesis/IO and pipe observation, '
                  'not playback and not OS cold filesystem cache.'}

    def current_config():
        new = config_loader()  # Revocation/config edits are checked at the next request.
        if new.output_root != config.output_root:
            raise PrivateError('OUTPUT_CHANGE_REQUIRES_RESTART')
        return new

    def generate_one(current, text, slot):
        filename = uuid.uuid4().hex + '.wav'
        result = session.generate(current.reference, text, current.language, directory / filename, current.seed)
        result.update(wav=filename, target_slot=slot)
        report['requests'].append(result)
        if report['worker_entry_to_first_wav_s'] is None:
            report['worker_entry_to_first_wav_s'] = time.perf_counter() - ENTRY_TIME
        # WAV is closed and validated BEFORE notifying the timing parent.
        emit('wav_saved', request_index=result['request_index'], cache_hit=result['cache_hit'],
             synthesis_s=result['synthesis_s'], duration_s=result['audio_duration_s'], rtf=result['rtf'])
        write_report(directory, report)

    def benchmark():
        # Snapshot inputs once for a controlled group; reload consent each request.
        fixed = current_config()
        stamp = session.reference_stamp(fixed.reference)
        for index in range(fixed.repeats):
            current = current_config()
            if (current.reference != fixed.reference or current.targets != fixed.targets or
                current.language != fixed.language or current.seed != fixed.seed or
                session.reference_stamp(current.reference) != stamp):
                session.clear_prompt()
                raise PrivateError('BENCHMARK_INPUT_CHANGED')
            generate_one(current, fixed.targets[0], 0)

    def quality_batch():
        current = current_config()
        for slot in range(len(current.targets)):
            latest = current_config()
            if latest.targets != current.targets:
                raise PrivateError('BATCH_INPUT_CHANGED')
            generate_one(latest, current.targets[slot], slot)

    def error(code):
        report['errors'].append({'code': code})
        emit('error', code=code)

    try:
        if mode == 'benchmark':
            benchmark()
        elif mode == 'batch':
            quality_batch()
        else:
            emit('menu', commands={'1': 'generate_configured_quality_lines', '2': 'controlled_repeat',
                 '3': 'refresh_reference_only', '4': 'clear_prompt', '5': 'unload_model', '0': 'exit'})
            while True:
                try:
                    command = input().strip()
                except EOFError:
                    break
                if command == '0':
                    break
                try:
                    if command == '1':
                        quality_batch()
                    elif command == '2':
                        benchmark()
                    elif command in {'3', '4'}:
                        # Refresh is lazy: clear only prompt, build from updated config next request.
                        if command == '3':
                            current_config()
                        released = session.clear_prompt()
                        report['events'].append({'action': 'clear_prompt', 'memory': released})
                        emit('prompt_cleared')
                    elif command == '5':
                        released = session.close()
                        report['events'].append({'action': 'unload_model', 'memory': released})
                        emit('model_unloaded')
                    else:
                        emit('error', code='UNKNOWN_COMMAND')  # Never echo user input.
                except PrivateError as problem:
                    session.clear_prompt()
                    error(problem.code)
                except Exception:
                    session.clear_prompt()
                    error('REQUEST_FAILED')
                write_report(directory, report)
                emit('ready')
    except PrivateError as problem:
        error(problem.code)
    except KeyboardInterrupt:
        error('INTERRUPTED')
    except Exception:
        error('REQUEST_FAILED')
    finally:
        try:
            report['memory_after_unload'] = session.close()
        except Exception:
            report['memory_after_unload'] = None
            error('CLEANUP_FAILED')
        report['model_load_count'] = session.loads
        report['prompt_build_count'] = session.builds
        steady = [r['steady_memory']['allocated_mib'] for r in report['requests']]
        report['steady_allocated_delta_mib'] = steady[-1] - steady[0] if steady else None
        report['status'] = 'completed' if not report['errors'] else 'completed_with_errors'
        write_report(directory, report)
        emit('complete', status=report['status'], requests=len(report['requests']),
             model_loads=session.loads, prompt_builds=session.builds)
    return 0 if not report['errors'] else 1


def main():
    faulthandler.disable()
    sys.excepthook = lambda *_: emit('error', code='WORKER_FAILED')
    parser = PrivateParser(description='Local private worker; use launch_session module.')
    parser.add_argument('--config')
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--mode', choices=['interactive', 'benchmark', 'batch'], required=True)
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    if len(args.run_id) != 32 or any(c not in '0123456789abcdef' for c in args.run_id):
        emit('error', code='RUN_ID_INVALID')
        return 1
    block_network()
    loader = synthetic_config if args.synthetic else lambda: load_config(args.config)
    try:
        return run(loader, args.mode, args.run_id)
    except Exception:
        emit('error', code='CONFIG_OR_OUTPUT_INVALID')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
