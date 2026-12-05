"""Privacy-filtering parent: measures process launch -> first closed WAV."""
import argparse
import faulthandler
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from .persistent import PrivateError, load_config, synthetic_config


ERROR_CODES = {'NETWORK_DISABLED', 'LOCAL_PATH_REQUIRED', 'CONSENT_REQUIRED', 'CONSENT_SCOPE_REQUIRED',
    'REFERENCE_TRANSCRIPT_REQUIRED', 'PRIVATE_FILES_OUTSIDE_PROJECT_REQUIRED', 'CONFIG_INVALID',
    'TARGET_INVALID', 'LANGUAGE_INVALID', 'ENVIRONMENT_VERSION_CHANGED', 'CUDA_BF16_REQUIRED',
    'MODEL_SNAPSHOT_INVALID', 'MODEL_DEVICE_INVALID', 'ATTENTION_BACKEND_INVALID', 'REFERENCE_FORMAT_INVALID',
    'GENERATED_AUDIO_INVALID', 'REFERENCE_SIZE_INVALID', 'REFERENCE_READ_FAILED', 'INFERENCE_FAILED', 'CUDA_OOM',
    'OUTPUT_CHANGE_REQUIRES_RESTART', 'BENCHMARK_INPUT_CHANGED', 'BATCH_INPUT_CHANGED',
    'UNKNOWN_COMMAND', 'REQUEST_FAILED', 'INTERRUPTED', 'CLEANUP_FAILED', 'WORKER_FAILED',
    'RUN_ID_INVALID', 'CONFIG_OR_OUTPUT_INVALID'}


class PrivateParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally echoes unknown arguments, potentially including private text.
        print('{"kind":"error","code":"ARGUMENT_INVALID"}', flush=True)
        raise SystemExit(2)


def filter_event(event):
    """Strict output allowlist: never forward arbitrary library JSON or strings."""
    if not isinstance(event, dict):
        return None
    kind = event.get('kind')
    if kind == 'error':
        code = event.get('code')
        return {'kind': kind, 'code': code if isinstance(code, str) and code in ERROR_CODES else 'WORKER_FAILED'}
    if kind in {'ready', 'prompt_cleared', 'model_unloaded'}:
        return {'kind': kind}
    if kind == 'menu':
        return {'kind': kind, 'commands': '1:quality 2:repeat 3:refresh-reference 4:clear-prompt 5:unload-model 0:exit'}
    if kind not in {'wav_saved', 'complete'}:
        return None
    safe = {'kind': kind}
    for key in ('request_index', 'synthesis_s', 'duration_s', 'rtf', 'requests', 'model_loads', 'prompt_builds'):
        value = event.get(key)
        if type(value) in (float, int) and math.isfinite(value):
            safe[key] = value
    if type(event.get('cache_hit')) is bool:
        safe['cache_hit'] = event['cache_hit']
    if kind == 'complete':
        safe['status'] = 'completed' if event.get('status') == 'completed' else 'completed_with_errors'
    return safe


def main(argv=None):
    faulthandler.disable()
    parser = PrivateParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--config', type=Path, help='Private local JSON OUTSIDE the project; never paste its contents into chat')
    source.add_argument('--synthetic', action='store_true', help='Existing synthetic fixture only')
    parser.add_argument('--mode', choices=['interactive', 'benchmark', 'batch'], default='interactive')
    args = parser.parse_args(argv)
    child = None
    try:
        config = synthetic_config() if args.synthetic else load_config(args.config)
        run_id = uuid.uuid4().hex
        command = [sys.executable, '-u', '-m', 'local_tts.worker', '--mode', args.mode, '--run-id', run_id]
        command += ['--synthetic'] if args.synthetic else ['--config', str(args.config.resolve())]
        env = os.environ.copy()
        env.update(PYTHONIOENCODING='utf-8', PYTHONFAULTHANDLER='0', PYTHONUNBUFFERED='1')
        # No audio/transcript/target/embedding on command line, logs or pipe.
        started = time.perf_counter()
        child = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=None,
            text=True, encoding='utf-8', env=env, bufsize=1)
        first_wav = None
        for line in child.stdout:
            # Discard arbitrary third-party diagnostics; only fixed event fields pass.
            try:
                event = json.loads(line)
            except (ValueError, TypeError):
                continue
            event = filter_event(event)
            if not event:
                continue
            kind = event['kind']
            if kind == 'wav_saved' and first_wav is None:
                first_wav = time.perf_counter() - started
            # Child owns this schema. For errors print fixed codes, never raw exception text.
            print(json.dumps(event, ensure_ascii=True), flush=True)
        code = child.wait()
        metrics = config.output_root / run_id / 'metrics.json'
        if metrics.is_file():
            report = json.loads(metrics.read_text(encoding='utf-8'))
            report['process_to_first_wav_s'] = first_wav
            report['process_to_first_wav_boundary'] = 'parent before Popen -> first WAV-ready event receipt'
            temporary = metrics.with_suffix('.parent.tmp')
            temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
            os.replace(temporary, metrics)
        print(json.dumps({'kind': 'session_end', 'run_id': run_id,
                          'process_to_first_wav_s': first_wav, 'exit_code': code}), flush=True)
        return code
    except (Exception, KeyboardInterrupt):
        if child and child.poll() is None:
            child.terminate()
            child.wait(timeout=10)
        print('{"kind":"error","code":"SESSION_FAILED"}', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
