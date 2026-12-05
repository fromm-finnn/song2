"""Phase 4.7 private worker and stdlib-only spool contract.

Importing this module does not install network hooks, read private data, or import
audio/model libraries. Only main() enters the offline private lifecycle. The
parent may share validators; it must never read a completed private job.
"""
import argparse
from copy import deepcopy
import faulthandler
import json
import math
import os
from pathlib import Path
import sys
import time

from voiceprep.common import (PROJECT, PrepError, configuration, digest, inside,
                              local_path, offline, quiet, require, write_json)
from voiceprep.validation_bridge import (ERROR_CODES, _pairs, safe_code, valid_id)
from local_tts.persistent import (GENERATION_OPTIONS, MODEL_ID, REVISION,
                                  PrivateError, validate_target)
from local_tts.validation_worker import read_command, emit

SCHEMA = 'songi-local-tts-v1'
MAX_JSON = 64 * 1024
EMOTIONS = frozenset(('neutral', 'happy', 'shy', 'angry', 'worried', 'surprised'))
SEED = 20261205
NUMERIC_METRICS = frozenset((
    'request_index', 'prompt_cache_size', 'prompt_cache_capacity',
    'prompt_cache_evictions', 'model_load_s', 'prompt_build_s', 'synthesis_s',
    'audio_duration_s', 'rtf', 'sample_rate', 'frames', 'wav_save_s',
    'request_total_s', 'model_load_count', 'prompt_build_count',
    'peak_allocated_mib', 'peak_reserved_mib',
    'preload_count', 'backend_initialization_s', 'reference_validation_s',
    'reference_recheck_s', 'prompt_cache_lookup_s', 'cache_cleanup_s',
    'memory_snapshot_s', 'worker_initialization_s', 'bank_build_s',
    'reference_selection_s', 'reference_validation_before_s',
    'reference_validation_after_s', 'worker_job_total_s',
))
MEMORY_KEYS = frozenset(('allocated_mib', 'reserved_mib', 'peak_allocated_mib', 'peak_reserved_mib'))


def failure_code(error):
    if isinstance(error, PrivateError):
        return error.code if isinstance(error.code, str) and error.code in ERROR_CODES else 'JOB_FAILED'
    bank_codes = {
        'NO_ELIGIBLE_REFERENCE': 'APPROVED_REFERENCE_REQUIRED',
        'REFERENCE_SELECTION_STALE': 'REFERENCE_CHANGED',
        'REFERENCE_BANK_STALE': 'REFERENCE_CHANGED',
        'REFERENCE_BANK_REQUIRED': 'REFERENCE_VALIDATION_FAILED',
        'REFERENCE_BANK_INVALID': 'REFERENCE_VALIDATION_FAILED',
        'NETWORK_DRIVE_REJECTED': 'LOCAL_PATH_REQUIRED',
        'REPARSE_POINT_REJECTED': 'LOCAL_PATH_REQUIRED',
        'PATH_OUTSIDE_WORKSPACE': 'LOCAL_PATH_REQUIRED',
    }
    value = error.args[0] if isinstance(error, PrepError) and error.args else None
    if isinstance(value, str) and value in bank_codes:
        return bank_codes[value]
    return safe_code(error, 'JOB_FAILED')


def paths(private_root, job_id):
    require(valid_id(job_id), 'JOB_ID_INVALID')
    root = local_path(os.fspath(private_root), PROJECT)
    require(not root.is_relative_to(PROJECT) and not PROJECT.is_relative_to(root),
            'PRIVATE_FILES_OUTSIDE_PROJECT_REQUIRED')
    return (inside(root / 'metadata' / 'local_jobs' / (job_id + '.private.json'), root),
            inside(root / 'metadata' / 'local_jobs' / (job_id + '.result.json'), root),
            inside(root / 'processed' / 'local_tts' / (job_id + '.wav'), root))


def read_bounded(path):
    path = local_path(os.fspath(path), PROJECT)
    with path.open('rb') as stream:
        data = stream.read(MAX_JSON + 1)
    require(0 < len(data) <= MAX_JSON, 'JOB_INVALID')
    try:
        result = json.loads(data.decode('utf-8'), object_pairs_hook=_pairs,
                            parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
    except (ValueError, UnicodeError, RecursionError):
        raise PrepError('JOB_INVALID') from None
    require(isinstance(result, dict), 'JOB_INVALID')
    return result


def validate_job(job, job_id, recording_id):
    base = {'schema', 'job_id', 'recording_id', 'status', 'action', 'model',
            'revision', 'language', 'seed', 'generation_parameters'}
    selection = {'emotion', 'intensity', 'voice_style', 'reference_mode'}
    require(isinstance(job, dict) and job.get('action') in ('bank', 'synthesize', 'preload'), 'JOB_INVALID')
    expected = base if job['action'] == 'bank' else base | selection
    if job['action'] == 'synthesize':
        expected |= {'target_text'}
    require(set(job) == expected, 'JOB_INVALID')
    require(valid_id(job_id) and valid_id(recording_id) and job['schema'] == SCHEMA
            and job['job_id'] == job_id and job['recording_id'] == recording_id, 'JOB_INVALID')
    require(job['status'] == 'queued', 'JOB_NOT_QUEUED')
    require(job['model'] == MODEL_ID and job['revision'] == REVISION
            and job['language'] == 'Korean' and type(job['seed']) is int
            and job['seed'] == SEED, 'SETTINGS_INVALID')
    try:
        require(isinstance(job['generation_parameters'], dict)
                and json.dumps(job['generation_parameters'], sort_keys=True, allow_nan=False)
                == json.dumps(GENERATION_OPTIONS, sort_keys=True, allow_nan=False), 'SETTINGS_INVALID')
    except (TypeError, ValueError):
        raise PrepError('SETTINGS_INVALID') from None
    if job['action'] == 'bank':
        return
    if job['action'] == 'synthesize':
        validate_target(job['target_text'], 'Korean')
    require(isinstance(job['emotion'], str) and job['emotion'] in EMOTIONS
            and type(job['intensity']) in (int, float) and math.isfinite(job['intensity'])
            and 0 <= job['intensity'] <= 1, 'JOB_INVALID')
    style = job['voice_style']
    require(isinstance(style, str) and 1 <= len(style.strip()) <= 300
            and not any(ord(c) < 32 or ord(c) == 127 for c in style), 'JOB_INVALID')
    require(isinstance(job['reference_mode'], str)
            and job['reference_mode'] in ('fixed', 'emotion'), 'JOB_INVALID')


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def public_metrics(metrics):
    """Copy known numeric measures only, never runtime/library strings or IDs."""
    require(isinstance(metrics, dict), 'OUTPUT_INVALID')
    result = {key: value for key, value in metrics.items() if key in NUMERIC_METRICS and number(value)}
    if type(metrics.get('cache_hit')) is bool:
        result['cache_hit'] = metrics['cache_hit']
    for key in ('initial_memory', 'synthesis_memory', 'steady_memory'):
        value = metrics.get(key)
        if isinstance(value, dict):
            result[key] = {k: v for k, v in value.items() if k in MEMORY_KEYS and number(v)}
    # Include peak CUDA allocator measures for load/prompt/inference, not GPU-wide RAM.
    memories = [metrics.get('synthesis_memory') or {}]
    memories += [(metrics.get(key) or {}).get('after', {})
                 for key in ('model_memory', 'prompt_memory') if isinstance(metrics.get(key), dict)]
    for key in ('peak_allocated_mib', 'peak_reserved_mib'):
        values = [item[key] for item in memories if isinstance(item, dict) and number(item.get(key))]
        if number(metrics.get(key)):
            values.append(metrics[key])
        if values:
            result[key] = max(values)
    # No verified speaker-encoder API or human quality measurement here.
    result.update(speaker_similarity=None, quality=None, listening_verified=None)
    return result


def public_summary(summary):
    """Only known aggregate counts cross the private bank boundary."""
    require(isinstance(summary, dict), 'OUTPUT_INVALID')
    keys = {'candidates', 'eligible', 'human', 'pseudo', 'quality_pass', 'human_reviewed',
            'selected_ready', 'human_neutral_eligible',
            'approved_count', 'reference_count', 'valid_count', 'stale_count',
            'excluded_count', 'analyzed_count', 'emotion_count', 'bank_size',
            'candidate_count', 'selected_count', 'error_count', 'total_count'}
    result = {key: value for key, value in summary.items()
              if key in keys and type(value) is int and value >= 0}
    for key in ('emotion_counts', 'human_emotion_counts', 'pseudo_emotion_counts', 'coverage'):
        counts = summary.get(key)
        if isinstance(counts, dict):
            result[key] = {k: v for k, v in counts.items()
                           if k in EMOTIONS | {'unclassified'} and type(v) is int and v >= 0}
    return result


def public_selection(selected, job):
    require(isinstance(selected, dict), 'REFERENCE_INVALID')
    require(valid_id(selected.get('reference_id')), 'REFERENCE_INVALID')
    result = {'reference_mode': job['reference_mode'], 'requested_emotion': job['emotion'],
              'intensity': job['intensity'], 'fixed': job['reference_mode'] == 'fixed',
              'reference_id': selected['reference_id']}
    for key, allowed in (
        ('reference_emotion', EMOTIONS | {'unclassified'}),
        ('emotion_source', {'human', 'pseudo', 'unclassified'}),
        ('fallback_reason', {None, 'FIXED_DEFAULT', 'REQUESTED_EMOTION_UNAVAILABLE'}),
    ):
        value = selected.get(key)
        require((value is None or isinstance(value, str)) and value in allowed, 'REFERENCE_INVALID')
        result[key] = value
    for key in ('fallback', 'baseline_neutral_verified', 'reference_neutral_verified',
                'voice_style_applied', 'emotion_control_verified', 'calibrated'):
        require(type(selected.get(key)) is bool, 'REFERENCE_INVALID')
        result[key] = selected[key]
    require(number(selected.get('rank_score')), 'REFERENCE_INVALID')
    result['rank_score'] = selected['rank_score']
    return result


def validate_result(value, job):
    """Reject unexpected fields in the separate, parent-readable result file."""
    require(isinstance(value, dict), 'OUTPUT_INVALID')
    if job['action'] == 'bank':
        require(set(value) == {'summary'} and value['summary'] == public_summary(value['summary']),
                'OUTPUT_INVALID')
        return value
    expected = {'selection', 'metrics'}
    if job['action'] == 'synthesize':
        expected.add('filename')
        require(value.get('filename') == job['job_id'] + '.wav', 'OUTPUT_INVALID')
    require(set(value) == expected, 'OUTPUT_INVALID')
    selection = value['selection']
    require(isinstance(selection, dict) and json.dumps(selection, sort_keys=True, allow_nan=False)
            == json.dumps(public_selection(selection, job), sort_keys=True, allow_nan=False), 'OUTPUT_INVALID')
    metrics = value['metrics']
    require(isinstance(metrics, dict) and metrics == public_metrics(metrics), 'OUTPUT_INVALID')
    return value


class IntegrationStore:
    """Only the child infers the private workspace from the immutable config."""
    def __init__(self, config_path, recording_id, bank_factory):
        started = time.perf_counter()
        require(valid_id(recording_id), 'RECORDING_ID_INVALID')
        self.config_path = local_path(os.fspath(config_path), PROJECT)
        require(not self.config_path.is_relative_to(PROJECT), 'PRIVATE_FILES_OUTSIDE_PROJECT_REQUIRED')
        self.recording_id = recording_id
        self.root = configuration(self.config_path)['_workspace']
        self.bank = bank_factory(self.config_path, recording_id)
        self.built = False
        self.initialization_s = time.perf_counter() - started

    def check_config(self):
        require(configuration(self.config_path)['_workspace'] == self.root, 'CONFIG_INVALID')

    def reference(self, selection):
        from local_tts.persistent import load_config
        self.check_config()
        entry = self.bank.resolve(selection)  # Current approval/export hashes on EVERY call.
        if isinstance(entry, dict):
            require(all(entry.get(key) == selection.get(key)
                        for key in ('candidate_id', 'reference_id', 'approval_binding')), 'REFERENCE_INVALID')
            path = entry.get('session_path')
        else:
            path = entry
        path = inside(local_path(os.fspath(path), PROJECT), self.root)
        config = load_config(path)
        config.reference.validate()
        inside(config.reference.audio, self.root)
        if isinstance(entry, dict):
            require(config.reference.audio == entry.get('reference_audio'), 'REFERENCE_INVALID')
        return deepcopy(entry), config.reference


def run_job(store, session, job_id):
    started = time.perf_counter()
    job, owned, output = None, False, None
    attempted_output = False
    published_result = False
    job_path = result_path = None
    try:
        store.check_config()
        job_path, result_path, output = paths(store.root, job_id)
        job = read_bounded(job_path)
        validate_job(job, job_id, store.recording_id)
        owned = True
        require(not result_path.exists() and not output.exists(), 'OUTPUT_INVALID')
        job['status'] = 'running'
        write_json(job_path, job)
        bank_build_s = 0.0
        if not store.built or job['action'] == 'bank':
            build_started = time.perf_counter()
            store.bank.build()
            store.built = True
            bank_build_s = time.perf_counter() - build_started
        if job['action'] == 'bank':
            summary = store.bank.summary
            summary = summary() if callable(summary) else summary
            summary = public_summary(summary)
            # Readiness means the fixed default currently resolves with valid
            # approval/consent. It makes no neutral/quality/model-ready claim.
            summary['selected_ready'] = 0
            if summary.get('eligible', 0) > 0:
                selected = deepcopy(store.bank.select('neutral', 0.0, 'neutral', fixed=True))
                original = store.reference(selected)
                require(store.reference(selected) == original, 'REFERENCE_CHANGED')
                summary['selected_ready'] = 1
            store.check_config()
            result = {'summary': summary}
        else:
            selection_started = time.perf_counter()
            selected = deepcopy(store.bank.select(job['emotion'], job['intensity'], job['voice_style'],
                                                 fixed=job['reference_mode'] == 'fixed'))
            selection_s = time.perf_counter() - selection_started
            validation_started = time.perf_counter()
            original = store.reference(selected)
            stamp = session.reference_stamp(original[1])
            require(store.reference(selected) == original, 'REFERENCE_CHANGED')
            before_s = time.perf_counter() - validation_started
            if job['action'] == 'preload':
                metrics = session.preload(original[1])
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                output = inside(output, store.root)
                require(not output.exists(), 'OUTPUT_INVALID')
                attempted_output = True
                metrics = session.generate(original[1], job['target_text'], 'Korean', output, SEED)
            validation_started = time.perf_counter()
            current = store.reference(selected)
            require(current == original and session.reference_stamp(current[1]) == stamp, 'REFERENCE_CHANGED')
            after_s = time.perf_counter() - validation_started
            result = {'selection': public_selection(selected, job)}
            if job['action'] == 'synthesize':
                output = inside(output, store.root)
                require(output.is_file() and 0 < output.stat().st_size <= 30 * 1024 * 1024, 'OUTPUT_INVALID')
                result['filename'] = output.name
                job['generated_audio_sha'] = digest(output)
            metrics.update(worker_initialization_s=store.initialization_s,
                bank_build_s=bank_build_s, reference_selection_s=selection_s,
                reference_validation_before_s=before_s,
                reference_validation_after_s=after_s,
                # Through validated result preparation, excluding final spool writes.
                worker_job_total_s=time.perf_counter() - started)
            result['metrics'] = public_metrics(metrics)
            # Full selection and measurements live ONLY in the private job file.
            job.update(selected=selected, metrics=metrics)
        validate_result(result, job)
        job.update(status='completed', result=result)
        write_json(job_path, job)
        write_json(result_path, result)
        published_result = True
    except (Exception, KeyboardInterrupt) as error:
        code = 'INTERRUPTED' if isinstance(error, KeyboardInterrupt) else failure_code(error)
        store.built = False
        try:
            session.clear_prompt()
        except Exception:
            pass
        if owned:
            cleanup = ([output] if attempted_output else []) + ([result_path] if published_result else [])
            for path in cleanup:
                try:
                    inside(path, store.root).unlink(missing_ok=True)
                except Exception:
                    pass
            # Failed attempts publish neither a reference nor partial metrics/audio.
            job = {key: value for key, value in job.items()
                   if key not in ('selected', 'metrics', 'generated_audio_sha', 'result')}
            job.update(status='failed', error=code)
            try:
                write_json(job_path, job)
            except Exception:
                code = 'JOB_FAILED'
        raise PrepError(code) from None


def serve(store, session, source, sink):
    """Reuse the exact bounded existing command/event protocol, UUID only."""
    try:
        emit(sink, 'ready')
        while True:
            try:
                command = read_command(source)
            except PrepError as error:
                emit(sink, 'error', code=safe_code(error))
                break
            if command is None or command['action'] == 'exit':
                break
            job = {'job_id': command['job_id']} if command['action'] == 'generate' else {}
            try:
                if command['action'] == 'generate':
                    run_job(store, session, command['job_id'])
                    emit(sink, 'complete', **job)
                elif command['action'] == 'clear_cache':
                    session.clear_prompt()
                    emit(sink, 'cache_cleared')
                else:
                    session.close()
                    emit(sink, 'unloaded')
            except (Exception, KeyboardInterrupt) as error:
                emit(sink, 'error', code='INTERRUPTED' if isinstance(error, KeyboardInterrupt)
                     else failure_code(error), **job)
    finally:
        try:
            session.close()
        except Exception:
            emit(sink, 'error', code='CLEANUP_FAILED')


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise PrepError('ARGUMENT_INVALID')


def main(argv=None):
    started = time.perf_counter()
    faulthandler.disable()
    with os.fdopen(os.dup(sys.stdout.fileno()), 'w', encoding='ascii', buffering=1) as sink:
        try:
            with quiet():
                from local_tts.persistent import block_network, PersistentSession
                block_network()
                offline()
                parser = _Parser(add_help=False, allow_abbrev=False)
                parser.add_argument('--config', required=True)
                parser.add_argument('--recording', required=True)
                args = parser.parse_args(argv)
                require(valid_id(args.recording), 'RECORDING_ID_INVALID')
                from voiceprep.reference_bank import ReferenceBank
                store = IntegrationStore(args.config, args.recording, ReferenceBank)
                session = PersistentSession(prompt_cache_capacity=4)
                store.initialization_s = time.perf_counter() - started
                serve(store, session, sys.stdin.buffer, sink)
            return 0
        except (Exception, KeyboardInterrupt) as error:
            emit(sink, 'error', code='INTERRUPTED' if isinstance(error, KeyboardInterrupt)
                 else failure_code(error))
            return 1


if __name__ == '__main__':
    raise SystemExit(main())
