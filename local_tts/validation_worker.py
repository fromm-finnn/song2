"""Private validation child; run only through voiceprep.validation_bridge.

No inference implementation lives here. PersistentSession owns the lazy model
and its bounded RAM prompt cache. Private job/reference contents never use IPC.
"""
import argparse
from copy import deepcopy
import faulthandler
import json
import os
from pathlib import Path
import re
import sys
import uuid

from . import persistent
from .persistent import PersistentSession, PrivateError, block_network, load_config
from voiceprep.common import PrepError, digest, inside, local_path, offline, quiet, require
from voiceprep.validation_bridge import (ERROR_CODES, MAX_LINE, decode_line,
                                         filter_event, safe_code, valid_id)


def failure_code(error):
    if isinstance(error, PrivateError):
        return error.code if isinstance(error.code, str) and error.code in ERROR_CODES else 'JOB_FAILED'
    return safe_code(error, 'JOB_FAILED')


def _settings(job):
    settings = job.get('settings')
    require(isinstance(settings, dict), 'SETTINGS_INVALID')
    require(settings.get('model') == persistent.MODEL_ID
            and settings.get('revision') == persistent.REVISION
            and settings.get('language') == 'Korean'
            and type(settings.get('seed')) is int and settings['seed'] == 20261205,
            'SETTINGS_INVALID')
    options = getattr(persistent, 'GENERATION_OPTIONS', None)
    parameters = settings.get('generation_parameters')
    require(isinstance(options, dict) and isinstance(parameters, dict), 'SETTINGS_INVALID')
    # JSON equality also distinguishes booleans from integers and rejects NaN.
    try:
        require(json.dumps(parameters, sort_keys=True, allow_nan=False)
                == json.dumps(options, sort_keys=True, allow_nan=False), 'SETTINGS_INVALID')
    except (TypeError, ValueError):
        raise PrepError('SETTINGS_INVALID') from None
    targets = settings.get('targets')
    require(isinstance(targets, list) and len(targets) == 4, 'SETTINGS_INVALID')
    for target in targets:
        persistent.validate_target(target, settings['language'])
    slot = job.get('target_slot')
    require(type(slot) is int and 0 <= slot < 4, 'JOB_INVALID')
    return settings, slot


def _bindings(job):
    bindings = job.get('reference_bindings')
    require(isinstance(bindings, list) and 1 <= len(bindings) <= 4, 'JOB_INVALID')
    seen = set()
    for item in bindings:
        require(isinstance(item, dict) and set(item) == {'candidate_id', 'approval_binding'}, 'JOB_INVALID')
        candidate, binding = item['candidate_id'], item['approval_binding']
        require(valid_id(candidate) and candidate not in seen, 'JOB_INVALID')
        require(isinstance(binding, str) and re.fullmatch(r'[0-9a-f]{64}', binding), 'JOB_INVALID')
        seen.add(candidate)
    return bindings


def _reference(store, binding):
    entry = store.reference(binding['candidate_id'], expected_binding=binding['approval_binding'])
    require(isinstance(entry, dict) and entry.get('candidate_id') == binding['candidate_id']
            and entry.get('approval_binding') == binding['approval_binding']
            and valid_id(entry.get('reference_id'))
            and isinstance(entry.get('session_path'), Path)
            and isinstance(entry.get('reference_audio'), Path), 'REFERENCE_INVALID')
    config = load_config(entry['session_path'])  # Existing reference/consent validator.
    config.reference.validate()
    require(config.reference.audio == entry['reference_audio'], 'REFERENCE_INVALID')
    return deepcopy(entry), config.reference


def _unchanged(current, original):
    # Includes reference ID, exported paths, exact transcript and consent snapshot.
    require(current == original, 'REFERENCE_CHANGED')


def run_job(store, session, job_id):
    """Run one queued private job, publishing items only after all rechecks pass.

    The store contract performs current approval/consent/export-hash checks on
    EVERY reference() call. A failure removes this attempt's WAVs and items and
    clears RAM prompts. No partial or revoked output is committed as completed.
    """
    require(valid_id(job_id), 'JOB_ID_INVALID')
    job, owned, outputs, directory = None, False, [], None
    try:
        job = deepcopy(store.load_job(job_id))
        require(isinstance(job, dict) and job.get('job_id') == job_id, 'JOB_INVALID')
        require(job.get('status') == 'queued', 'JOB_NOT_QUEUED')
        require(not job.get('items'), 'JOB_INVALID')
        owned = True
        settings, slot = _settings(job)
        bindings = _bindings(job)
        originals = [_reference(store, binding) for binding in bindings]
        directory = local_path(str(store.job_output(job_id)), Path.cwd())
        directory.mkdir(exist_ok=True)
        directory = local_path(str(directory), Path.cwd())
        job.update(status='running', items=[], error=None)
        store.write_job(job)
        items = []
        for binding, original in zip(bindings, originals):
            current = _reference(store, binding)  # Immediately BEFORE generation.
            _unchanged(current, original)
            audio_id = uuid.uuid4().hex
            output = inside(directory / (audio_id + '.wav'), directory)
            require(not output.exists(), 'OUTPUT_INVALID')
            outputs.append(output)  # Also clean a partially written WAV on failure.
            metrics = session.generate(current[1], settings['targets'][slot],
                settings['language'], output, settings['seed'])
            _unchanged(_reference(store, binding), original)  # AFTER generation.
            output = inside(output, directory)
            require(output.is_file() and output.stat().st_size > 0, 'OUTPUT_INVALID')
            require(isinstance(metrics, dict), 'OUTPUT_INVALID')
            items.append({'audio_id': audio_id, 'candidate_id': binding['candidate_id'],
                'reference_id': current[0]['reference_id'], 'target_slot': slot,
                'approval_binding': binding['approval_binding'], 'wav': output.name,
                'metrics': metrics, 'audio_sha256': digest(output), 'rating': None})
        # A reference used early can be revoked while a later one is generating.
        for binding, original in zip(bindings, originals):
            _unchanged(_reference(store, binding), original)
        job.update(status='completed', items=items, error=None)
        store.write_job(job)
    except (Exception, KeyboardInterrupt) as error:
        code = 'INTERRUPTED' if isinstance(error, KeyboardInterrupt) else failure_code(error)
        try:
            session.clear_prompt()
        except Exception:
            pass
        for output in outputs:
            try:
                inside(output, directory).unlink(missing_ok=True)
            except Exception:
                pass  # Failed jobs expose no items even if file cleanup fails.
        if owned:
            job.update(status='failed', items=[], error=code)
            try:
                store.write_job(job)
            except Exception:
                code = 'JOB_FAILED'
        raise PrepError(code) from None


def read_command(source):
    line = source.readline(MAX_LINE + 1)
    if not line:
        return None
    value = decode_line(line)
    action = value.get('action')
    if action == 'generate' and set(value) == {'action', 'job_id'}:
        require(valid_id(value['job_id']), 'JOB_ID_INVALID')
    else:
        require(action in ('clear_cache', 'unload', 'exit') and set(value) == {'action'}, 'COMMAND_INVALID')
    return value


def emit(sink, kind, **values):
    event = filter_event({'kind': kind, **values})
    if event is None:
        event = {'kind': 'error', 'code': 'WORKER_FAILED'}
    sink.write(json.dumps(event, ensure_ascii=True, allow_nan=False, separators=(',', ':')) + '\n')
    sink.flush()


def serve(store, session, source, sink):
    """Single command loop; EOF and exit both release the persistent session."""
    try:
        emit(sink, 'ready')
        while True:
            try:
                command = read_command(source)
            except PrepError as error:
                emit(sink, 'error', code=safe_code(error))
                break  # Fail closed; never drain an unbounded malformed command.
            if command is None or command['action'] == 'exit':
                break
            action = command['action']
            job = {'job_id': command['job_id']} if action == 'generate' else {}
            try:
                if action == 'generate':
                    run_job(store, session, command['job_id'])
                    emit(sink, 'complete', **job)
                elif action == 'clear_cache':
                    session.clear_prompt()
                    emit(sink, 'cache_cleared')
                elif action == 'unload':
                    session.close()
                    emit(sink, 'unloaded')
            except (Exception, KeyboardInterrupt) as error:
                code = 'INTERRUPTED' if isinstance(error, KeyboardInterrupt) else failure_code(error)
                emit(sink, 'error', code=code, **job)
    finally:
        try:
            session.close()
        except Exception:
            emit(sink, 'error', code='CLEANUP_FAILED')


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise PrepError('ARGUMENT_INVALID')


def main(argv=None):
    faulthandler.disable()
    # Keep exactly one protocol handle; discard all Python/native stdout/stderr
    # for the whole private lifecycle, including imports, store IO and shutdown.
    with os.fdopen(os.dup(sys.stdout.fileno()), 'w', encoding='ascii', buffering=1) as sink:
        try:
            with quiet():
                block_network()
                offline()  # Before private access or optional/model library imports.
                parser = _Parser(add_help=False, allow_abbrev=False)
                parser.add_argument('--config', required=True)
                parser.add_argument('--recording', required=True)
                parser.add_argument('--synthetic', action='store_true')
                args = parser.parse_args(argv)
                require(valid_id(args.recording), 'RECORDING_ID_INVALID')
                from voiceprep.validation_store import ValidationStore
                store = ValidationStore(args.config, args.recording, synthetic=args.synthetic)
                session = PersistentSession(prompt_cache_capacity=4)
                serve(store, session, sys.stdin.buffer, sink)
            return 0
        except (Exception, KeyboardInterrupt) as error:
            code = 'INTERRUPTED' if isinstance(error, KeyboardInterrupt) else failure_code(error)
            emit(sink, 'error', code=code)
            return 1


if __name__ == '__main__':
    raise SystemExit(main())
