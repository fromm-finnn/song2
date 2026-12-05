"""Stdlib-only, serialized control pipe to the separate validation environment.

`running` describes the child process, never CUDA/model readiness. No job data is
read here. Only a job UUID crosses the pipe; the child owns private store access.
"""
import json
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import time

from .common import PROJECT, PrepError

MAX_LINE = 512
QUEUE_CAPACITY = 8
ERROR_CODES = frozenset({
    'ARGUMENT_INVALID', 'COMMAND_INVALID', 'JOB_ID_INVALID', 'RECORDING_ID_INVALID',
    'JOB_INVALID', 'JOB_NOT_QUEUED', 'SETTINGS_INVALID', 'REFERENCE_INVALID',
    'REFERENCE_CHANGED', 'OUTPUT_INVALID', 'JOB_FAILED', 'WORKER_FAILED',
    'WORKER_START_FAILED', 'WORKER_EXITED', 'WORKER_TIMEOUT', 'WORKER_IO_FAILED',
    'PROTOCOL_INVALID', 'TIMEOUT_INVALID', 'CLEANUP_FAILED', 'INTERRUPTED',
    'NETWORK_DISABLED', 'CONSENT_REQUIRED', 'CONSENT_SCOPE_REQUIRED',
    'CLONING_CONSENT_REQUIRED', 'ANALYSIS_CONSENT_REQUIRED', 'HUMAN_REVIEW_REQUIRED',
    'APPROVAL_STALE', 'EXPORT_HASH_MISMATCH', 'REFERENCE_TRANSCRIPT_REQUIRED',
    'CONFIG_INVALID', 'TARGET_INVALID', 'LANGUAGE_INVALID',
    'ENVIRONMENT_VERSION_CHANGED', 'CUDA_BF16_REQUIRED', 'MODEL_SNAPSHOT_INVALID',
    'MODEL_DEVICE_INVALID', 'ATTENTION_BACKEND_INVALID', 'REFERENCE_FORMAT_INVALID',
    'GENERATED_AUDIO_INVALID', 'REFERENCE_SIZE_INVALID', 'REFERENCE_READ_FAILED',
    'INFERENCE_FAILED', 'CUDA_OOM', 'LOCAL_PATH_REQUIRED',
    'PRIVATE_FILES_OUTSIDE_PROJECT_REQUIRED',
    'APPROVED_REFERENCE_REQUIRED', 'EXPORTED_REFERENCE_CHANGED',
    'REFERENCE_EXPORT_REQUIRED', 'REFERENCE_VALIDATION_FAILED',
    'COMPARISON_SETTINGS_CHANGED', 'VALIDATION_JOB_INVALID', 'GENERATED_AUDIO_CHANGED',
})


def valid_id(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{32}', value) is not None


def safe_code(error, default='WORKER_FAILED'):
    # Never stringify an arbitrary library exception or forward its payload.
    value = error.args[0] if isinstance(error, PrepError) and error.args else None
    return value if isinstance(value, str) and value in ERROR_CODES else default


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError()
        result[key] = value
    return result


def decode_line(line):
    """Decode one complete bounded ASCII protocol line, rejecting duplicate keys."""
    if not isinstance(line, bytes) or not 0 < len(line) <= MAX_LINE or not line.endswith(b'\n'):
        raise PrepError('PROTOCOL_INVALID')
    try:
        value = json.loads(line.decode('ascii'), object_pairs_hook=_pairs,
                           parse_constant=lambda _: None)
    except (ValueError, UnicodeError, RecursionError):
        raise PrepError('PROTOCOL_INVALID') from None
    if not isinstance(value, dict):
        raise PrepError('PROTOCOL_INVALID')
    return value


def filter_event(value):
    """Exact field allowlist; arbitrary diagnostics never enter the event queue."""
    if not isinstance(value, dict):
        return None
    kind = value.get('kind')
    if kind in ('ready', 'cache_cleared', 'unloaded') and set(value) == {'kind'}:
        return {'kind': kind}
    if kind == 'complete' and set(value) == {'kind', 'job_id'} and valid_id(value['job_id']):
        return {'kind': kind, 'job_id': value['job_id']}
    if kind == 'error' and set(value) in ({'kind', 'code'}, {'kind', 'code', 'job_id'}):
        code = value.get('code')
        if not isinstance(code, str) or code not in ERROR_CODES:
            return None
        if 'job_id' in value and not valid_id(value['job_id']):
            return None
        return dict(value)
    return None


def _read_events(stream, events, failed):
    try:
        while True:
            line = stream.readline(MAX_LINE + 1)
            if not line:
                events.put_nowait({'kind': 'error', 'code': 'WORKER_EXITED'})
                return
            event = filter_event(decode_line(line))
            if event is None:
                raise PrepError('PROTOCOL_INVALID')
            events.put_nowait(event)
    except Exception:
        # Includes oversized/invalid output and queue overflow; retain no raw line.
        failed.set()
        try:
            events.put_nowait({'kind': 'error', 'code': 'PROTOCOL_INVALID'})
        except queue.Full:
            pass  # An existing queued event will wake _receive, which checks failed.


class PersistentBridge:
    worker_module = 'local_tts.validation_worker'

    def __init__(self, config_path, recording, synthetic=False):
        if not valid_id(recording):
            raise PrepError('RECORDING_ID_INVALID')
        if type(synthetic) is not bool:
            raise PrepError('ARGUMENT_INVALID')
        try:
            path = os.fspath(config_path)
            if (not isinstance(path, str) or not path.strip() or '://' in path
                    or path.startswith(('\\\\', '//')) or any(c in path for c in '\x00\r\n')):
                raise ValueError()
            self._config_path = str(Path(os.path.abspath(path)))
        except Exception:
            raise PrepError('ARGUMENT_INVALID') from None
        self._recording, self._synthetic = recording, synthetic
        self._lock = threading.Lock()
        self._child = self._events = self._failed = self._reader = None

    @property
    def running(self):
        # HTTP state polling must not wait for the lock held during a long RPC.
        child = self._child
        return child is not None and child.poll() is None

    def _discard(self):
        child, reader = self._child, self._reader
        self._child = self._events = self._failed = self._reader = None
        if child is None:
            return
        problem = False
        try:
            if child.poll() is None:
                child.kill()  # Only the Popen handle owned by this bridge.
            child.wait(timeout=5)
        except Exception:
            problem = True
        finally:
            for stream in (child.stdin, child.stdout):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    problem = True
            if reader is not None:
                reader.join(timeout=1)
        if problem:
            raise PrepError('CLEANUP_FAILED')

    def _invalidate(self):
        try:
            self._discard()
        except PrepError:
            pass  # Preserve the original fixed failure code.

    def _receive(self, deadline):
        if self._failed.is_set():
            raise PrepError('PROTOCOL_INVALID')
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise PrepError('WORKER_TIMEOUT')
        try:
            event = self._events.get(timeout=remaining)
        except queue.Empty:
            raise PrepError('WORKER_TIMEOUT') from None
        if self._failed.is_set():
            raise PrepError('PROTOCOL_INVALID')
        return event

    def _expect(self, kind, deadline, job_id=None):
        event = self._receive(deadline)
        if 'job_id' in event and event['job_id'] != job_id:
            raise PrepError('PROTOCOL_INVALID')
        if event['kind'] == 'error':
            raise PrepError(event['code'])
        if event != ({'kind': kind, 'job_id': job_id} if job_id else {'kind': kind}):
            raise PrepError('PROTOCOL_INVALID')

    def _start(self, deadline):
        if self._child is not None:
            if self._child.poll() is None:
                return
            self._discard()
        command = [str(PROJECT / '.venv-zstts' / 'Scripts' / 'python.exe'),
                   '-u', '-m', self.worker_module,
                   '--config', self._config_path, '--recording', self._recording]
        if self._synthetic:
            command.append('--synthetic')
        environment = os.environ.copy()
        environment.update(PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', PYTHONFAULTHANDLER='0')
        try:
            self._child = subprocess.Popen(
                command, cwd=PROJECT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, bufsize=0, env=environment,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            self._events = queue.Queue(maxsize=QUEUE_CAPACITY)
            self._failed = threading.Event()
            self._reader = threading.Thread(target=_read_events,
                args=(self._child.stdout, self._events, self._failed), daemon=True)
            self._reader.start()
        except Exception:
            raise PrepError('WORKER_START_FAILED') from None
        self._expect('ready', deadline)

    def _send(self, action, job_id=None):
        command = {'action': action}
        if job_id is not None:
            command['job_id'] = job_id
        line = (json.dumps(command, separators=(',', ':'), ensure_ascii=True) + '\n').encode('ascii')
        try:
            written = self._child.stdin.write(line)
            if written != len(line):
                raise OSError()
            self._child.stdin.flush()
        except Exception:
            raise PrepError('WORKER_IO_FAILED') from None

    def generate(self, job_id, timeout=900):
        if not valid_id(job_id):
            raise PrepError('JOB_ID_INVALID')
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise PrepError('TIMEOUT_INVALID')
        with self._lock:
            deadline = time.monotonic() + timeout
            try:
                self._start(deadline)
                self._send('generate', job_id)
                self._expect('complete', deadline, job_id)
            except PrepError:
                self._invalidate()
                raise
            except Exception:
                self._invalidate()
                raise PrepError('WORKER_FAILED') from None

    def _control(self, action, kind):
        with self._lock:
            if self._child is None:
                return  # Clearing/releasing an unused bridge never starts a child.
            try:
                self._send(action)
                self._expect(kind, time.monotonic() + 30)
            except PrepError:
                self._invalidate()
                raise
            except Exception:
                self._invalidate()
                raise PrepError('WORKER_FAILED') from None

    def clear_cache(self):
        self._control('clear_cache', 'cache_cleared')

    def unload(self):
        self._control('unload', 'unloaded')

    def close(self):
        with self._lock:
            if self._child is None:
                return
            try:
                if self._child.poll() is None:
                    self._send('exit')
                    self._child.wait(timeout=5)
            except Exception:
                pass  # A stuck child is killed/reaped by _discard, never retried.
            self._discard()
