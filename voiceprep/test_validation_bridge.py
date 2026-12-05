"""Mock-child pipe/lifecycle tests. Never launch Python, models, or CUDA."""
import io
import json
import queue
import subprocess
import threading
import time
import unittest
from unittest.mock import patch

from voiceprep import validation_bridge as bridge
from voiceprep.common import PROJECT, PrepError

JOB = 'a' * 32
OTHER = 'b' * 32
RECORDING = 'c' * 32
SENTINEL = 'OWNED-FABRICATED-PRIVATE-SENTINEL'


class MockOutput:
    def __init__(self):
        self.lines = queue.Queue()
        self.limits = []
        self.closed = False

    def push(self, event):
        self.lines.put((json.dumps(event) + '\n').encode('ascii'))

    def readline(self, limit):
        self.limits.append(limit)
        return self.lines.get(timeout=5)[:limit]

    def close(self):
        self.closed = True
        self.lines.put(b'')


class MockInput:
    def __init__(self, child):
        self.child = child
        self.pending = []
        self.written = []
        self.closed = False

    def write(self, line):
        self.written.append(line)
        self.pending.append(line)
        return len(line)

    def flush(self):
        for line in self.pending:
            value = json.loads(line)
            self.child.commands.append(value)
            self.child.respond(value)
        self.pending.clear()

    def close(self):
        self.closed = True


class MockChild:
    def __init__(self, ready=True):
        self.stdout = MockOutput()
        self.stdin = MockInput(self)
        self.commands = []
        self.returncode = None
        self.kill_count = 0
        self.respond = self.default_response
        if ready:
            self.stdout.push({'kind': 'ready'})

    def default_response(self, command):
        action = command['action']
        if action == 'exit':
            self.returncode = 0
            self.stdout.lines.put(b'')
        elif action == 'generate':
            self.stdout.push({'kind': 'complete', 'job_id': command['job_id']})
        else:
            self.stdout.push({'kind': {'clear_cache': 'cache_cleared', 'unload': 'unloaded'}[action]})

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired('mock child', timeout)
        return self.returncode

    def kill(self):
        self.kill_count += 1
        self.returncode = -9
        self.stdout.lines.put(b'')


class ValidationBridgeTests(unittest.TestCase):
    def setUp(self):
        self.child = MockChild()
        popen = patch.object(bridge.subprocess, 'Popen', return_value=self.child)
        self.popen = popen.start()
        self.addCleanup(popen.stop)
        self.bridge = bridge.PersistentBridge('owned.mock.json', RECORDING)
        self.addCleanup(self.bridge.close)

    def test_lazy_start_fixed_environment_and_only_opaque_commands(self):
        self.assertFalse(self.bridge.running)
        self.bridge.clear_cache()
        self.bridge.unload()
        self.popen.assert_not_called()
        self.assertIsNone(self.bridge.generate(JOB))
        self.assertTrue(self.bridge.running)
        self.bridge.generate(OTHER)
        self.bridge.clear_cache()
        self.bridge.unload()
        self.assertTrue(self.bridge.running)  # Process state, never a CUDA claim.
        self.assertEqual(self.popen.call_count, 1)
        args, kwargs = self.popen.call_args
        self.assertEqual(args[0], [str(PROJECT / '.venv-zstts' / 'Scripts' / 'python.exe'),
            '-u', '-m', 'local_tts.validation_worker', '--config', self.bridge._config_path,
            '--recording', RECORDING])
        self.assertEqual(kwargs['cwd'], PROJECT)
        self.assertIs(kwargs['stderr'], subprocess.DEVNULL)
        self.assertEqual(kwargs['env']['PYTHONFAULTHANDLER'], '0')
        self.assertNotIn('shell', kwargs)
        self.assertEqual(self.child.commands, [
            {'action': 'generate', 'job_id': JOB}, {'action': 'generate', 'job_id': OTHER},
            {'action': 'clear_cache'}, {'action': 'unload'}])
        self.assertTrue(all(len(line) <= bridge.MAX_LINE for line in self.child.stdin.written))
        self.assertTrue(all(limit == bridge.MAX_LINE + 1 for limit in self.child.stdout.limits))

    def test_running_property_returns_while_generate_rpc_holds_lock(self):
        sent, generation_done, state_done = threading.Event(), threading.Event(), threading.Event()
        errors, state = [], []
        def hold_response(command):
            if command['action'] == 'generate':
                sent.set()  # No completion until this test explicitly supplies it.
            else:
                self.child.default_response(command)
        self.child.respond = hold_response
        def generate():
            try:
                self.bridge.generate(JOB, timeout=5)
            except Exception as error:
                errors.append(error)
            finally:
                generation_done.set()
        def poll_state():
            state.append(self.bridge.running)
            state_done.set()
        generating = threading.Thread(target=generate, daemon=True)
        polling = threading.Thread(target=poll_state, daemon=True)
        generating.start()
        try:
            self.assertTrue(sent.wait(1))
            self.assertFalse(generation_done.is_set())
            polling.start()
            self.assertTrue(state_done.wait(0.5), 'running blocked behind the generation RPC')
            self.assertEqual(state, [True])
            self.assertFalse(generation_done.is_set())
        finally:
            self.child.stdout.push({'kind': 'complete', 'job_id': JOB})
            generating.join(timeout=2)
            if polling.ident is not None:
                polling.join(timeout=2)
        self.assertFalse(errors)
        self.assertTrue(generation_done.is_set())

    def test_generation_timeout_kills_only_owned_child_and_invalidates(self):
        self.child.respond = lambda _: None
        with self.assertRaisesRegex(PrepError, '^WORKER_TIMEOUT$'):
            self.bridge.generate(JOB, timeout=0.05)
        self.assertEqual(self.child.kill_count, 1)
        self.assertFalse(self.bridge.running)
        self.assertTrue(self.child.stdin.closed)
        self.assertTrue(self.child.stdout.closed)
        self.assertEqual(self.popen.call_count, 1)  # No retry or fallback.

    def test_startup_timeout_and_process_exit_are_fixed_errors(self):
        self.child = MockChild(ready=False)
        self.popen.return_value = self.child
        with self.assertRaisesRegex(PrepError, '^WORKER_TIMEOUT$'):
            self.bridge.generate(JOB, timeout=0.05)
        self.assertEqual(self.child.kill_count, 1)
        exited = MockChild(ready=False)
        exited.returncode = 1
        exited.stdout.lines.put(b'')
        self.popen.return_value = exited
        with self.assertRaisesRegex(PrepError, '^WORKER_EXITED$'):
            self.bridge.generate(JOB, timeout=1)
        self.assertFalse(self.bridge.running)

    def test_invalid_or_private_stdout_wakes_waiter_without_long_timeout(self):
        invalid = [b'raw ' + SENTINEL.encode('ascii') + b'\n',
            b'x' * (bridge.MAX_LINE + 1),
            b'{"kind":"complete","job_id":"' + JOB.encode('ascii') + b'","text":"private"}\n',
            b'{"kind":"ready","kind":"ready"}\n',
            b'{"kind":"error","code":"' + SENTINEL.encode('ascii') + b'"}\n']
        for line in invalid:
            with self.subTest(line=line[:35]):
                child = MockChild()
                child.respond = lambda _, child=child, line=line: child.stdout.lines.put(line)
                self.popen.return_value = child
                started = time.monotonic()
                with self.assertRaisesRegex(PrepError, '^PROTOCOL_INVALID$'):
                    self.bridge.generate(JOB, timeout=5)
                self.assertLess(time.monotonic() - started, 2)
                self.assertEqual(child.kill_count, 1)
                self.assertFalse(self.bridge.running)

    def test_wrong_job_or_unexpected_event_cannot_complete_request(self):
        for event in ({'kind': 'complete', 'job_id': OTHER}, {'kind': 'ready'},
                      {'kind': 'error', 'code': 'APPROVAL_STALE', 'job_id': OTHER}):
            with self.subTest(event=event):
                child = MockChild()
                child.respond = lambda _, child=child, event=event: child.stdout.push(event)
                self.popen.return_value = child
                with self.assertRaisesRegex(PrepError, '^PROTOCOL_INVALID$'):
                    self.bridge.generate(JOB, timeout=1)
                self.assertFalse(self.bridge.running)

    def test_store_error_codes_are_whitelisted_without_private_details(self):
        codes = {'APPROVED_REFERENCE_REQUIRED', 'EXPORTED_REFERENCE_CHANGED',
                 'REFERENCE_EXPORT_REQUIRED', 'REFERENCE_VALIDATION_FAILED',
                 'COMPARISON_SETTINGS_CHANGED', 'VALIDATION_JOB_INVALID', 'GENERATED_AUDIO_CHANGED'}
        for code in codes:
            with self.subTest(code=code):
                child = MockChild()
                child.respond = lambda _, child=child, code=code: child.stdout.push(
                    {'kind': 'error', 'code': code, 'job_id': JOB})
                self.popen.return_value = child
                with self.assertRaises(PrepError) as caught:
                    self.bridge.generate(JOB, timeout=1)
                self.assertEqual(caught.exception.args, (code,))
                self.assertFalse(self.bridge.running)

    def test_close_gracefully_exits_and_stuck_child_is_killed(self):
        self.bridge.generate(JOB)
        self.bridge.close()
        self.bridge.close()
        self.assertEqual(self.child.commands[-1], {'action': 'exit'})
        self.assertEqual(self.child.kill_count, 0)
        self.assertFalse(self.bridge.running)
        child = MockChild()
        self.popen.return_value = child
        self.bridge.generate(JOB)
        child.respond = lambda _: None
        self.bridge.close()
        self.assertEqual(child.kill_count, 1)
        self.assertFalse(self.bridge.running)

    def test_invalid_ids_and_timeouts_never_launch_child(self):
        for job in (None, '../private', 'A' * 32, SENTINEL):
            with self.assertRaisesRegex(PrepError, '^JOB_ID_INVALID$'):
                self.bridge.generate(job)
        for timeout in (True, 0, -1, float('inf'), float('nan'), '900'):
            with self.assertRaisesRegex(PrepError, '^TIMEOUT_INVALID$'):
                self.bridge.generate(JOB, timeout)
        with self.assertRaisesRegex(PrepError, '^RECORDING_ID_INVALID$'):
            bridge.PersistentBridge('owned.mock.json', SENTINEL)
        self.popen.assert_not_called()

    def test_launch_and_pipe_exceptions_are_fixed_and_not_retried(self):
        self.popen.side_effect = OSError(SENTINEL)
        with self.assertRaisesRegex(PrepError, '^WORKER_START_FAILED$'):
            self.bridge.generate(JOB)
        self.assertEqual(self.popen.call_count, 1)
        self.assertFalse(self.bridge.running)
        self.popen.side_effect = None
        with patch.object(self.child.stdin, 'write', side_effect=OSError(SENTINEL)):
            with self.assertRaisesRegex(PrepError, '^WORKER_IO_FAILED$'):
                self.bridge.generate(JOB)
        self.assertEqual(self.child.kill_count, 1)

    def test_synthetic_is_explicit_and_event_queue_is_bounded(self):
        synthetic = bridge.PersistentBridge('owned.mock.json', RECORDING, synthetic=True)
        try:
            synthetic.generate(JOB)
            self.assertEqual(self.popen.call_args.args[0][-1], '--synthetic')
            self.assertEqual(synthetic._events.maxsize, bridge.QUEUE_CAPACITY)
        finally:
            synthetic.close()
        events, failed = queue.Queue(maxsize=1), threading.Event()
        stream = io.BytesIO(b'{"kind":"ready"}\n' * 3)
        bridge._read_events(stream, events, failed)
        self.assertTrue(failed.is_set())
        self.assertEqual(events.qsize(), 1)


if __name__ == '__main__':
    unittest.main()
