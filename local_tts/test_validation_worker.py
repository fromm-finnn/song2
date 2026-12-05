"""Owned fixtures and a fabricated backend only; no model/GPU execution."""
from contextlib import nullcontext, redirect_stdout, redirect_stderr
from copy import deepcopy
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

from local_tts import persistent, validation_worker as worker
from voiceprep.common import PrepError

SENTINEL = 'OWNED-FABRICATED-PRIVATE-SENTINEL'


class MockBackend:
    """Fabricated bytes and timings; these are never GPU measurements."""
    runtime = {'backend': 'mock-no-model-no-gpu'}

    def __init__(self):
        self.calls = []
        self.after_synthesis = lambda: None

    def load(self):
        self.calls.append('load')

    def timed(self, action):
        return action(), {'seconds': 0.01, 'after': {}}

    def prompt(self, data, transcript):
        self.calls.append('prompt')
        return object()

    def synthesize(self, prompt, text, language, seed):
        self.calls.append((text, language, seed))
        self.after_synthesis()
        return [0.1] * 100, 100

    def save_wav(self, output, samples, rate):
        with output.open('xb') as stream:
            stream.write(b'fabricated-test-bytes-not-speech')

    def collect(self):
        pass

    def steady_memory(self):
        return {}

    def close(self):
        self.calls.append('close')


class MockStore:
    def __init__(self, root):
        self.root = root
        self.jobs, self.entries, self.configs = {}, {}, {}
        self.revoked = set()
        self.writes, self.reference_calls = [], []
        consent = dict.fromkeys(('speaker_permission', 'rights_holder_permission',
            'voice_cloning_allowed', 'local_processing_allowed', 'reviewed_by_user'), True)
        consent.update(scope='local_research', evidence_note=SENTINEL)
        for index in range(5):
            cid = uuid.uuid4().hex
            folder = root / cid
            folder.mkdir()
            audio = folder / 'reference.wav'
            audio.write_bytes(('fabricated-reference-' + str(index)).encode('ascii'))
            path = folder / 'session.private.json'
            self.entries[cid] = {'candidate_id': cid, 'approval_binding': str(index) * 64,
                'reference_id': uuid.uuid4().hex, 'session_path': path, 'reference_audio': audio}
            reference = persistent.Reference(audio, SENTINEL + str(index), consent.copy(), True)
            self.configs[path] = persistent.SessionConfig(reference, root, ['unused'])

    def job(self, count=2, slot=1, candidates=None):
        job_id = uuid.uuid4().hex
        candidates = list(self.entries)[:count] if candidates is None else candidates
        self.jobs[job_id] = {'schema': 'songi-reference-comparison-v1', 'job_id': job_id,
            'recording_id': 'f' * 32, 'conditions_hash': 'a' * 64, 'status': 'queued',
            'settings': {'model': persistent.MODEL_ID, 'revision': persistent.REVISION,
                'language': 'Korean', 'seed': 20261205,
                'targets': ['public target 0', 'public target 1', 'public target 2', 'public target 3'],
                'generation_parameters': deepcopy(persistent.GENERATION_OPTIONS),
                'prompt_cache_capacity': 4, 'max_references': 4,
                'supports_emotion_instruction': False},
            'target_slot': slot, 'reference_bindings': [
                {key: self.entries[cid][key] for key in ('candidate_id', 'approval_binding')}
                for cid in candidates], 'items': [], 'error': None}
        return job_id

    def reference(self, candidate_id, expected_binding=None):
        self.reference_calls.append(candidate_id)
        if candidate_id in self.revoked or expected_binding != self.entries[candidate_id]['approval_binding']:
            raise PrepError('APPROVAL_STALE')
        return deepcopy(self.entries[candidate_id])

    def load_job(self, job_id):
        return deepcopy(self.jobs[job_id])

    def job_output(self, job_id):
        path = self.root / 'runs' / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_job(self, job):
        self.jobs[job['job_id']] = deepcopy(job)
        self.writes.append(deepcopy(job))


class ValidationWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = MockStore(Path(self.temporary.name))
        self.backend = MockBackend()
        self.session = persistent.PersistentSession(lambda: self.backend, prompt_cache_capacity=4)
        self.addCleanup(self.session.close)
        loader = patch.object(worker, 'load_config', side_effect=lambda path: self.store.configs[path])
        loader.start()
        self.addCleanup(loader.stop)

    def assert_failed(self, job_id, code):
        with self.assertRaises(PrepError) as caught:
            worker.run_job(self.store, self.session, job_id)
        self.assertEqual(caught.exception.args, (code,))
        job = self.store.jobs[job_id]
        self.assertEqual((job['status'], job['error'], job['items']), ('failed', code, []))
        self.assertNotIn('error_code', job)
        self.assertEqual(list(self.store.job_output(job_id).glob('*.wav')), [])

    def test_four_references_same_settings_and_persistent_ram_cache_across_jobs(self):
        first = self.store.job(count=4)
        worker.run_job(self.store, self.session, first)
        self.assertEqual(self.session.loads, 1)
        self.assertEqual(self.session.builds, 4)
        second = self.store.job(count=4)
        worker.run_job(self.store, self.session, second)
        self.assertEqual(self.session.loads, 1)
        self.assertEqual(self.session.builds, 4)
        self.assertEqual(self.backend.calls.count('load'), 1)
        self.assertEqual([call for call in self.backend.calls if isinstance(call, tuple)],
                         [('public target 1', 'Korean', 20261205)] * 8)
        self.assertEqual([x['status'] for x in self.store.writes],
                         ['running', 'completed', 'running', 'completed'])
        job = self.store.jobs[second]
        self.assertIsNone(job['error'])
        self.assertNotIn('error_code', job)
        for item in job['items']:
            self.assertEqual(set(item), {'audio_id', 'candidate_id', 'reference_id', 'target_slot',
                'approval_binding', 'wav', 'metrics', 'audio_sha256', 'rating'})
            self.assertIsNone(item['rating'])
            self.assertTrue(item['metrics']['cache_hit'])
            self.assertEqual(item['metrics']['generation_options'], persistent.GENERATION_OPTIONS)
            self.assertEqual(item['metrics']['runtime'], MockBackend.runtime)
            self.assertEqual(item['wav'], item['audio_id'] + '.wav')
            audio = self.store.job_output(second) / item['wav']
            self.assertEqual(item['audio_sha256'], hashlib.sha256(audio.read_bytes()).hexdigest())

    def test_fifth_reference_evicts_lru_without_reloading_model(self):
        worker.run_job(self.store, self.session, self.store.job(count=4))
        candidates = list(self.store.entries)
        worker.run_job(self.store, self.session, self.store.job(candidates=[candidates[4]]))
        last = self.store.job(candidates=[candidates[1], candidates[0]])
        worker.run_job(self.store, self.session, last)
        items = self.store.jobs[last]['items']
        self.assertTrue(items[0]['metrics']['cache_hit'])
        self.assertFalse(items[1]['metrics']['cache_hit'])
        self.assertEqual(self.session.loads, 1)
        self.assertEqual(self.session.builds, 6)

    def test_revoked_before_generation_does_not_load_backend(self):
        job_id = self.store.job()
        self.store.revoked.add(next(iter(self.store.entries)))
        self.assert_failed(job_id, 'APPROVAL_STALE')
        self.assertEqual(self.session.loads, 0)

    def test_revoked_during_generation_removes_wav_and_clears_prompts(self):
        job_id = self.store.job(count=1)
        cid = self.store.jobs[job_id]['reference_bindings'][0]['candidate_id']
        self.backend.after_synthesis = lambda: self.store.revoked.add(cid)
        self.assert_failed(job_id, 'APPROVAL_STALE')
        self.assertEqual(len([x for x in self.backend.calls if isinstance(x, tuple)]), 1)
        self.assertEqual(len(self.session._prompts), 0)

    def test_final_recheck_catches_earlier_reference_revoked_during_later_generation(self):
        job_id = self.store.job(count=2)
        first = self.store.jobs[job_id]['reference_bindings'][0]['candidate_id']
        def revoke_on_second():
            if len([x for x in self.backend.calls if isinstance(x, tuple)]) == 2:
                self.store.revoked.add(first)
        self.backend.after_synthesis = revoke_on_second
        self.assert_failed(job_id, 'APPROVAL_STALE')
        self.assertEqual(len(self.session._prompts), 0)

    def test_changed_export_or_consent_after_generation_fails_closed(self):
        for change in ('reference_id', 'consent'):
            with self.subTest(change=change):
                job_id = self.store.job(count=1)
                cid = self.store.jobs[job_id]['reference_bindings'][0]['candidate_id']
                entry = self.store.entries[cid]
                def mutate():
                    if change == 'reference_id':
                        entry['reference_id'] = uuid.uuid4().hex
                    else:
                        path = entry['session_path']
                        config = self.store.configs[path]
                        consent = dict(config.reference.consent, voice_cloning_allowed=False)
                        self.store.configs[path] = replace(config, reference=replace(config.reference, consent=consent))
                self.backend.after_synthesis = mutate
                self.assert_failed(job_id, 'REFERENCE_CHANGED' if change == 'reference_id' else 'CONSENT_REQUIRED')

    def test_fixed_settings_and_all_eleven_generation_options_are_required(self):
        changes = [('model', 'other'), ('revision', 'other'), ('language', 'English'),
                   ('seed', True), ('seed', 1), ('targets', ['only one']),
                   ('generation_parameters', {'max_new_tokens': 512, 'do_sample': True}),
                   ('generation_parameters', dict(persistent.GENERATION_OPTIONS, non_streaming_mode=True)),
                   ('generation_parameters', dict(persistent.GENERATION_OPTIONS, do_sample=1))]
        self.assertEqual(len(persistent.GENERATION_OPTIONS), 11)
        self.assertIs(persistent.GENERATION_OPTIONS['non_streaming_mode'], False)
        for field, value in changes:
            with self.subTest(field=field, value=value):
                job_id = self.store.job(count=1)
                self.store.jobs[job_id]['settings'][field] = value
                self.assert_failed(job_id, 'SETTINGS_INVALID')
        self.assertEqual(self.session.loads, 0)

    def test_invalid_ref_count_duplicates_and_slot_are_rejected(self):
        for count in (0, 5):
            self.assert_failed(self.store.job(count=count), 'JOB_INVALID')
        cid = next(iter(self.store.entries))
        self.assert_failed(self.store.job(candidates=[cid, cid]), 'JOB_INVALID')
        for slot in (True, -1, 4):
            self.assert_failed(self.store.job(count=1, slot=slot), 'JOB_INVALID')
        self.assertEqual(self.session.loads, 0)

    def test_completed_job_is_never_regenerated_or_overwritten(self):
        job_id = self.store.job(count=1)
        worker.run_job(self.store, self.session, job_id)
        original = deepcopy(self.store.jobs[job_id])
        with self.assertRaisesRegex(PrepError, '^JOB_NOT_QUEUED$'):
            worker.run_job(self.store, self.session, job_id)
        self.assertEqual(self.store.jobs[job_id], original)
        self.assertEqual(self.session.requests, 1)

    def test_backend_exception_and_diagnostics_do_not_escape(self):
        def fail():
            print(SENTINEL)
            print(SENTINEL, file=sys.stderr)
            os.write(1, SENTINEL.encode('ascii'))
            os.write(2, SENTINEL.encode('ascii'))
            raise RuntimeError(SENTINEL)
        self.backend.after_synthesis = fail
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assert_failed(self.store.job(count=1), 'INFERENCE_FAILED')
        self.assertNotIn(SENTINEL, out.getvalue() + err.getvalue())
        self.assertEqual(self.backend.calls.count('load'), 1)  # No retry/fallback.

    def test_store_codes_are_preserved_and_unknown_errors_redacted(self):
        for code in ('APPROVED_REFERENCE_REQUIRED', 'EXPORTED_REFERENCE_CHANGED',
                     'REFERENCE_EXPORT_REQUIRED', 'REFERENCE_VALIDATION_FAILED',
                     'COMPARISON_SETTINGS_CHANGED', 'VALIDATION_JOB_INVALID',
                     'GENERATED_AUDIO_CHANGED', SENTINEL):
            with self.subTest(code=code):
                job_id = self.store.job(count=1)
                with patch.object(self.store, 'reference', side_effect=PrepError(code)):
                    self.assert_failed(job_id, 'JOB_FAILED' if code == SENTINEL else code)

    def test_serve_emits_only_lifecycle_and_job_uuid_and_closes_on_eof(self):
        job_id = self.store.job(count=1)
        source = io.BytesIO(('\n'.join(json.dumps(value) for value in (
            {'action': 'generate', 'job_id': job_id}, {'action': 'clear_cache'},
            {'action': 'unload'})) + '\n').encode('ascii'))
        sink = io.StringIO()
        worker.serve(self.store, self.session, source, sink)
        self.assertEqual([json.loads(line) for line in sink.getvalue().splitlines()], [
            {'kind': 'ready'}, {'kind': 'complete', 'job_id': job_id},
            {'kind': 'cache_cleared'}, {'kind': 'unloaded'}])
        self.assertIsNone(self.session._backend)
        self.assertNotIn(SENTINEL, sink.getvalue())

    def test_serve_failure_has_only_fixed_code_and_uuid_then_releases_on_exit(self):
        job_id = self.store.job(count=1)
        self.store.revoked.add(next(iter(self.store.entries)))
        source = io.BytesIO((json.dumps({'action': 'generate', 'job_id': job_id})
                             + '\n{"action":"exit"}\n').encode('ascii'))
        sink = io.StringIO()
        worker.serve(self.store, self.session, source, sink)
        self.assertEqual([json.loads(x) for x in sink.getvalue().splitlines()], [
            {'kind': 'ready'}, {'kind': 'error', 'code': 'APPROVAL_STALE', 'job_id': job_id}])
        self.assertEqual(self.session.loads, 0)

    def test_eof_releases_loaded_mock_backend_without_an_unload_command(self):
        job_id = self.store.job(count=1)
        source = io.BytesIO((json.dumps({'action': 'generate', 'job_id': job_id}) + '\n').encode('ascii'))
        worker.serve(self.store, self.session, source, io.StringIO())
        self.assertEqual(self.backend.calls.count('load'), 1)
        self.assertEqual(self.backend.calls.count('close'), 1)
        self.assertIsNone(self.session._backend)

    def test_commands_reject_private_payloads_duplicates_and_unbounded_lines(self):
        for line in (b'{"action":"generate","job_id":"bad"}\n',
                     b'{"action":"unload","text":"secret"}\n',
                     b'{"action":"unload","job_id":"' + b'a' * 32 + b'"}\n',
                     b'{"action":"unload","action":"exit"}\n',
                     b'x' * (worker.MAX_LINE + 2), b'{"action":"exit"}', b'[]\n'):
            with self.subTest(line=line[:40]), self.assertRaises(PrepError):
                worker.read_command(io.BytesIO(line))
        self.assertIsNone(worker.read_command(io.BytesIO()))

    def test_startup_offline_before_store_and_capacity_four_without_eager_generate(self):
        order, sink = [], io.StringIO()
        protocol = Mock()
        protocol.__enter__ = Mock(return_value=sink)
        protocol.__exit__ = Mock(return_value=False)
        fake_session = Mock()
        def store_factory(*args, **kwargs):
            self.assertEqual(order, ['network', 'offline'])
            return self.store
        module = SimpleNamespace(ValidationStore=store_factory)
        with patch.dict(sys.modules, {'voiceprep.validation_store': module}), \
                patch.object(worker, 'block_network', side_effect=lambda: order.append('network')), \
                patch.object(worker, 'offline', side_effect=lambda: order.append('offline')), \
                patch.object(worker, 'quiet', return_value=nullcontext()), \
                patch.object(worker.os, 'dup', return_value=999), \
                patch.object(worker.os, 'fdopen', return_value=protocol), \
                patch.object(worker, 'PersistentSession', return_value=fake_session) as factory, \
                patch.object(worker.sys, 'stdout', Mock()), \
                patch.object(worker.sys, 'stdin', SimpleNamespace(buffer=io.BytesIO())):
            result = worker.main(['--config', 'owned.mock.json', '--recording', 'f' * 32])
        self.assertEqual(result, 0)
        factory.assert_called_once_with(prompt_cache_capacity=4)
        fake_session.generate.assert_not_called()
        fake_session.close.assert_called_once_with()
        self.assertEqual(json.loads(sink.getvalue()), {'kind': 'ready'})


if __name__ == '__main__':
    unittest.main()
