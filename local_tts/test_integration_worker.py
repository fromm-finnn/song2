"""Owned fabricated references, fake backend and bounded pipes only."""
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

from local_tts import integration_worker as worker, persistent
from voiceprep.common import PrepError, write_json

RID = 'f' * 32
SECRET = 'OWNED-PRIVATE-TRANSCRIPT-SENTINEL'


def job(action='synthesize', **changes):
    value = {'schema': worker.SCHEMA, 'job_id': uuid.uuid4().hex, 'recording_id': RID,
        'status': 'queued', 'action': action, 'model': persistent.MODEL_ID,
        'revision': persistent.REVISION, 'language': 'Korean', 'seed': 20261205,
        'generation_parameters': dict(persistent.GENERATION_OPTIONS)}
    if action in ('synthesize', 'preload'):
        value.update(emotion='happy', intensity=0.6,
                     voice_style='warm', reference_mode='emotion')
    if action == 'synthesize':
        value['target_text'] = 'Owned public test target'
    value.update(changes)
    return value


def selection(fixed=False):
    return {'candidate_id': 'a' * 32, 'reference_id': 'b' * 32, 'approval_binding': 'c' * 64,
        'requested_emotion': 'happy', 'reference_emotion': 'unclassified',
        'emotion_source': 'unclassified', 'fixed': fixed, 'fallback': not fixed,
        'fallback_reason': 'FIXED_DEFAULT' if fixed else 'REQUESTED_EMOTION_UNAVAILABLE',
        'rank_score': 0.1, 'baseline_neutral_verified': False, 'reference_neutral_verified': False,
        'intensity': 0.6, 'voice_style_applied': False, 'emotion_control_verified': False,
        'calibrated': False}


class FakeBackend:
    runtime = {'private_diagnostic': SECRET}

    def __init__(self):
        self.after = lambda: None
        self.loads = self.prompts = self.closed = 0

    def load(self):
        self.loads += 1

    def timed(self, action):
        return action(), {'seconds': 0.01, 'after': {'peak_allocated_mib': 2.0}}

    def prompt(self, data, transcript):
        self.prompts += 1
        return object()

    def synthesize(self, prompt, text, language, seed):
        self.after()
        return [0.1] * 100, 100

    def save_wav(self, output, samples, sr):
        with output.open('xb') as stream:
            stream.write(b'owned-fake-audio-not-speech')

    def steady_memory(self):
        return {'allocated_mib': 1.0}

    def collect(self):
        pass

    def close(self):
        self.closed += 1


class FakeBank:
    def __init__(self, root):
        self.builds = 0
        self.revoked = False
        self.root = root
        self.choice = selection()
        self.selected_calls = []

    def build(self):
        self.builds += 1
        return self.summary()

    def summary(self):
        return {'candidates': 3, 'eligible': 1, 'human': 0, 'pseudo': 0,
                'emotion_counts': {'happy': 0, 'unclassified': 3},
                'coverage': {'happy': 0, 'unclassified': 1},
                'human_neutral_eligible': 0, 'private_text': SECRET}

    def select(self, emotion, intensity, voice_style, fixed=False):
        self.selected_calls.append((emotion, intensity, voice_style, fixed))
        return dict(self.choice, **{key: value for key, value in selection(fixed).items()
                                   if key not in ('candidate_id', 'reference_id', 'approval_binding')})

    def resolve(self, selected):
        if self.revoked:
            raise PrepError('REFERENCE_SELECTION_STALE')
        return {key: selected[key] for key in ('candidate_id', 'reference_id', 'approval_binding')} | {
            'session_path': self.root / 'owned.session.json', 'reference_audio': self.root / 'owned.wav'}


class IntegrationWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.bank = FakeBank(self.root)
        configuration = patch.object(worker, 'configuration', return_value={'_workspace': self.root})
        configuration.start()
        self.addCleanup(configuration.stop)
        self.store = worker.IntegrationStore(self.root / 'owned.config.json', RID,
                                            lambda *_: self.bank)
        consent = dict.fromkeys(('speaker_permission', 'rights_holder_permission',
            'voice_cloning_allowed', 'local_processing_allowed', 'reviewed_by_user'), True)
        consent.update(scope='local_research', evidence_note=SECRET)
        audio = self.root / 'owned.wav'
        audio.write_bytes(b'owned-reference-bytes')
        self.reference = persistent.Reference(audio, SECRET, consent)
        self.config = persistent.SessionConfig(self.reference, self.root, ['unused'])
        load = patch.object(persistent, 'load_config', side_effect=lambda _: self.config)
        load.start()
        self.addCleanup(load.stop)
        self.backend = FakeBackend()
        self.session = persistent.PersistentSession(lambda: self.backend, prompt_cache_capacity=4)
        self.addCleanup(self.session.close)

    def queue(self, **changes):
        value = job(**changes)
        path, _, _ = worker.paths(self.root, value['job_id'])
        write_json(path, value, exclusive=True)
        return value

    def run_owned(self, value):
        worker.run_job(self.store, self.session, value['job_id'])
        return tuple(worker.read_bounded(path) for path in worker.paths(self.root, value['job_id'])[:2])

    def assert_failed(self, value, code):
        with self.assertRaisesRegex(PrepError, '^' + code + '$'):
            worker.run_job(self.store, self.session, value['job_id'])
        _, result, audio = worker.paths(self.root, value['job_id'])
        self.assertFalse(result.exists())
        self.assertFalse(audio.exists())
        self.assertEqual(len(self.session._prompts), 0)

    def test_real_session_fake_backend_model_once_cache_four_and_private_result_split(self):
        first = self.queue()
        private, public = self.run_owned(first)
        warm_private, warm = self.run_owned(self.queue())
        self.assertEqual((self.backend.loads, self.backend.prompts), (1, 1))
        self.assertFalse(public['metrics']['cache_hit'])
        self.assertTrue(warm['metrics']['cache_hit'])
        self.assertEqual(warm['metrics']['prompt_cache_capacity'], 4)
        self.assertEqual(self.bank.builds, 1)
        self.assertEqual(private['selected']['candidate_id'], 'a' * 32)
        self.assertEqual(len(private['generated_audio_sha']), 64)
        self.assertIn(SECRET, json.dumps(private))  # Private metrics never read by parent.
        serialized = json.dumps(public)
        for forbidden in (SECRET, 'candidate_id', 'approval_binding', str(self.root)):
            self.assertNotIn(forbidden, serialized)
        self.assertEqual(public['filename'], first['job_id'] + '.wav')
        self.assertIsNone(public['metrics']['speaker_similarity'])
        self.assertIsNone(public['metrics']['quality'])
        self.assertEqual(public['selection']['reference_id'], 'b' * 32)
        self.assertTrue(public['selection']['fallback'])
        self.assertFalse(public['selection']['emotion_control_verified'])

    def test_bank_action_has_only_numeric_summary_and_never_loads_model(self):
        private, result = self.run_owned(self.queue(action='bank'))
        self.assertEqual(private['status'], 'completed')
        self.assertEqual(result['summary']['eligible'], 1)
        self.assertEqual(result['summary']['emotion_counts']['unclassified'], 3)
        self.assertEqual(result['summary']['selected_ready'], 1)
        self.assertEqual(result['summary']['coverage']['unclassified'], 1)
        self.assertEqual(result['summary']['human_neutral_eligible'], 0)
        self.assertNotIn(SECRET, json.dumps(result))
        self.assertNotIn('private_text', result['summary'])
        self.assertEqual(self.backend.loads, 0)
        self.assertEqual(self.bank.selected_calls, [('neutral', 0.0, 'neutral', True)])

    def test_preload_selects_approved_reference_and_reuses_official_session_without_audio(self):
        value = self.queue(action='preload')
        with patch.object(self.backend, 'synthesize', wraps=self.backend.synthesize) as synthesize, \
                patch.object(self.backend, 'save_wav', wraps=self.backend.save_wav) as save:
            private, first = self.run_owned(value)
            _, warm = self.run_owned(self.queue(action='preload'))
            synthesize.assert_not_called()
            save.assert_not_called()
        self.assertEqual(set(first), {'selection', 'metrics'})
        self.assertNotIn('generated_audio_sha', private)
        self.assertFalse(worker.paths(self.root, value['job_id'])[2].exists())
        self.assertFalse((self.root / 'processed').exists())
        self.assertEqual((self.backend.loads, self.backend.prompts), (1, 1))
        self.assertFalse(first['metrics']['cache_hit'])
        self.assertTrue(warm['metrics']['cache_hit'])
        self.assertEqual(warm['metrics']['request_index'], 0)
        self.assertEqual(warm['metrics']['preload_count'], 2)
        self.assertEqual(warm['metrics']['synthesis_s'], 0)
        self.assertEqual(warm['metrics']['wav_save_s'], 0)
        self.assertNotIn(SECRET, json.dumps(first))
        self.assertNotIn(str(self.root), json.dumps(first))
        self.assertTrue(self.run_owned(self.queue())[1]['metrics']['cache_hit'])
        self.assertEqual((self.backend.loads, self.backend.prompts), (1, 1))

    def test_preload_rechecks_current_approval_consent_and_bytes_and_publishes_no_partial_result(self):
        self.bank.revoked = True
        self.assert_failed(self.queue(action='preload'), 'REFERENCE_CHANGED')
        self.assertEqual(self.backend.loads, 0)
        self.bank.revoked = False
        prompt = self.backend.prompt
        def mutate_after_prompt(mutate):
            def build(*args):
                value = prompt(*args)
                mutate()
                return value
            return build
        def revoke_consent():
            self.config.reference = replace(self.reference,
                consent=dict(self.reference.consent, voice_cloning_allowed=False))
        for mutation, code in (
                (lambda: setattr(self.bank, 'revoked', True), 'REFERENCE_CHANGED'),
                (revoke_consent, 'CONSENT_REQUIRED'),
                (lambda: self.reference.audio.write_bytes(b'changed-owned-reference'), 'REFERENCE_CHANGED')):
            with self.subTest(code=code):
                self.backend.prompt = mutate_after_prompt(mutation)
                self.assert_failed(self.queue(action='preload'), code)
                self.bank.revoked = False
                self.config.reference = self.reference
        self.assertEqual(self.session.requests, 0)
        self.assertEqual(self.session.preloads, 2)  # Only session checks passed; worker still rejected both.
        self.assertEqual(self.backend.loads, 1)

    def test_warm_preload_detects_post_snapshot_reference_mutation(self):
        self.run_owned(self.queue(action='preload'))
        original = self.backend.steady_memory
        def mutate():
            self.reference.audio.write_bytes(b'owned-reference-mutated-on-hit')
            return original()
        self.backend.steady_memory = mutate
        self.assert_failed(self.queue(action='preload'), 'REFERENCE_CHANGED')
        self.assertEqual(self.backend.prompts, 1)

    def test_preload_strict_payload_no_path_or_candidate_override_or_target(self):
        for changes in ({'candidate_id': 'a' * 32}, {'target_text': SECRET},
                        {'reference_audio': str(self.root)}, {'seed': 0},
                        {'generation_parameters': {}}, {'reference_mode': 'arbitrary'}):
            value = job(action='preload', **changes)
            with self.subTest(changes=tuple(changes)), self.assertRaises(PrepError):
                worker.validate_job(value, value['job_id'], RID)
        value = job(action='preload')
        del value['emotion']
        with self.assertRaises(PrepError):
            worker.validate_job(value, value['job_id'], RID)
        self.assertEqual(self.backend.loads, 0)

    def test_preload_uses_existing_uuid_command_and_complete_event(self):
        value = self.queue(action='preload')
        source = io.BytesIO((json.dumps({'action': 'generate', 'job_id': value['job_id']}) + '\n').encode('ascii'))
        sink = io.StringIO()
        worker.serve(self.store, self.session, source, sink)
        self.assertEqual([json.loads(line) for line in sink.getvalue().splitlines()], [
            {'kind': 'ready'}, {'kind': 'complete', 'job_id': value['job_id']}])
        self.assertEqual(self.session.requests, 0)
        self.assertEqual(self.session.preloads, 1)
        self.assertFalse(worker.paths(self.root, value['job_id'])[2].exists())

    def test_preload_result_validator_rejects_audio_and_private_injection(self):
        value = self.queue(action='preload')
        _, result = self.run_owned(value)
        self.assertEqual(worker.validate_result(result, value), result)
        for extra in ({'filename': value['job_id'] + '.wav'}, {'transcript': SECRET}):
            with self.assertRaises(PrepError):
                worker.validate_result(dict(result, **extra), value)
        bad = deepcopy(result)
        bad['metrics']['reference_validation_before_s'] = SECRET
        with self.assertRaises(PrepError):
            worker.validate_result(bad, value)

    def test_worker_stage_timings_are_additive_numeric_sanitized_and_cache_aware(self):
        tick = iter(range(1000))
        with patch.object(worker.time, 'perf_counter', side_effect=lambda: next(tick)):
            _, cold = self.run_owned(self.queue(action='preload'))
            _, warm = self.run_owned(self.queue())
        for result in (cold, warm):
            metrics = result['metrics']
            for key in ('worker_initialization_s', 'bank_build_s', 'reference_selection_s',
                        'reference_validation_before_s', 'reference_validation_after_s', 'worker_job_total_s',
                        'backend_initialization_s', 'reference_validation_s', 'reference_recheck_s'):
                self.assertTrue(worker.number(metrics[key]))
            for key in ('reference_selection_s', 'reference_validation_before_s',
                        'reference_validation_after_s'):
                self.assertGreater(metrics[key], 0)
            self.assertGreater(metrics['worker_job_total_s'], metrics['request_total_s'])
            self.assertEqual(worker.public_metrics(metrics), metrics)
        self.assertGreater(cold['metrics']['bank_build_s'], 0)
        self.assertEqual(warm['metrics']['bank_build_s'], 0)
        self.assertEqual(warm['metrics']['model_load_s'], 0)
        self.assertEqual(warm['metrics']['prompt_build_s'], 0)
        for invalid in (True, -1, float('inf'), float('nan'), SECRET):
            self.assertNotIn('worker_job_total_s', worker.public_metrics({'worker_job_total_s': invalid}))

    def test_empty_bank_reports_no_ready_selection_without_model_or_selection(self):
        with patch.object(self.bank, 'summary', return_value={'candidates': 3, 'eligible': 0}):
            _, result = self.run_owned(self.queue(action='bank'))
        self.assertEqual(result['summary']['selected_ready'], 0)
        self.assertEqual(self.bank.selected_calls, [])
        self.assertEqual(self.backend.loads, 0)

    def test_bank_readiness_does_not_override_revoked_consent(self):
        self.bank.revoked = True
        self.assert_failed(self.queue(action='bank'), 'REFERENCE_CHANGED')
        self.assertEqual(self.backend.loads, 0)

    def test_four_prompts_are_reused_and_fifth_evicts_without_model_reload(self):
        def generate(transcript):
            self.config.reference = replace(self.reference, transcript=transcript)
            return self.run_owned(self.queue())[1]['metrics']
        for index in range(4):
            self.assertFalse(generate('owned-reference-' + str(index))['cache_hit'])
        self.assertTrue(generate('owned-reference-0')['cache_hit'])
        self.assertFalse(generate('owned-reference-4')['cache_hit'])
        self.assertTrue(generate('owned-reference-0')['cache_hit'])
        final = generate('owned-reference-1')
        self.assertFalse(final['cache_hit'])
        self.assertEqual(final['prompt_cache_size'], 4)
        self.assertEqual(final['prompt_cache_evictions'], 2)
        self.assertEqual((self.backend.loads, self.backend.prompts), (1, 6))

    def test_peak_metrics_include_load_and_prompt_and_remain_idempotent(self):
        metrics = worker.public_metrics({'synthesis_memory': {'peak_allocated_mib': 2.0},
            'model_memory': {'after': {'peak_allocated_mib': 12.0}},
            'prompt_memory': {'after': {'peak_allocated_mib': 8.0}}, 'runtime': SECRET})
        self.assertEqual(metrics['peak_allocated_mib'], 12.0)
        self.assertEqual(worker.public_metrics(metrics), metrics)

    def test_fixed_selection_is_passed_to_bank_and_not_claimed_neutral(self):
        _, result = self.run_owned(self.queue(reference_mode='fixed'))
        self.assertEqual(self.bank.selected_calls, [('happy', 0.6, 'warm', True)])
        self.assertTrue(result['selection']['fixed'])
        self.assertFalse(result['selection']['baseline_neutral_verified'])

    def test_strict_settings_and_payload_never_load_model(self):
        cases = [('seed', True), ('seed', 0), ('model', 'arbitrary'), ('revision', 'arbitrary'),
            ('language', 'English'), ('generation_parameters', {}),
            ('generation_parameters', dict(persistent.GENERATION_OPTIONS, do_sample=1)),
            ('generation_parameters', dict(persistent.GENERATION_OPTIONS, temperature=float('nan')))]
        for key, value in cases:
            item = job(**{key: value})
            with self.subTest(key=key, value=value), self.assertRaises(PrepError):
                worker.validate_job(item, item['job_id'], RID)
        for change in ({'extra': SECRET}, {'emotion': []}, {'intensity': True},
                       {'intensity': float('inf')}, {'voice_style': 'bad\x7f'},
                       {'reference_mode': 'arbitrary'}, {'target_text': '\x00'}):
            item = job(**change)
            with self.subTest(change=change), self.assertRaises((PrepError, persistent.PrivateError)):
                worker.validate_job(item, item['job_id'], RID)
        self.assertEqual(self.backend.loads, 0)

    def test_revocation_before_and_after_generation_fail_closed(self):
        self.bank.revoked = True
        self.assert_failed(self.queue(), 'REFERENCE_CHANGED')
        self.assertEqual(self.backend.loads, 0)
        self.bank.revoked = False
        self.backend.after = lambda: setattr(self.bank, 'revoked', True)
        self.assert_failed(self.queue(), 'REFERENCE_CHANGED')
        self.assertEqual(self.backend.loads, 1)

    def test_consent_and_changed_reference_bytes_rechecked_after_generation(self):
        def revoke_consent():
            self.config.reference = replace(self.reference,
                consent=dict(self.reference.consent, voice_cloning_allowed=False))
        self.backend.after = revoke_consent
        self.assert_failed(self.queue(), 'CONSENT_REQUIRED')
        self.config.reference = self.reference
        self.backend.after = lambda: self.reference.audio.write_bytes(b'changed-owned-reference')
        self.assert_failed(self.queue(), 'REFERENCE_CHANGED')

    def test_changed_private_workspace_and_recording_mismatch_fail_without_loading_model(self):
        value = self.queue(recording_id='a' * 32)
        self.assert_failed(value, 'JOB_INVALID')
        value = self.queue()
        with patch.object(worker, 'configuration', return_value={'_workspace': self.root / 'other'}):
            self.assert_failed(value, 'CONFIG_INVALID')
        self.assertEqual(self.backend.loads, 0)

    def test_replay_and_existing_output_are_preserved(self):
        value = self.queue()
        self.run_owned(value)
        job_path, result, audio = worker.paths(self.root, value['job_id'])
        original = [path.read_bytes() for path in (job_path, result, audio)]
        with self.assertRaisesRegex(PrepError, '^JOB_INVALID$'):
            worker.run_job(self.store, self.session, value['job_id'])
        self.assertEqual([path.read_bytes() for path in (job_path, result, audio)], original)
        value = self.queue()
        audio = worker.paths(self.root, value['job_id'])[2]
        audio.write_bytes(b'owned-prior-file')
        with self.assertRaisesRegex(PrepError, '^OUTPUT_INVALID$'):
            worker.run_job(self.store, self.session, value['job_id'])
        self.assertEqual(audio.read_bytes(), b'owned-prior-file')

    def test_failure_codes_are_allowlisted_and_no_retry_or_fallback(self):
        def fail():
            raise RuntimeError(SECRET)
        self.backend.after = fail
        self.assert_failed(self.queue(), 'INFERENCE_FAILED')
        self.assertEqual(self.backend.loads, 1)
        for error in (RuntimeError(SECRET), PrepError(SECRET), persistent.PrivateError(SECRET)):
            self.assertEqual(worker.failure_code(error), 'JOB_FAILED')
        self.assertEqual(worker.failure_code(PrepError('NO_ELIGIBLE_REFERENCE')),
                         'APPROVED_REFERENCE_REQUIRED')

    def test_bounded_protocol_uuid_only_and_controls_release_model(self):
        value = self.queue()
        source = io.BytesIO(('\n'.join(json.dumps(command) for command in (
            {'action': 'generate', 'job_id': value['job_id']},
            {'action': 'clear_cache'}, {'action': 'unload'}, {'action': 'exit'})) + '\n').encode('ascii'))
        sink = io.StringIO()
        worker.serve(self.store, self.session, source, sink)
        self.assertEqual([json.loads(line) for line in sink.getvalue().splitlines()], [
            {'kind': 'ready'}, {'kind': 'complete', 'job_id': value['job_id']},
            {'kind': 'cache_cleared'}, {'kind': 'unloaded'}])
        self.assertNotIn(SECRET, sink.getvalue())
        self.assertIsNone(self.session._backend)
        for line in (b'{"action":"generate","text":"secret"}\n',
                     b'{"action":"exit","action":"unload"}\n', b'x' * 514):
            with self.subTest(line=line), self.assertRaises(PrepError):
                worker.read_command(io.BytesIO(line))

    def test_invalid_json_and_result_injection_are_rejected(self):
        path = self.root / 'owned-json'
        for data in (b'{"x":1,"x":2}', b'{"x":NaN}', b'x' * (worker.MAX_JSON + 1)):
            path.write_bytes(data)
            with self.assertRaises(PrepError):
                worker.read_bounded(path)
        value = self.queue()
        _, result = self.run_owned(value)
        for key, injected in (('reference_id', SECRET), ('transcript', SECRET)):
            bad = dict(result, **{key: injected})
            with self.assertRaises(PrepError):
                worker.validate_result(bad, value)
        bad = deepcopy(result)
        bad['metrics']['runtime'] = SECRET
        with self.assertRaises(PrepError):
            worker.validate_result(bad, value)

    def test_startup_blocks_network_before_bank_and_lazily_creates_capacity_four(self):
        order, sink = [], io.StringIO()
        handle = Mock()
        handle.__enter__ = Mock(return_value=sink)
        handle.__exit__ = Mock(return_value=False)
        session = Mock()
        def store_factory(*args):
            self.assertEqual(order, ['network', 'offline'])
            return self.store
        with patch.dict('sys.modules', {'voiceprep.reference_bank': SimpleNamespace(ReferenceBank=Mock())}), \
                patch.object(persistent, 'block_network', side_effect=lambda: order.append('network')), \
                patch.object(worker, 'offline', side_effect=lambda: order.append('offline')), \
                patch.object(worker, 'quiet', return_value=nullcontext()), \
                patch.object(worker.os, 'dup', return_value=999), \
                patch.object(worker.os, 'fdopen', return_value=handle), \
                patch.object(worker, 'IntegrationStore', side_effect=store_factory), \
                patch.object(persistent, 'PersistentSession', return_value=session) as factory, \
                patch.object(worker.sys, 'stdout', Mock()), \
                patch.object(worker.sys, 'stdin', SimpleNamespace(buffer=io.BytesIO())):
            self.assertEqual(worker.main(['--config', 'owned.json', '--recording', RID]), 0)
        factory.assert_called_once_with(prompt_cache_capacity=4)
        session.generate.assert_not_called()
        session.close.assert_called_once_with()
        self.assertEqual(json.loads(sink.getvalue()), {'kind': 'ready'})


if __name__ == '__main__':
    unittest.main()
