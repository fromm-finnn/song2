"""Offline privacy/lifecycle regression tests. All voices are fabricated bytes."""
from contextlib import nullcontext
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch
import weakref

from local_tts.persistent import (GENERATION_OPTIONS, PersistentSession, PrivateError, Reference, TorchBackend,
                                  load_config, local_path)
from local_tts.launch_session import filter_event

SECRET = 'PRIVATE-SENTINEL-PATH-TRANSCRIPT'
MEM = {'allocated_mib': 10.0, 'reserved_mib': 12.0,
       'peak_allocated_mib': 15.0, 'peak_reserved_mib': 16.0}


class FakePrompt:
    """Weak-referenceable stand-in for private prompt tensors."""


class FakeBackend:
    def __init__(self):
        self.model = None
        self.calls = []
        self.runtime = {'model': 'fake-offline-unit-test'}

    def load(self):
        self.model = object()
        self.calls.append('load')

    def timed(self, action):
        return action(), {'seconds': 0.1, 'initial': MEM.copy(), 'after': MEM.copy()}

    def prompt(self, data, transcript):
        self.calls.append('prompt')
        return FakePrompt()

    def synthesize(self, prompt, text, language, seed):
        self.calls.append(('generate', language, seed))
        return [0.1] * 100, 100

    def save_wav(self, output, samples, sr):
        output.write_bytes(b'offline-test-not-real-audio')

    def collect(self):
        pass

    def steady_memory(self):
        return MEM.copy()

    def close(self):
        self.model = None


class PersistentTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.audio = self.root / 'fabricated.wav'
        self.audio.write_bytes(b'fake-audio-content')
        consent = dict.fromkeys(('speaker_permission', 'rights_holder_permission', 'voice_cloning_allowed',
                                 'local_processing_allowed', 'reviewed_by_user'), True)
        consent.update(scope='local_research', evidence_note=SECRET)
        self.reference = Reference(self.audio, SECRET, consent)
        self.backend = FakeBackend()
        self.session = PersistentSession(lambda: self.backend)

    def tearDown(self):
        self.session.close()
        self.directory.cleanup()

    def generate(self, reference=None, index=0):
        return self.session.generate(reference or self.reference, 'test target', 'Korean', self.root / f'{index}.wav')

    def test_model_and_prompt_loaded_once(self):
        first, warm = self.generate(), self.generate(index=1)
        self.assertFalse(first['cache_hit'])
        self.assertTrue(warm['cache_hit'])
        self.assertEqual((self.session.loads, self.session.builds), (1, 1))
        self.assertEqual(warm['model_load_s'], 0)
        self.assertEqual(warm['prompt_build_s'], 0)
        self.assertNotIn(SECRET, json.dumps([first, warm]))
        self.assertNotIn(str(self.audio), json.dumps(first))

    def test_capacity_four_reuses_a_b_a_and_rechecks_reference(self):
        self.session = PersistentSession(lambda: self.backend, prompt_cache_capacity=4)
        first = self.generate()
        original_prompt, original_key = self.session._prompt, self.session._key
        second = self.generate(replace(self.reference, transcript='fabricated B'), 1)
        with patch.object(Reference, 'validate', autospec=True,
                          side_effect=Reference.validate) as validate, \
             patch.object(Path, 'open', autospec=True, side_effect=Path.open) as audio_open:
            third = self.generate(index=2)
        self.assertGreaterEqual(validate.call_count, 1)
        self.assertEqual(sum(call.args == (self.audio, 'rb')
                             for call in audio_open.call_args_list), 2)
        self.assertEqual([r['cache_hit'] for r in (first, second, third)], [False, False, True])
        self.assertEqual((self.session.loads, self.session.builds), (1, 2))
        self.assertIs(self.session._prompt, original_prompt)
        self.assertEqual(self.session._key, original_key)
        self.assertEqual((third['prompt_cache_size'], third['prompt_cache_capacity'],
                          third['prompt_cache_evictions']), (2, 4, 0))
        serialized = json.dumps(third)
        self.assertNotIn(original_key.hex(), serialized)
        self.assertNotIn(SECRET, serialized)
        self.assertNotIn(str(self.audio), serialized)

    def test_default_capacity_one_evicts_a_b_a(self):
        first = self.generate()
        old_prompt = weakref.ref(self.session._prompt)
        second = self.generate(replace(self.reference, transcript='fabricated B'), 1)
        self.assertIsNone(old_prompt())
        third = self.generate(index=2)
        self.assertEqual([r['cache_hit'] for r in (first, second, third)], [False] * 3)
        self.assertEqual((self.session.loads, self.session.builds), (1, 3))
        self.assertEqual([r['prompt_cache_evictions'] for r in (first, second, third)], [0, 1, 2])
        self.assertEqual((third['prompt_cache_size'], third['prompt_cache_capacity']), (1, 1))

    def test_eviction_uses_least_recently_used_and_releases_prompt(self):
        self.session = PersistentSession(lambda: self.backend, prompt_cache_capacity=2)
        other = replace(self.reference, transcript='fabricated B')
        self.generate()
        self.generate(other, 1)
        old_prompt = weakref.ref(self.session._prompt)
        self.generate(index=2)  # A becomes most recently used; B must be evicted.
        result = self.generate(replace(self.reference, transcript='fabricated C'), 3)
        self.assertIsNone(old_prompt())
        self.assertEqual((result['prompt_cache_size'], result['prompt_cache_evictions']), (2, 1))
        self.assertTrue(self.generate(index=4)['cache_hit'])
        self.assertFalse(self.generate(other, 5)['cache_hit'])
        self.assertEqual((self.session.loads, self.session.builds), (1, 4))

    def test_capacity_four_is_bounded(self):
        self.session = PersistentSession(lambda: self.backend, prompt_cache_capacity=4)
        for index in range(5):
            result = self.generate(replace(self.reference, transcript=f'fabricated {index}'), index)
            self.assertEqual(result['prompt_cache_size'], min(index + 1, 4))
        self.assertEqual(result['prompt_cache_evictions'], 1)
        self.assertEqual((self.session.loads, self.session.builds), (1, 5))

    def test_capacity_validation_is_safe_strict_and_lazy(self):
        for capacity in (0, -1, 5, True, False, 1.0, '4', None, SECRET, [], {}):
            with self.subTest(capacity=capacity):
                with self.assertRaisesRegex(PrivateError, '^PROMPT_CACHE_CAPACITY_INVALID$'):
                    PersistentSession(lambda: self.fail('backend must not initialize'), capacity)
        for capacity in range(1, 5):
            session = PersistentSession(lambda: self.fail('backend must not initialize'), capacity)
            self.assertIsNone(session.close())

    def test_all_prompts_released_on_clear_close_revocation_and_failure(self):
        for action in ('clear', 'close', 'revoked', 'failure', 'collect_failure'):
            with self.subTest(action=action):
                self.backend = FakeBackend()
                self.session = PersistentSession(lambda: self.backend, prompt_cache_capacity=4)
                prompts = []
                for index in range(4):
                    self.generate(replace(self.reference, transcript=f'fabricated {index}'), index)
                    prompts.append(weakref.ref(self.session._prompt))
                if action == 'clear':
                    self.session.clear_prompt()
                elif action == 'close':
                    self.session.close()
                    self.assertIsNone(self.backend.model)
                else:
                    if action in ('failure', 'collect_failure'):
                        def fail(*args):
                            raise RuntimeError(SECRET)
                        self.backend.synthesize = fail
                        if action == 'collect_failure':
                            self.backend.collect = fail
                        reference, code = self.reference, 'INFERENCE_FAILED'
                    else:
                        reference = replace(self.reference, audio=self.root / 'missing.wav',
                            consent={**self.reference.consent, 'speaker_permission': False})
                        code = 'CONSENT_REQUIRED'
                    with self.assertRaisesRegex(PrivateError, f'^{code}$'):
                        self.generate(reference, 4)
                self.assertIsNone(self.session._prompt)
                self.assertIsNone(self.session._key)
                self.assertTrue(all(prompt() is None for prompt in prompts))
                self.assertEqual(len(self.session._prompts), 0)
                if action in ('clear', 'revoked'):
                    result = self.generate(index=5)
                    self.assertFalse(result['cache_hit'])
                    self.assertEqual((self.session.loads, self.session.builds), (1, 5))
                self.session.close()

    def test_generation_options_record_existing_effective_defaults(self):
        self.assertEqual(GENERATION_OPTIONS, {
            'max_new_tokens': 512, 'do_sample': True, 'top_k': 50, 'top_p': 1.0,
            'temperature': 0.9, 'repetition_penalty': 1.05, 'subtalker_dosample': True,
            'subtalker_top_k': 50, 'subtalker_top_p': 1.0, 'subtalker_temperature': 0.9,
            'non_streaming_mode': False})
        result = self.generate()
        self.assertEqual(result['generation_options'], GENERATION_OPTIONS)
        result['generation_options']['max_new_tokens'] = 1
        self.assertEqual(GENERATION_OPTIONS['max_new_tokens'], 512)

    def test_preload_is_explicit_no_synthesis_save_or_rng_and_generate_reuses_prompt(self):
        self.assertEqual(self.backend.calls, [])
        with patch.object(self.backend, 'synthesize', wraps=self.backend.synthesize) as synthesize, \
                patch.object(self.backend, 'save_wav', wraps=self.backend.save_wav) as save:
            first = self.session.preload(self.reference)
            prompt = self.session._prompt
            warm = self.session.preload(self.reference)
            synthesize.assert_not_called()
            save.assert_not_called()
            self.assertEqual(list(self.root.iterdir()), [self.audio])
            self.assertEqual((first['request_index'], warm['request_index']), (0, 0))
            self.assertEqual((first['preload_count'], warm['preload_count']), (1, 2))
            self.assertFalse(first['cache_hit'])
            self.assertTrue(warm['cache_hit'])
            for key in ('synthesis_s', 'wav_save_s', 'audio_duration_s', 'frames', 'sample_rate', 'rtf'):
                self.assertEqual(first[key], 0)
            generated = self.generate()
        self.assertIs(self.session._prompt, prompt)
        self.assertTrue(generated['cache_hit'])
        self.assertEqual((generated['request_index'], generated['preload_count']), (1, 2))
        self.assertEqual((self.session.loads, self.session.builds), (1, 1))
        self.assertEqual(warm['backend_initialization_s'], 0)
        self.assertNotIn(SECRET, json.dumps([first, warm, generated]))

    def test_preload_calls_official_prompt_api_with_reference_text_and_audio(self):
        backend = TorchBackend.__new__(TorchBackend)
        audio = MagicMock(channels=1, samplerate=8000)
        audio.__len__.return_value = 8000
        samples = [0.1] * 8000
        audio.read.return_value = samples
        backend.sf = SimpleNamespace(SoundFile=Mock(return_value=nullcontext(audio)))
        backend.np = SimpleNamespace(isfinite=lambda _: SimpleNamespace(all=lambda: True),
            abs=lambda value: value, max=lambda _: 0.1)
        backend.torch = SimpleNamespace(inference_mode=nullcontext, manual_seed=Mock(),
            cuda=SimpleNamespace(manual_seed_all=Mock()))
        backend.model = SimpleNamespace(create_voice_clone_prompt=Mock(return_value=FakePrompt()),
            generate_voice_clone=Mock())
        backend.runtime = {}
        backend.load = Mock()
        backend.timed = lambda action: (action(), {'seconds': 0.1, 'after': MEM.copy()})
        backend.steady_memory = lambda: MEM.copy()
        backend.collect = Mock()
        backend.close = Mock()
        self.session = PersistentSession(lambda: backend)
        self.session.preload(self.reference)
        backend.model.create_voice_clone_prompt.assert_called_once_with(
            ref_audio=(samples, 8000), ref_text=SECRET, x_vector_only_mode=False)
        backend.model.generate_voice_clone.assert_not_called()
        backend.torch.manual_seed.assert_not_called()
        backend.torch.cuda.manual_seed_all.assert_not_called()

    def test_preload_revalidates_revocation_and_byte_mutation_even_on_cache_hits(self):
        self.session.preload(self.reference)
        self.audio.write_bytes(b'changed-owned-reference')
        self.assertFalse(self.session.preload(self.reference)['cache_hit'])
        revoked = replace(self.reference, audio=self.root / 'missing.wav',
            consent=dict(self.reference.consent, voice_cloning_allowed=False))
        with patch.object(Path, 'open', autospec=True, side_effect=Path.open) as opened:
            with self.assertRaisesRegex(PrivateError, '^CONSENT_REQUIRED$'):
                self.session.preload(revoked)
        opened.assert_not_called()
        self.assertEqual(len(self.session._prompts), 0)
        self.assertEqual(self.session.preloads, 2)

    def test_preload_detects_reference_mutation_during_prompt_and_clears_all_entries(self):
        self.session = PersistentSession(lambda: self.backend, prompt_cache_capacity=4)
        self.session.preload(self.reference)
        original = self.backend.prompt
        def mutate(*args):
            self.audio.write_bytes(b'changed-during-preload')
            return original(*args)
        self.backend.prompt = mutate
        with self.assertRaisesRegex(PrivateError, '^REFERENCE_CHANGED$'):
            self.session.preload(replace(self.reference, transcript='owned alternate'))
        self.assertEqual(len(self.session._prompts), 0)
        self.assertEqual(self.session.preloads, 1)
        self.assertEqual(self.session.requests, 0)
        self.assertFalse(any(isinstance(call, tuple) for call in self.backend.calls))

    def test_preload_model_and_prompt_failures_are_sanitized_without_retry(self):
        for stage in ('load', 'prompt'):
            with self.subTest(stage=stage):
                backend = FakeBackend()
                failure = Mock(side_effect=RuntimeError(SECRET))
                setattr(backend, stage, failure)
                self.session = PersistentSession(lambda: backend)
                with self.assertRaisesRegex(PrivateError, '^INFERENCE_FAILED$'):
                    self.session.preload(self.reference)
                failure.assert_called_once()
                self.assertIsNone(self.session._backend)
                self.assertEqual(len(self.session._prompts), 0)
                self.assertEqual(self.session.preloads, 0)

    def test_gc_and_empty_cache_only_at_eviction_and_explicit_lifecycle(self):
        backend = TorchBackend.__new__(TorchBackend)
        backend.torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=Mock(), empty_cache=Mock()))
        backend.model = object()
        with patch('local_tts.persistent.gc.collect') as collect, \
                patch('local_tts.persistent.memory', return_value=MEM):
            self.assertEqual(backend.steady_memory(), MEM)
            collect.assert_not_called()
            backend.torch.cuda.empty_cache.assert_not_called()
            backend.close()
            collect.assert_called_once_with()
            backend.torch.cuda.empty_cache.assert_called_once_with()
        self.assertIsNone(backend.model)
        self.backend.collect = Mock()
        self.session.preload(self.reference)
        self.generate()
        self.backend.collect.assert_not_called()
        old_prompt = weakref.ref(self.session._prompt)
        def collected_after_release():
            self.assertIsNone(old_prompt())
        self.backend.collect.side_effect = collected_after_release
        self.session.preload(replace(self.reference, transcript='owned alternate'))
        self.backend.collect.assert_called_once_with()
        self.backend.collect.side_effect = None
        self.session.clear_prompt()
        self.assertEqual(self.backend.collect.call_count, 2)

    def test_stage_timing_metrics_are_numeric_and_existing_rtf_excludes_preparation(self):
        tick = iter(range(1000))
        with patch('local_tts.persistent.time.perf_counter', side_effect=lambda: next(tick)):
            first = self.session.preload(self.reference)
            warm = self.generate()
        for metrics in (first, warm):
            for key in ('backend_initialization_s', 'reference_validation_s', 'reference_recheck_s',
                        'prompt_cache_lookup_s', 'cache_cleanup_s', 'memory_snapshot_s', 'request_total_s'):
                self.assertIn(type(metrics[key]), (int, float))
                self.assertTrue(math.isfinite(metrics[key]))
                self.assertGreaterEqual(metrics[key], 0)
            self.assertGreater(metrics['reference_recheck_s'], 0)
            self.assertGreater(metrics['reference_validation_s'], 0)
            self.assertGreater(metrics['memory_snapshot_s'], 0)
        self.assertGreater(first['backend_initialization_s'], 0)
        self.assertEqual(warm['backend_initialization_s'], 0)
        self.assertEqual(warm['synthesis_s'], 0.1)
        self.assertEqual(warm['rtf'], 0.1)
        self.assertEqual(warm['model_load_s'], 0)
        self.assertEqual(warm['prompt_build_s'], 0)

    def test_unload_collects_once_after_prompt_and_model_owners_are_dropped(self):
        self.session.preload(self.reference)
        old_prompt = weakref.ref(self.session._prompt)
        def collect():
            self.assertIsNone(old_prompt())
            self.assertIsNone(self.backend.model)
        self.backend.collect = Mock(side_effect=collect)
        def close():
            self.backend.model = None
            self.backend.collect()
        self.backend.close = close
        self.session.close()
        self.backend.collect.assert_called_once_with()
        self.assertIsNone(self.session._backend)
        self.session.close()
        self.backend.collect.assert_called_once_with()

    def test_torch_backend_forwards_canonical_options_without_loading_torch(self):
        backend = TorchBackend.__new__(TorchBackend)
        backend.torch = SimpleNamespace(manual_seed=Mock(),
            cuda=SimpleNamespace(manual_seed_all=Mock()), inference_mode=nullcontext)
        samples = SimpleNamespace(ndim=1, size=1)
        backend.np = SimpleNamespace(asarray=lambda value: samples,
            isfinite=lambda value: SimpleNamespace(all=lambda: True),
            abs=lambda value: value, max=lambda value: 0.1)
        backend.model = SimpleNamespace(generate_voice_clone=Mock(return_value=([samples], 24000)))
        prompt = FakePrompt()
        self.assertEqual(backend.synthesize(prompt, 'fabricated target', 'Korean', 42),
                         (samples, 24000))
        backend.model.generate_voice_clone.assert_called_once_with(
            text='fabricated target', language='Korean', voice_clone_prompt=prompt,
            **GENERATION_OPTIONS)
        backend.torch.manual_seed.assert_called_once_with(42)
        backend.torch.cuda.manual_seed_all.assert_called_once_with(42)

    def test_transcript_change_refreshes_prompt_only(self):
        self.generate()
        result = self.generate(replace(self.reference, transcript='changed'), 1)
        self.assertFalse(result['cache_hit'])
        self.assertEqual((self.session.loads, self.session.builds), (1, 2))

    def test_changed_audio_bytes_even_same_size_refreshes_prompt(self):
        self.generate()
        data = self.audio.read_bytes()
        self.audio.write_bytes(b'X' + data[1:])
        result = self.generate(index=1)
        self.assertFalse(result['cache_hit'])
        self.assertEqual((self.session.loads, self.session.builds), (1, 2))

    def test_revoked_permission_clears_prompt_before_read(self):
        self.generate()
        revoked = replace(self.reference, audio=self.root / 'missing.wav',
                          consent={**self.reference.consent, 'speaker_permission': False})
        with self.assertRaisesRegex(PrivateError, '^CONSENT_REQUIRED$'):
            self.generate(revoked, 1)
        self.assertIsNone(self.session._prompt)
        self.assertEqual(self.backend.calls.count('load'), 1)
        self.assertEqual(self.backend.calls.count('prompt'), 1)

    def test_clear_prompt_does_not_reload_model(self):
        self.generate()
        self.session.clear_prompt()
        self.generate(index=1)
        self.assertEqual((self.session.loads, self.session.builds), (1, 2))

    def test_unload_releases_model_and_later_explicit_request_reloads(self):
        self.generate()
        self.session.close()
        self.assertIsNone(self.backend.model)
        self.assertIsNone(self.session._prompt)
        self.generate(index=1)
        self.assertEqual((self.session.loads, self.session.builds), (2, 2))

    def test_original_file_preserved(self):
        before = self.audio.read_bytes()
        self.generate()
        self.assertEqual(before, self.audio.read_bytes())

    def test_exception_and_native_diagnostics_cannot_escape(self):
        def fail(*args):
            print(SECRET)
            print(SECRET, file=sys.stderr)
            os.write(1, SECRET.encode())
            os.write(2, SECRET.encode())
            raise RuntimeError(SECRET)
        self.backend.synthesize = fail
        with self.assertRaises(PrivateError) as result:
            self.generate()
        self.assertEqual(str(result.exception), 'INFERENCE_FAILED')
        self.assertIsNone(self.session._prompt)
        self.assertIsNone(self.backend.model)

    def test_config_requires_consent_and_outside_project(self):
        config = self.root / 'session.private.json'
        raw = {'reference_audio_path': self.audio.name, 'reference_transcript': SECRET,
               'consent': self.reference.consent, 'target_texts': ['test'], 'output_path': './out'}
        config.write_text(json.dumps(raw), encoding='utf-8')
        parsed = load_config(config)
        self.assertEqual(parsed.reference.audio, self.audio.resolve())
        self.assertNotIn(SECRET, repr(parsed))
        raw['consent']['voice_cloning_allowed'] = False
        config.write_text(json.dumps(raw), encoding='utf-8')
        with self.assertRaisesRegex(PrivateError, '^CONSENT_REQUIRED$'):
            load_config(config)

    def test_missing_bad_config_does_not_echo_path(self):
        with self.assertRaises(PrivateError) as result:
            load_config(self.root / SECRET)
        self.assertEqual(str(result.exception), 'CONFIG_INVALID')

    def test_missing_audio_does_not_echo_path(self):
        reference = replace(self.reference, audio=self.root / SECRET)
        with self.assertRaises(PrivateError) as result:
            self.session.reference_stamp(reference)
        self.assertEqual(str(result.exception), 'REFERENCE_READ_FAILED')

    def test_reference_paths_cannot_be_urls_or_unc(self):
        for path in ('https://example.invalid/private.wav', '//server/share/file.wav', '\\\\server\\share\\file.wav'):
            with self.assertRaises(PrivateError):
                local_path(path, self.root)

    def test_console_event_allowlist_discards_private_strings(self):
        self.assertEqual(filter_event({'kind': 'error', 'code': SECRET, 'path': SECRET}),
                         {'kind': 'error', 'code': 'WORKER_FAILED'})
        safe = filter_event({'kind': 'wav_saved', 'rtf': 2.0, 'path': SECRET, 'text': SECRET,
                             'cache_hit': True, 'synthesis_s': SECRET})
        self.assertNotIn(SECRET, json.dumps(safe))
        self.assertEqual(safe['rtf'], 2.0)
        self.assertIsNone(filter_event({'debug': SECRET}))

    def test_repeated_measurements_use_same_seed_and_language(self):
        for index in range(3):
            self.generate(index=index)
        generations = [entry for entry in self.backend.calls if isinstance(entry, tuple)]
        self.assertEqual(generations, [('generate', 'Korean', 20261205)] * 3)

    def test_network_guard_blocks_in_subprocess(self):
        code = ('from local_tts.persistent import block_network,PrivateError; import socket; '
                'block_network(); socket.create_connection(("127.0.0.1",9))')
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('NETWORK_DISABLED', result.stderr)

    def test_interactive_launch_menu_clear_and_exit_never_reads_audio(self):
        config = self.root / (SECRET + '.private.json')
        config.write_text(json.dumps({'reference_audio_path': 'not-opened.wav',
            'reference_transcript': SECRET, 'consent': self.reference.consent,
            'target_texts': [SECRET], 'output_path': './out'}), encoding='utf-8')
        result = subprocess.run([sys.executable, '-m', 'local_tts.launch_session',
            '--config', str(config)], input='4\n5\n0\n', capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0)
        self.assertNotIn(SECRET, result.stdout + result.stderr)
        self.assertIn('prompt_cleared', result.stdout)
        self.assertIn('model_unloaded', result.stdout)

    def test_cli_errors_never_echo_private_argument(self):
        result = subprocess.run([sys.executable, '-m', 'local_tts.launch_session',
            '--synthetic', '--unknown', SECRET], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertNotIn(SECRET, result.stdout + result.stderr)
        self.assertIn('ARGUMENT_INVALID', result.stdout)

    def test_private_failure_console_redaction_in_subprocess(self):
        result = subprocess.run([sys.executable, '-m', 'unittest',
            'local_tts.test_persistent.PersistentTests.test_exception_and_native_diagnostics_cannot_escape'],
            capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0)
        self.assertNotIn(SECRET, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
