"""Owned, fabricated validation records only; no synthesis or quality claims.

Every WAV is one second of zero PCM. Review/rating flags and model metrics are
manufactured test inputs, never evidence of human listening or model behavior.
"""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

# Import before patching common.PROJECT: export must retain the public template.
from . import common, pipeline as p, validation_store as validation
from .test_review import CID, RID, make_fixture, write


FLAGS = ('listened', 'transcript_verified', 'single_speaker_verified',
         'complete_sentence_verified', 'noise_acceptable', 'no_private_information')
SCORES = ('speaker_similarity', 'pronunciation', 'naturalness')


class ValidationStoreTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='voiceprep-owned-validation-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.config_path, self.workspace, self.review_path,
         self.candidate_audio, self.source) = make_fixture(self.root)
        for mocker in (patch.object(common, 'ROOT', self.root),
                       patch.object(common, 'PROJECT', self.root / 'project')):
            mocker.start()
            self.addCleanup(mocker.stop)
        # Fail closed if a future implementation attempts model preparation.
        for name in ('verify_model', 'transcribe', 'diarize'):
            mocker = patch.object(p, name, side_effect=AssertionError('NO_MODEL_CALLS_IN_TESTS'))
            mocker.start()
            self.addCleanup(mocker.stop)
        self.store = validation.ValidationStore(self.config_path, RID, synthetic=True)
        self.candidates_path = self.workspace / 'metadata' / (RID + '.candidates.private.json')

    def assert_code(self, code, operation):
        with self.assertRaises(common.PrepError) as raised:
            operation()
        self.assertEqual(str(raised.exception), code)

    def approve(self, candidate_ids=(CID,)):
        document = common.read_json(self.review_path)
        for item in document['candidates']:
            if item['candidate_id'] in candidate_ids:
                item.update(dict.fromkeys(FLAGS, True))
        write(self.review_path, document)
        for candidate_id in candidate_ids:
            p.approve(self.store.config(), RID, candidate_id)

    def add_references(self, count=4):
        entries = common.read_json(self.candidates_path)
        document = common.read_json(self.review_path)
        ids = [CID]
        for index in range(1, count):
            candidate_id = format(0x20 + index, '032x')
            audio = self.candidate_audio.with_name(candidate_id + '.wav')
            audio.write_bytes(self.candidate_audio.read_bytes())
            entry = copy.deepcopy(entries[0])
            entry.update(candidate_id=candidate_id,
                         audio=str(audio.relative_to(self.workspace)),
                         audio_sha256=common.digest(audio))
            entries.append(entry)
            item = copy.deepcopy(document['candidates'][0])
            item.update(candidate_id=candidate_id, audio_sha256=common.digest(audio))
            document['candidates'].append(item)
            ids.append(candidate_id)
        write(self.candidates_path, entries)
        write(self.review_path, document)
        self.approve(ids)
        return ids

    def revoke(self):
        document = common.read_json(self.config_path)
        document['consent']['voice_cloning_allowed'] = False
        write(self.config_path, document)

    def mock_result(self, status='completed'):
        """Manually record fake worker output; deliberately never call a worker."""
        self.approve()
        job = self.store.create_job([CID], 0)
        reference = self.store.reference(CID)
        audio_id = 'a' * 32
        audio = self.store.job_output(job['job_id']) / (audio_id + '.wav')
        with wave.open(str(audio), 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(8000)
            wav.writeframes(b'\x00\x00' * 8000)
        job.update(status=status, items=[{
            'audio_id': audio_id, 'candidate_id': CID,
            'reference_id': reference['reference_id'],
            'approval_binding': reference['approval_binding'],
            'target_slot': 0, 'wav': str(audio), 'audio_sha256': common.digest(audio),
            'metrics': {'model_load_s': 0.125, 'prompt_build_s': 0.25,
                        'cache_hit': False, 'synthesis_s': 0.5,
                        'audio_duration_s': 1.0, 'rtf': 0.5,
                        'synthesis_memory': {'peak_allocated_mib': 2,
                                             'peak_reserved_mib': 4},
                        'fixture_only': True},
            'rating': None,
        }])
        self.store.write_job(job)
        return job, audio

    def rating(self, job):
        return {'action': 'rate', 'job_id': job['job_id'],
                'audio_id': job['items'][0]['audio_id'], 'listened': True,
                'speaker_similarity': 2, 'pronunciation': 3, 'naturalness': 4,
                'notes': 'FABRICATED test rating on silence; no quality claim'}

    def assert_reference_blocked(self, code):
        for operation in (lambda: self.store.reference(CID),
                          lambda: self.store.audio(CID),
                          lambda: self.store.create_job([CID], 0)):
            self.assert_code(code, operation)

    def test_no_approval_means_empty_and_no_export(self):
        with patch.object(p, 'export') as export, patch.object(p, 'approve') as approve:
            self.assertEqual(self.store.sync_approved(), {'references': [], 'export_errors': []})
            self.assertEqual(self.store.sync_approved()['references'], [])
            export.assert_not_called()
            approve.assert_not_called()
        self.assertFalse((self.workspace / 'references').exists())
        self.assertFalse((self.store.root() / 'exports.private.json').exists())
        self.assert_code('APPROVED_REFERENCE_REQUIRED', lambda: self.store.reference(CID))

    def test_real_store_export_worker_and_audio_contract_with_fake_backend(self):
        # Exercise real export/session JSON validation and storage together.
        # Only this backend is fake: no installed model, GPU or speech claim.
        from local_tts.persistent import PersistentSession
        from local_tts.validation_worker import run_job
        from local_tts.test_validation_worker import MockBackend

        class WavBackend(MockBackend):
            def synthesize(self, prompt, text, language, seed):
                self.calls.append((text, language, seed))
                return [0] * 8000, 8000

            def save_wav(self, output, samples, rate):
                with output.open('xb') as stream, wave.open(stream, 'wb') as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(rate)
                    wav.writeframes(b'\0\0' * len(samples))

        ids = self.add_references(2)
        review = common.read_json(self.review_path)
        review['candidates'][1]['transcript'] = 'second owned fixture'
        write(self.review_path, review)
        self.approve(ids)
        backend = WavBackend()
        session = PersistentSession(lambda: backend, prompt_cache_capacity=4)
        self.addCleanup(session.close)
        for repeat in range(2):
            job = self.store.create_job(ids, 0)
            run_job(self.store, session, job['job_id'])
            completed = self.store.load_job(job['job_id'])
            self.assertEqual(completed['status'], 'completed')
            self.assertEqual(len(completed['items']), 2)
            for item in completed['items']:
                self.assertEqual(item['metrics']['cache_hit'], bool(repeat))
                self.assertIsNone(item['rating'])
                self.assertTrue(self.store.audio(item['audio_id']).startswith(b'RIFF'))
        self.assertEqual(session.loads, 1)
        self.assertEqual(session.builds, 2)
        self.assertEqual(len(self.store.list_jobs()), 2)
        payload = self.rating(completed)
        self.store.rate(payload)
        self.store.select(completed['job_id'], completed['items'][0]['audio_id'])
        self.assertIsNotNone(self.store.selected())

    def test_approved_export_is_once_and_session_matches_public_shape(self):
        self.approve()
        with patch.object(p, 'export', wraps=p.export) as export:
            first = self.store.sync_approved()
            self.assertEqual(self.store.sync_approved(), first)
            export.assert_called_once()
        self.assertEqual(first['export_errors'], [])
        self.assertEqual(len(first['references']), 1)
        reference = self.store.reference(CID)
        template = common.read_json(p.PROJECT / 'local_tts' / 'session.example.json')
        session = json.loads(reference['session_path'].read_text(encoding='utf-8'))
        self.assertEqual(set(session), set(template))
        self.assertEqual(session['reference_audio_path'], './reference.wav')
        self.assertEqual(session['reference_transcript'], 'owned fixture')
        self.assertEqual(session['output_path'], './generated')
        self.assertEqual(session['language'], 'Korean')
        for field in ('target_texts', 'seed', 'benchmark_repeats'):
            self.assertEqual(session[field], template[field])
        self.assertEqual(set(session['consent']), set(template['consent']))
        consent = common.read_json(self.config_path)['consent']
        self.assertEqual(session['consent'], {
            key: False if key == 'publication_allowed' else consent[key]
            for key in template['consent']})
        self.assertEqual(common.digest(reference['reference_audio']), common.digest(self.candidate_audio))
        self.assertEqual(len(list((self.workspace / 'references').iterdir())), 1)

    def test_normal_fixture_output_fits_windows_limit_and_preserves_metadata(self):
        # Keep the normal TemporaryDirectory prefix and fixture ancestry. The
        # production output layout, rather than a shortened fixture, must fit.
        self.approve()
        job = self.store.create_job([CID], 0)
        metadata = self.workspace / 'metadata'
        expected_root = (metadata / 'validation' / RID).resolve()
        self.assertEqual(self.store.root(), expected_root)
        job_path = expected_root / 'jobs' / (job['job_id'] + '.private.json')
        self.assertEqual(self.store._job_path(job['job_id']), job_path)
        self.assertTrue(job_path.is_file())
        # The new job JSON is intentionally writable (and Windows exclusive
        # creation uses CRLF, while the existing atomic writer uses LF).
        before = {path: common.digest(path) for path in metadata.rglob('*')
                  if path.is_file() and path.resolve() != job_path}

        output = self.store.job_output(job['job_id'])
        self.assertEqual(output, (self.workspace / 'processed' / 'validation' / job['job_id']).resolve())
        audio = output / ('a' * 32 + '.wav')
        csv_path = output / 'results.private.csv'
        for path in (audio, csv_path):
            self.assertLess(len(str(path.resolve())), 260, str(path))
        with wave.open(str(audio), 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(8000)
            wav.writeframes(b'\x00\x00' * 8000)
        self.store.write_job(job)
        self.assertTrue(csv_path.is_file())
        with wave.open(str(audio), 'rb') as wav:
            self.assertEqual(wav.getnframes(), 8000)
        self.assertEqual(self.store.job_output(job['job_id']), output)
        self.assertEqual({path: common.digest(path) for path in metadata.rglob('*')
                          if path.is_file() and path.resolve() != job_path},
                         before)
        self.assertEqual(self.store.load_job(job['job_id']), job)

    def test_export_and_comparison_preserve_original_byte_hashes(self):
        self.approve()
        originals = [self.config_path, self.source, self.candidate_audio,
                     self.review_path, self.review_path.with_name(RID + '.asr.private.json'),
                     self.candidates_path,
                     self.workspace / 'metadata' / (RID + '.private.json'),
                     self.workspace / 'processed' / 'diarization' / (RID + '.private.json')]
        before = {path: common.digest(path) for path in originals}
        # mock_result normally prepares approval; it must not rewrite the review
        # inside this read-only preservation exercise.
        with patch.object(self, 'approve'):
            job, _ = self.mock_result()
        self.store.rate(self.rating(job))
        self.store.select(job['job_id'], job['items'][0]['audio_id'])
        self.store.sync_approved()
        self.store.list_jobs()
        self.assertEqual({path: common.digest(path) for path in originals}, before)

    def test_source_change_blocks_existing_export(self):
        self.approve()
        self.store.sync_approved()
        exported = self.store.reference(CID)['reference_audio']
        before = common.digest(exported)
        self.source.write_bytes(b'changed fabricated owned source')
        self.assert_code('SOURCE_CHANGED', self.store.sync_approved)
        self.assert_reference_blocked('SOURCE_CHANGED')
        self.assertEqual(common.digest(exported), before)

    def test_transcript_edit_blocks_existing_export(self):
        self.approve()
        self.store.sync_approved()
        exported = self.store.reference(CID)['reference_audio']
        document = common.read_json(self.review_path)
        document['candidates'][0]['transcript'] = 'changed fabricated transcript'
        write(self.review_path, document)
        result = self.store.sync_approved()
        self.assertEqual(result['references'], [])
        self.assertEqual(result['export_errors'], [{'candidate_id': CID, 'code': 'APPROVAL_STALE'}])
        self.assert_reference_blocked('APPROVAL_STALE')
        self.assertTrue(exported.is_file())

    def test_revoked_consent_blocks_existing_export(self):
        self.approve()
        self.store.sync_approved()
        exported = self.store.reference(CID)['reference_audio']
        self.revoke()
        result = self.store.sync_approved()
        self.assertEqual(result['references'], [])
        self.assertEqual(result['export_errors'], [
            {'candidate_id': CID, 'code': 'CLONING_CONSENT_REQUIRED'}])
        self.assert_reference_blocked('CLONING_CONSENT_REQUIRED')
        self.assertTrue(exported.is_file())

    def test_export_files_and_registry_hash_mutations_are_blocked(self):
        self.approve()
        self.store.sync_approved()
        reference = self.store.reference(CID)
        folder = reference['session_path'].parent
        registry_path = self.store.root() / 'exports.private.json'
        for path in (folder / 'reference.wav', folder / 'session.private.json',
                     folder / 'provenance.private.json', registry_path):
            with self.subTest(file=path.name):
                original = path.read_bytes()
                try:
                    if path == registry_path:
                        registry = common.read_json(path)
                        registry['exports'][CID]['audio_sha256'] = '0' * 64
                        write(path, registry)
                    else:
                        path.write_bytes(original + b' ')
                    self.assert_reference_blocked('EXPORTED_REFERENCE_CHANGED')
                    result = self.store.sync_approved()
                    self.assertEqual(result['references'], [])
                    self.assertEqual(result['export_errors'][0]['code'], 'EXPORTED_REFERENCE_CHANGED')
                finally:
                    path.write_bytes(original)

    def test_one_to_four_references_share_controlled_conditions(self):
        ids = self.add_references()
        settings = validation.controlled_settings()
        template = common.read_json(p.PROJECT / 'local_tts' / 'session.example.json')
        self.assertEqual(settings['targets'], template['target_texts'])
        self.assertEqual(settings['seed'], template['seed'])
        self.assertTrue(settings['generation_parameters'])
        jobs = [self.store.create_job(ids[:count], 0) for count in range(1, 5)]
        self.assertEqual(len({job['job_id'] for job in jobs}), 4)
        self.assertEqual(len({job['conditions_hash'] for job in jobs}), 1)
        for count, job in enumerate(jobs, 1):
            self.assertEqual(job['settings'], settings)
            self.assertEqual(job['target_slot'], 0)
            self.assertEqual(job['status'], 'queued')
            self.assertEqual(job['items'], [])
            self.assertIsNone(job['error'])
            self.assertEqual([ref['candidate_id'] for ref in job['reference_bindings']], ids[:count])
            self.assertEqual(self.store.load_job(job['job_id']), job)

    def test_invalid_reference_and_target_selections_rejected(self):
        for ids in ([], [CID, CID], [format(n, '032x') for n in range(5)],
                    CID, [None], [1]):
            with self.subTest(ids=ids):
                self.assert_code('REFERENCE_SELECTION_INVALID', lambda: self.store.create_job(ids, 0))
        for slot in (-1, len(validation.controlled_settings()['targets']), True, 0.0, '0', None):
            with self.subTest(slot=slot):
                self.assert_code('TARGET_SLOT_INVALID', lambda: self.store.create_job([CID], slot))
        self.assert_code('APPROVED_REFERENCE_REQUIRED', lambda: self.store.create_job([CID], 0))
        self.assertFalse((self.store.root() / 'jobs').exists())

    def test_mock_result_starts_with_null_scores_and_csv_blanks(self):
        job, _ = self.mock_result()
        stored = self.store.load_job(job['job_id'])['items'][0]
        self.assertIsNone(stored['rating'])
        self.assertTrue(stored['metrics']['fixture_only'])
        for field in SCORES:
            self.assertIsNone(stored.get(field))
            self.assertIsNone(stored['metrics'].get(field))
        view = self.store.list_jobs()[0]['items'][0]
        self.assertIsNone(view['rating'])
        self.assertNotIn('wav', view)
        self.assertNotIn('audio_sha256', view)
        with (self.store.job_output(job['job_id']) / 'results.private.csv').open(
                encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 1)
        self.assertEqual({field: rows[0][field] for field in SCORES}, dict.fromkeys(SCORES, ''))
        self.assertIsNone(self.store.selected())

    def test_rating_and_selection_require_completed_result(self):
        job, _ = self.mock_result(status='queued')
        audio_id = job['items'][0]['audio_id']
        for status in ('queued', 'running', 'failed'):
            with self.subTest(status=status):
                job['status'] = status
                self.store.write_job(job)
                for operation in (lambda: self.store.rate(self.rating(job)),
                                  lambda: self.store.select(job['job_id'], audio_id),
                                  lambda: self.store.audio(audio_id)):
                    self.assert_code('VALIDATION_RESULT_UNAVAILABLE', operation)
        self.assertIsNone(self.store.selected())

    def test_selection_requires_explicit_valid_human_rating(self):
        job, _ = self.mock_result()
        audio_id = job['items'][0]['audio_id']
        self.assert_code('LISTENING_RATING_REQUIRED', lambda: self.store.select(job['job_id'], audio_id))
        invalid = [{'listened': False}, {'listened': 1}, {'notes': 'x' * 1001}]
        invalid += [{field: value} for field in SCORES for value in (None, True, 0, 6, 2.5)]
        for change in invalid:
            with self.subTest(change=change):
                self.assert_code('LISTENING_RATING_REQUIRED',
                                 lambda: self.store.rate({**self.rating(job), **change}))
        self.assert_code('VALIDATION_PAYLOAD_INVALID',
                         lambda: self.store.rate({**self.rating(job), 'extra': True}))
        self.assertIsNone(self.store.load_job(job['job_id'])['items'][0]['rating'])
        self.assertEqual(self.store.rate(self.rating(job)), {'rated': True})
        rating = self.store.load_job(job['job_id'])['items'][0]['rating']
        self.assertEqual({field: rating[field] for field in SCORES},
                         {field: self.rating(job)[field] for field in SCORES})
        self.assertTrue(rating['listened'])
        self.assertEqual(self.store.select(job['job_id'], audio_id), {'selected': True})
        self.assertEqual(self.store.selected(), {
            'job_id': job['job_id'], 'audio_id': audio_id, 'candidate_id': CID,
            'reference_id': job['items'][0]['reference_id']})

    def test_audio_only_serves_allowlisted_current_references_and_results(self):
        self.assert_code('VALIDATION_RESULT_UNAVAILABLE', lambda: self.store.audio(CID))
        job, generated = self.mock_result()
        self.assertEqual(self.store.audio(CID), self.candidate_audio.read_bytes())
        self.assertEqual(self.store.audio(job['items'][0]['audio_id']), generated.read_bytes())
        arbitrary = self.store.job_output(job['job_id']) / ('b' * 32 + '.wav')
        arbitrary.write_bytes(generated.read_bytes())
        self.assert_code('VALIDATION_RESULT_UNAVAILABLE', lambda: self.store.audio('b' * 32))
        for value in ('../reference.wav', '../../config.json', str(self.source),
                      str(generated), 'file:///owned.wav', 'reference.wav'):
            with self.subTest(value=value):
                self.assert_code('ID_INVALID', lambda: self.store.audio(value))

    def test_revocation_invalidates_selection_rating_and_generated_audio(self):
        job, generated = self.mock_result()
        audio_id = job['items'][0]['audio_id']
        self.store.rate(self.rating(job))
        self.store.select(job['job_id'], audio_id)
        self.assertIsNotNone(self.store.selected())
        before = common.digest(generated)
        self.revoke()
        self.assertIsNone(self.store.selected())
        for operation in (lambda: self.store.rate(self.rating(job)),
                          lambda: self.store.select(job['job_id'], audio_id),
                          lambda: self.store.audio(audio_id)):
            self.assert_code('CLONING_CONSENT_REQUIRED', operation)
        view = self.store.list_jobs()[0]
        self.assertEqual(view['status'], 'unavailable')
        self.assertEqual(view['items'], [])
        self.assertEqual(common.digest(generated), before)

    def test_generated_audio_hash_change_blocks_rating_selection_and_playback(self):
        job, generated = self.mock_result()
        audio_id = job['items'][0]['audio_id']
        self.store.rate(self.rating(job))
        self.store.select(job['job_id'], audio_id)
        generated.write_bytes(generated.read_bytes() + b'changed owned fixture')
        for operation in (lambda: self.store.rate(self.rating(job)),
                          lambda: self.store.select(job['job_id'], audio_id),
                          lambda: self.store.audio(audio_id)):
            self.assert_code('GENERATED_AUDIO_CHANGED', operation)
        self.assertIsNone(self.store.selected())

    def test_revocation_during_export_never_registers_copied_reference(self):
        self.approve()
        export = p.export

        def copy_then_revoke(*args):
            result = export(*args)
            self.revoke()
            return result

        with patch.object(p, 'export', side_effect=copy_then_revoke):
            result = self.store.sync_approved()
        self.assertEqual(result['references'], [])
        self.assertEqual(result['export_errors'][0]['code'], 'CLONING_CONSENT_REQUIRED')
        self.assertFalse((self.store.root() / 'exports.private.json').exists())
        copies = list((self.workspace / 'references').glob('*/reference.wav'))
        self.assertEqual(len(copies), 1)
        self.assert_reference_blocked('CLONING_CONSENT_REQUIRED')


if __name__ == '__main__':
    unittest.main()
