"""Owned test tones and fabricated reviews/ratings only; never real private data.

No synthesis, ASR, diarization, models or network. Synthetic approvals and human
labels below are test inputs, not claims of listening, identity or emotion accuracy.
"""
from array import array
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from . import common, pipeline as p, reference_bank as bank
from .test_review import CID, RID, make_fixture, write


def tone(path, amplitude=0.15, frequency=220, seconds=4):
    samples = array('h', (int(32767 * amplitude * math.sin(2 * math.pi * frequency * n / 8000))
                          for n in range(int(8000 * seconds))))
    import sys
    if sys.byteorder != 'little':
        samples.byteswap()
    with wave.open(str(path), 'wb') as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(samples.tobytes())


class ReferenceBankTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='voiceprep-owned-bank-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.config_path, self.workspace, self.review_path,
         self.audio, self.source) = make_fixture(self.root)
        for mocker in (patch.object(common, 'ROOT', self.root),
                       patch.object(common, 'PROJECT', self.root / 'project')):
            mocker.start()
            self.addCleanup(mocker.stop)
        for name in ('verify_model', 'transcribe', 'diarize'):
            mocker = patch.object(p, name, side_effect=AssertionError('NO_MODEL_CALLS'))
            mocker.start()
            self.addCleanup(mocker.stop)
        self.bank = bank.ReferenceBank(self.config_path, RID, synthetic=True)
        self.candidates_path = self.workspace / 'metadata' / (RID + '.candidates.private.json')
        self.record_path = self.workspace / 'metadata' / (RID + '.private.json')
        self.diarization_path = self.workspace / 'processed' / 'diarization' / (RID + '.private.json')
        tone(self.audio)
        self.source.write_bytes(self.audio.read_bytes())
        diarization = {'record_id': RID, 'turns': [{'start': 0, 'end': 4, 'speaker': 'SPEAKER_01'}]}
        write(self.diarization_path, diarization)
        record = common.read_json(self.record_path)
        record.update(source_sha256=common.digest(self.source), diarization_sha256=common.binding(diarization))
        record['speaker_selection'].update(speaker='SPEAKER_01', diarization_sha256=common.binding(diarization))
        write(self.record_path, record)
        entries = common.read_json(self.candidates_path)
        entries[0].update(audio_sha256=common.digest(self.audio), start=0, end=4,
                          source_sha256=common.digest(self.source))
        # The bank must measure actual samples instead of trusting these stale proxies.
        entries[0]['quality']['duration_s'] = 999
        write(self.candidates_path, entries)
        for path in (self.review_path, self.review_path.with_name(RID + '.asr.private.json')):
            document = common.read_json(path)
            document['candidates'][0].update(audio_sha256=common.digest(self.audio),
                asr_segments=[{'start': 0, 'end': 2, 'avg_logprob': -0.2, 'no_speech_prob': 0.1},
                              {'start': 2, 'end': 4, 'avg_logprob': -0.4, 'no_speech_prob': 0.3}])
            write(path, document)

    def assert_code(self, code, operation):
        with self.assertRaises(common.PrepError) as raised:
            operation()
        self.assertEqual(str(raised.exception), code)

    def snapshot(self):
        return common.read_json(self.bank.store.root() / 'reference_bank.private.json')

    def approve(self, ids=(CID,)):
        document = common.read_json(self.review_path)
        for item in document['candidates']:
            if item['candidate_id'] in ids:
                item.update(dict.fromkeys(bank.HUMAN_FLAGS, True))
        write(self.review_path, document)
        for cid in ids:
            p.approve(self.bank.store.config(), RID, cid)

    def add(self, count):
        candidates = common.read_json(self.candidates_path)
        review = common.read_json(self.review_path)
        original_path = self.review_path.with_name(RID + '.asr.private.json')
        original = common.read_json(original_path)
        ids = [CID]
        for index in range(1, count):
            cid = format(0x40 + index, '032x')
            audio = self.audio.with_name(cid + '.wav')
            audio.write_bytes(self.audio.read_bytes())
            candidate = copy.deepcopy(candidates[0])
            candidate.update(candidate_id=cid, audio=str(audio.relative_to(self.workspace)))
            candidates.append(candidate)
            for document in (review, original):
                item = copy.deepcopy(document['candidates'][0])
                item['candidate_id'] = cid
                document['candidates'].append(item)
            ids.append(cid)
        write(self.candidates_path, candidates)
        write(self.review_path, review)
        write(original_path, original)
        return ids

    def human_labels(self, labels):
        write(self.bank.store.root() / 'reference_emotions.private.json', {
            'recording_id': RID, 'entries': [
                {'candidate_id': cid, 'approval_binding': self.bank.store.reference(cid)['approval_binding'],
                 'human_verified': True, 'label': label} for cid, label in labels.items()]})

    def select(self, emotion='happy', fixed=False):
        return self.bank.select(emotion, 0.5, 'warm, conversational', fixed=fixed)

    def fabricate_best(self, cid):
        """Existing store contract, fabricated completed result; no worker/generation."""
        job = self.bank.store.create_job([cid], 0)
        ref = self.bank.store.reference(cid)
        aid = 'a' * 32
        audio = self.bank.store.job_output(job['job_id']) / (aid + '.wav')
        audio.write_bytes(self.audio.read_bytes())
        job.update(status='completed', items=[{'audio_id': aid, 'candidate_id': cid,
            'reference_id': ref['reference_id'], 'approval_binding': ref['approval_binding'],
            'audio_sha256': common.digest(audio), 'metrics': {},
            'rating': {'listened': True, 'speaker_similarity': 4, 'pronunciation': 5, 'naturalness': 4}}])
        self.bank.store.write_job(job)
        self.bank.store.select(job['job_id'], aid)
        return job, audio

    def test_all_twenty_candidates_but_unreviewed_never_eligible(self):
        self.add(20)
        originals = [self.review_path, self.config_path, self.source, self.audio,
                     self.candidates_path, self.record_path, self.diarization_path,
                     self.review_path.with_name(RID + '.asr.private.json')]
        before = {path: common.digest(path) for path in originals}
        with patch.object(p, 'approve') as approve:
            summary = self.bank.build()
            approve.assert_not_called()
        self.assertEqual((summary['candidates'], summary['quality_pass'], summary['eligible']), (20, 20, 0))
        self.assertEqual(len(self.snapshot()['entries']), 20)
        for entry in self.snapshot()['entries']:
            self.assertFalse(entry['human_review']['reviewed'])
            self.assertIsNone(entry['human_emotion'])
            self.assertIsNone(entry['approval_binding'])
            self.assertIsNone(entry['reference_id'])
            self.assertFalse(entry['eligible'])
            self.assertTrue(entry['auto_checks']['quality_pass'])
            speaker = entry['auto_checks']['speaker_consistency']
            self.assertIsNone(speaker['embedding_similarity'])
            self.assertFalse(speaker['embedding_similarity_measured'])
            self.assertEqual(speaker['embedding_similarity_provenance'], 'no-current-bound-measurement')
            self.assertEqual(speaker['provenance']['speaker_source'], 'existing-human-speaker-selection')
            self.assertEqual(speaker['provenance']['overlap_source'], 'existing-diarization')
            self.assertFalse(speaker['identity_verified'])
            self.assertFalse(speaker['calibrated'])
        self.assert_code('NO_ELIGIBLE_REFERENCE', self.select)
        self.assertFalse((self.workspace / 'references').exists())
        self.assertEqual({path: common.digest(path) for path in originals}, before)

    def test_valid_approval_export_and_private_resolution(self):
        self.approve()
        approval_path = self.workspace / 'metadata' / (CID + '.approval.private.json')
        before = {path: common.digest(path) for path in (approval_path, self.review_path)}
        summary = self.bank.build()
        self.assertEqual(summary['eligible'], 1)
        choice = self.select()
        self.assertTrue(choice['fallback'])
        self.assertEqual(choice['fallback_reason'], 'REQUESTED_EMOTION_UNAVAILABLE')
        self.assertEqual(choice['emotion_source'], 'unclassified')
        self.assertFalse(choice['neutral_verified'])
        self.assertFalse(choice['baseline_neutral_verified'])
        self.assertEqual(set(self.bank.resolve(choice)),
            {'candidate_id', 'approval_binding', 'reference_id', 'session_path', 'reference_audio'})
        self.assertEqual(self.bank.resolve(choice)['reference_audio'].read_bytes(), self.audio.read_bytes())
        self.assertNotIn('session_path', choice)
        self.assertEqual({path: common.digest(path) for path in before}, before)

    def test_flags_without_explicit_approval_are_not_eligible(self):
        review = common.read_json(self.review_path)
        review['candidates'][0].update(dict.fromkeys(bank.HUMAN_FLAGS, True))
        write(self.review_path, review)
        self.assertEqual(self.bank.build()['eligible'], 0)
        self.assertTrue(self.snapshot()['entries'][0]['human_review']['reviewed'])
        self.assert_code('NO_ELIGIBLE_REFERENCE', self.select)

    def test_revoke_after_select_is_rejected_without_rebuild(self):
        self.approve()
        self.bank.build()
        selection = self.select()
        config = common.read_json(self.config_path)
        config['consent']['voice_cloning_allowed'] = False
        write(self.config_path, config)
        self.assertEqual(self.bank.summary()['eligible'], 0)
        self.assert_code('NO_ELIGIBLE_REFERENCE', self.select)
        self.assert_code('REFERENCE_SELECTION_STALE', lambda: self.bank.resolve(selection))

    def test_resolve_validates_only_chosen_reference_without_ranking_scan(self):
        ids = self.add(3)
        self.approve(ids)
        self.bank.build()
        selected = self.select()
        with patch.object(self.bank, '_current', side_effect=AssertionError('NO_FULL_BANK_SCAN')), \
                patch.object(self.bank.store, 'reference', wraps=self.bank.store.reference) as reference:
            resolved = self.bank.resolve(selected)
        reference.assert_called_once_with(selected['candidate_id'], expected_binding=selected['approval_binding'])
        self.assertEqual(resolved['candidate_id'], selected['candidate_id'])

    def test_resolve_still_rejects_source_quality_and_speaker_selection_changes(self):
        self.approve()
        self.bank.build()
        selected = self.select()
        source = self.source.read_bytes()
        try:
            self.source.write_bytes(source + b'changed owned source')
            self.assert_code('SOURCE_CHANGED', lambda: self.bank.resolve(selected))
        finally:
            self.source.write_bytes(source)
        config = common.read_json(self.config_path)
        changed = copy.deepcopy(config)
        changed['quality'] = {'min_seconds': 2}
        try:
            write(self.config_path, changed)
            self.assert_code('REFERENCE_BANK_STALE', lambda: self.bank.resolve(selected))
        finally:
            write(self.config_path, config)
        record = common.read_json(self.record_path)
        changed = copy.deepcopy(record)
        changed['speaker_selection']['selection_id'] = 'f' * 32
        try:
            write(self.record_path, changed)
            self.assert_code('REFERENCE_BANK_STALE', lambda: self.bank.resolve(selected))
        finally:
            write(self.record_path, record)
        self.assertEqual(self.bank.resolve(selected)['candidate_id'], selected['candidate_id'])

    def test_review_edit_approval_removal_and_export_tamper_fail_closed(self):
        self.approve()
        self.bank.build()
        selected = self.select()
        paths = (self.review_path,
                 self.workspace / 'metadata' / (CID + '.approval.private.json'),
                 self.bank.resolve(selected)['reference_audio'])
        for path in paths:
            before = path.read_bytes()
            try:
                if path == self.review_path:
                    review = common.read_json(path)
                    review['candidates'][0]['transcript'] = 'changed fabricated fixture'
                    write(path, review)
                elif 'approval' in path.name:
                    path.unlink()
                else:
                    path.write_bytes(before + b'changed owned export')
                self.assertEqual(self.bank.summary()['eligible'], 0)
                self.assert_code('NO_ELIGIBLE_REFERENCE', self.select)
                self.assert_code('REFERENCE_SELECTION_STALE', lambda: self.bank.resolve(selected))
            finally:
                path.write_bytes(before)

    def test_existing_best_is_fixed_default_and_missing_emotion_fallback(self):
        ids = self.add(2)
        self.approve(ids)
        self.bank.build()
        # Pick the entry that loses the deterministic ID tie, using actual store validation.
        best = sorted(ids)[-1]
        self.fabricate_best(best)
        for fixed in (False, True):
            selection = self.select('worried', fixed=fixed)
            self.assertEqual(selection['candidate_id'], best)
            self.assertFalse(selection['baseline_neutral_verified'])
            self.assertFalse(selection['neutral_verified'])
        self.assertEqual(self.select(fixed=True)['fallback_reason'], 'FIXED_DEFAULT')
        fresh = bank.ReferenceBank(self.config_path, RID, synthetic=True)
        self.assertEqual(fresh.select('happy', 0.2, 'warm', fixed=True)['candidate_id'], best)

    def test_shallow_bank_path_and_rebuild_preserve_reviews_approvals_and_best(self):
        ids = self.add(2)
        self.approve(ids)
        self.bank.build()
        best = max(ids)
        self.fabricate_best(best)
        protected = [self.review_path, self.review_path.with_name(RID + '.asr.private.json'),
                     self.config_path, self.candidates_path,
                     self.bank.store.root() / 'selected_reference.private.json']
        protected += [self.workspace / 'metadata' / (cid + '.approval.private.json') for cid in ids]
        before = {path: common.digest(path) for path in protected}
        summary = self.bank.build()
        path = self.bank._path()
        self.assertEqual(path.parent, self.bank.store.root())
        self.assertEqual(path.name, 'reference_bank.private.json')
        self.assertLess(len(str(path.resolve())), 260)
        self.assertEqual(summary['eligible'], 2)
        self.assertEqual(summary['human_neutral_eligible'], 0)
        self.assertEqual(sum(summary['coverage'][emotion] for emotion in bank.EMOTIONS), 0)
        self.assertEqual(self.select(fixed=True)['candidate_id'], best)
        self.assertFalse(self.select(fixed=True)['baseline_neutral_verified'])
        self.assertEqual({path: common.digest(path) for path in protected}, before)

    def test_default_tie_is_deterministic_and_ratings_break_equal_quality(self):
        ids = self.add(3)
        self.approve(ids)
        self.bank.build()
        self.assertEqual(self.select(fixed=True)['candidate_id'], min(ids))
        best = max(ids)
        job, _ = self.fabricate_best(best)
        # No selected preference: use current validated ratings to resolve quality tie.
        with patch.object(self.bank.store, 'selected', return_value=None):
            self.assertEqual(self.select(fixed=True)['candidate_id'], best)
        self.assertEqual(self.bank.store.load_job(job['job_id'])['status'], 'completed')

    def test_all_six_human_labels_and_neutral_verification(self):
        ids = self.add(6)
        self.approve(ids)
        self.bank.build()
        self.human_labels(dict(zip(ids, bank.EMOTIONS)))
        self.bank.build()
        summary = self.bank.summary()
        for cid, emotion in zip(ids, bank.EMOTIONS):
            selection = self.select(emotion)
            self.assertEqual(selection['candidate_id'], cid)
            self.assertEqual(selection['reference_emotion'], emotion)
            self.assertEqual(selection['emotion_source'], 'human')
            self.assertFalse(selection['fallback'])
            self.assertEqual(selection['neutral_verified'], emotion == 'neutral')
            self.assertEqual(summary['coverage'][emotion], 1)
        self.assertEqual(summary['human'], 6)
        self.assertEqual(summary['human_neutral_eligible'], 1)
        # Rebuild keeps an explicit bound human label even if the sidecar is removed.
        (self.bank.store.root() / 'reference_emotions.private.json').unlink()
        self.bank.build()
        self.assertEqual(self.bank.summary()['human'], 6)

    def test_stale_or_unverified_sidecar_never_becomes_human_ground_truth(self):
        self.approve()
        self.bank.build()
        self.human_labels({CID: 'neutral'})
        path = self.bank.store.root() / 'reference_emotions.private.json'
        value = common.read_json(path)
        value['entries'][0]['approval_binding'] = '0' * 64
        write(path, value)
        self.bank.build()
        self.assertIsNone(self.snapshot()['entries'][0]['human_emotion'])
        self.assertFalse(self.select(fixed=True)['neutral_verified'])
        self.human_labels({CID: 'neutral'})
        value = common.read_json(path)
        value['entries'][0]['human_verified'] = False
        write(path, value)
        self.assertEqual(self.bank.build()['human'], 0)

    def test_human_label_beats_pseudo_and_pseudo_neutral_is_not_verified(self):
        ids = self.add(2)
        self.approve(ids)
        self.bank.build()
        self.human_labels({ids[0]: 'happy'})
        self.bank.build()
        # Explicit pseudo fixture, not a measured classifier claim.
        value = self.snapshot()
        other = next(x for x in value['entries'] if x['candidate_id'] == ids[1])
        other['pseudo_emotion'].update(label='happy', confidence=0.45, calibrated=False)
        write(self.bank.store.root() / 'reference_bank.private.json', value)
        self.assertEqual(self.select('happy')['candidate_id'], ids[0])
        other['pseudo_emotion'].update(label='neutral', confidence=0.45)
        write(self.bank.store.root() / 'reference_bank.private.json', value)
        selection = self.select('neutral')
        self.assertEqual(selection['emotion_source'], 'pseudo')
        self.assertFalse(selection['neutral_verified'])
        self.assertFalse(selection['reference_neutral_verified'])
        other['pseudo_emotion']['confidence'] = 0.39
        write(self.bank.store.root() / 'reference_bank.private.json', value)
        self.assertTrue(self.select('neutral')['fallback'])

    def test_intensity_and_style_break_only_same_emotion_source_quality_ties(self):
        ids = self.add(2)
        self.approve(ids)
        self.bank.build()
        self.human_labels(dict.fromkeys(ids, 'happy'))
        self.bank.build()
        value = self.snapshot()
        by_id = {x['candidate_id']: x for x in value['entries']}
        # Manufactured acoustic descriptor inputs, not an emotion/listening claim.
        by_id[ids[0]]['acoustic_features'].update(relative_rms_db=-3,
            relative_pitch_ratio=0.9, pitch_frame_count=10)
        by_id[ids[1]]['acoustic_features'].update(relative_rms_db=3,
            relative_pitch_ratio=1.1, pitch_frame_count=10)
        path = self.bank.store.root() / 'reference_bank.private.json'
        write(path, value)
        low = self.bank.select('happy', 0.0, 'conversational')
        high = self.bank.select('happy', 1.0, 'conversational')
        self.assertEqual(low['candidate_id'], ids[0])
        self.assertEqual(high['candidate_id'], ids[1])
        self.assertTrue(high['selection_conditioning']['used_in_ranking'])
        self.assertFalse(high['selection_conditioning']['perceptual_validated'])
        self.assertTrue(high['selection_conditioning']['uncalibrated'])
        self.assertFalse(high['voice_style_applied'])
        self.assertEqual(self.bank.select('happy', 0.5, 'gentle, soft')['candidate_id'], ids[0])
        self.assertEqual(self.bank.select('happy', 0.5, 'bright, lively')['candidate_id'], ids[1])
        # A higher-quality reference wins before acoustic compatibility.
        by_id[ids[0]]['quality']['metrics']['ranking_heuristic'] = 1.0
        by_id[ids[1]]['quality']['metrics']['ranking_heuristic'] = 0.9
        write(path, value)
        self.assertEqual(self.bank.select('happy', 1.0, 'bright')['candidate_id'], ids[0])
        # Human source also wins before compatibility, even with lower quality.
        by_id[ids[0]]['quality']['metrics']['ranking_heuristic'] = 0.8
        by_id[ids[1]]['human_emotion'] = None
        by_id[ids[1]]['pseudo_emotion'].update(label='happy', confidence=0.45)
        write(path, value)
        self.assertEqual(self.bank.select('happy', 1.0, 'bright')['candidate_id'], ids[0])
        # User-selected best remains exact for fixed and missing-emotion fallback.
        self.fabricate_best(ids[1])
        for fixed, emotion in ((True, 'happy'), (False, 'worried')):
            choice = self.bank.select(emotion, 0.0, 'gentle', fixed=fixed)
            self.assertEqual(choice['candidate_id'], ids[1])
            self.assertFalse(choice['selection_conditioning']['used_in_ranking'])

    def test_asr_measurements_are_not_human_verification_or_accuracy(self):
        self.bank.build()
        entry = self.snapshot()['entries'][0]
        check = entry['asr_check']
        self.assertAlmostEqual(check['avg_logprob'], -0.3)
        self.assertAlmostEqual(check['no_speech_prob'], 0.2)
        self.assertEqual(check['max_no_speech_prob'], 0.3)
        self.assertTrue(check['measured'])
        self.assertFalse(check['human_transcript_verified'])
        self.assertFalse(check['calibrated'])
        review = common.read_json(self.review_path)
        review['candidates'][0]['asr_segments'] = [{'avg_logprob': -9, 'no_speech_prob': 1}]
        review['candidates'][0]['transcript_verified'] = True
        write(self.review_path, review)
        self.bank.build()
        check = self.snapshot()['entries'][0]['asr_check']
        self.assertAlmostEqual(check['avg_logprob'], -0.3)  # immutable original ASR wins
        self.assertTrue(check['human_transcript_verified'])
        self.assertFalse(self.snapshot()['entries'][0]['eligible'])
        missing = bank._asr_check({'audio_sha256': 'owned', 'asr_segments': [
            {'avg_logprob': -0.1}, {'avg_logprob': float('nan'), 'no_speech_prob': 2}]}, {}, 'owned')
        self.assertFalse(missing['measured'])
        self.assertIsNone(missing['no_speech_prob'])
        self.assertIn('ASR_METRICS_MISSING', missing['reasons'])

    def test_asr_warning_flags_do_not_override_human_transcript_verification(self):
        self.approve()
        path = self.review_path.with_name(RID + '.asr.private.json')
        value = common.read_json(path)
        value['candidates'][0]['asr_segments'] = [
            {'start': 0, 'end': 4, 'avg_logprob': -1.4, 'no_speech_prob': 0.9}]
        write(path, value)
        self.assertEqual(self.bank.build()['eligible'], 1)
        check = self.snapshot()['entries'][0]['asr_check']
        self.assertEqual(check['heuristic_flags'], {'low_avg_logprob': True, 'high_no_speech_prob': True})
        self.assertTrue(check['human_transcript_verified'])
        self.assertTrue(check['uncalibrated'])
        edge = bank._asr_check({'audio_sha256': 'owned', 'asr_segments': [
            {'avg_logprob': -1, 'no_speech_prob': 0.6}]}, {}, 'owned')
        self.assertEqual(edge['heuristic_flags'], {'low_avg_logprob': False, 'high_no_speech_prob': False})

    def test_bound_speaker_audit_is_diagnostic_only_and_stale_scores_disappear(self):
        ids = self.add(2)
        self.approve(ids)
        self.bank.build()
        self.fabricate_best(CID)
        ref = self.bank.store.reference(CID)
        path = self.bank.store.root() / 'speaker_audit.private.json'
        value = {'schema': 'songi-speaker-audit-v1', 'recording_id': RID,
            'default_candidate_id': CID, 'default_approval_binding': ref['approval_binding'],
            'model': 'owned-fake-qwen', 'revision': 'owned-fixture-only',
            'metric_independent': False, 'identity_verified': False,
            'entries': [{'candidate_id': cid, 'audio_sha256': common.digest(self.audio),
                         'cosine_to_default': -0.25 if cid != CID else 1.0} for cid in ids]}
        write(path, value)
        self.assertEqual(self.bank.build()['eligible'], 2)  # no cosine threshold
        for entry in self.snapshot()['entries']:
            speaker = entry['auto_checks']['speaker_consistency']
            self.assertIsInstance(speaker['embedding_similarity'], float)
            self.assertEqual(speaker['embedding_similarity_method'], 'QwenSelfEncoderDiagnostic')
            self.assertTrue(speaker['embedding_similarity_measured'])
            self.assertEqual(speaker['embedding_similarity_provenance'], 'current-selected-default-bound-audit')
            self.assertFalse(speaker['identity_verified'])
            self.assertFalse(speaker['metric_independent'])
            self.assertTrue(speaker['uncalibrated'])
        # A wrong per-candidate audio hash suppresses only that score.
        value['entries'][1]['audio_sha256'] = '0' * 64
        write(path, value)
        _, current = self.bank._current()
        other = next(x for x in current if x['candidate_id'] == ids[1])
        self.assertIsNone(other['auto_checks']['speaker_consistency']['embedding_similarity'])
        # A stale default approval binding suppresses the entire audit, without gating TTS.
        value['default_approval_binding'] = '0' * 64
        write(path, value)
        _, current = self.bank._current()
        self.assertEqual(len(current), 2)
        self.assertTrue(all(x['auto_checks']['speaker_consistency']['embedding_similarity'] is None
                            for x in current))
        value['default_approval_binding'] = ref['approval_binding']
        write(path, value)
        # Changing the human best invalidates an audit against the old best.
        with patch.object(self.bank.store, 'selected', return_value={
                'candidate_id': ids[1], 'reference_id': self.bank.store.reference(ids[1])['reference_id']}):
            _, current = self.bank._current()
            self.assertTrue(all(x['auto_checks']['speaker_consistency']['embedding_similarity'] is None
                                for x in current))

    def test_quality_reuses_existing_thresholds_and_rejects_approved_silence(self):
        tone(self.audio, amplitude=0)
        sha = common.digest(self.audio)
        entries = common.read_json(self.candidates_path)
        entries[0]['audio_sha256'] = sha
        write(self.candidates_path, entries)
        review = common.read_json(self.review_path)
        review['candidates'][0]['audio_sha256'] = sha
        write(self.review_path, review)
        self.approve()
        with patch.object(p, 'quality', wraps=p.quality) as measured:
            self.assertEqual(self.bank.build()['eligible'], 0)
            self.assertEqual(measured.call_args.args[2], {})
        entry = self.snapshot()['entries'][0]
        self.assertFalse(entry['quality']['pass'])
        self.assertIn('SILENCE', entry['quality']['reasons'])
        self.assertIn('LOW_LEVEL', entry['quality']['reasons'])
        self.assertEqual(entry['quality']['metrics']['duration_s'], 4)
        self.assertTrue(entry['human_review']['reviewed'])
        self.assert_code('NO_ELIGIBLE_REFERENCE', self.select)

    def test_quality_failures_and_cpu_features_on_owned_tones(self):
        for amplitude, seconds, reason in ((1.0, 4, 'CLIPPING'), (0.15, 1, 'DURATION')):
            with self.subTest(reason=reason):
                tone(self.audio, amplitude=amplitude, seconds=seconds)
                quality, features = bank._measure(self.audio, {})
                self.assertIn(reason, quality['reasons'])
                self.assertFalse(quality['pass'])
                self.assertGreater(features['pitch_frame_count'], 0)
                self.assertFalse(features['calibrated'])
        tone(self.audio)
        quality, features = bank._measure(self.audio, {})
        self.assertTrue(quality['pass'])
        self.assertAlmostEqual(features['pitch_median_hz'], 220, delta=12)

    def test_acoustic_failure_retains_candidate_but_fails_closed(self):
        self.approve()
        with patch.object(bank, '_measure', side_effect=RuntimeError('private path must not escape')):
            summary = self.bank.build()
        self.assertEqual((summary['candidates'], summary['eligible']), (1, 0))
        self.assertEqual(self.snapshot()['entries'][0]['quality']['reasons'], ['ACOUSTIC_ANALYSIS_UNAVAILABLE'])
        self.assertNotIn('private path must not escape', json.dumps(self.snapshot()))

    def test_overlap_and_other_speaker_are_only_heuristics_and_block_eligibility(self):
        self.approve()
        diarization = common.read_json(self.diarization_path)
        diarization['turns'].append({'start': 1, 'end': 2, 'speaker': 'SPEAKER_00'})
        for speaker in ('SPEAKER_01', 'SPEAKER_00'):
            record = common.read_json(self.record_path)
            record['diarization_sha256'] = common.binding(diarization)
            record['speaker_selection'].update(speaker=speaker, diarization_sha256=common.binding(diarization))
            write(self.diarization_path, diarization)
            write(self.record_path, record)
            self.assertEqual(self.bank.build()['eligible'], 0)
            self.assertFalse(self.snapshot()['entries'][0]['auto_checks']['speaker_consistency']['pass'])

    def test_pseudo_labels_are_low_confidence_and_do_not_force_shy_worried(self):
        raised = {'relative_rms_db': 3, 'relative_pitch_ratio': 1.2, 'pitch_frame_count': 10}
        lowered = {'relative_rms_db': -3, 'relative_pitch_ratio': 0.9, 'pitch_frame_count': 10}
        for label in ('happy', 'angry', 'surprised'):
            value = bank._pseudo(label, raised, 3)
            self.assertEqual(value['label'], label)
            self.assertLess(value['confidence'], 0.5)
            self.assertFalse(value['calibrated'])
            self.assertTrue(value['uncertain'])
        for label in ('shy', 'worried'):
            self.assertEqual(bank._pseudo(label, raised, 3)['label'], 'unclassified')
            value = bank._pseudo(label, lowered, 3)
            self.assertEqual(value['label'], label)
            self.assertLess(value['confidence'], bank.PSEUDO_SELECTION_THRESHOLD)
        for text in ('plain owned fixture', 'happy angry', 'not happy', 'unhappy'):
            self.assertEqual(bank._pseudo(text, raised, 3)['label'], 'unclassified')
        self.assertEqual(bank._pseudo('happy', raised, 1)['label'], 'unclassified')

    def test_sanitized_numeric_summary_and_bounded_request_contract(self):
        self.approve()
        self.bank.build()
        summary = self.bank.summary()
        self.assertEqual(set(summary['coverage']), set(bank.LABELS))
        for value in summary.values():
            if isinstance(value, dict):
                self.assertTrue(all(type(count) is int for count in value.values()))
            else:
                self.assertIs(type(value), int)
        serialized = json.dumps(summary)
        for private in (CID, RID, str(self.workspace), 'owned fixture'):
            self.assertNotIn(private, serialized)
        serialized_bank = json.dumps(self.snapshot())
        self.assertNotIn('owned fixture', serialized_bank)
        self.assertNotIn('asr_transcript', serialized_bank)
        for emotion in ('unclassified', 'sad', None):
            self.assert_code('EMOTION_INVALID', lambda: self.bank.select(emotion, 0.5, 'warm'))
        for intensity in (-1, 2, True, None, float('nan'), float('inf')):
            self.assert_code('INTENSITY_INVALID', lambda: self.bank.select('happy', intensity, 'warm'))
        for style in ('', ' ', 'x' * 301, 'warm\nprivate', None):
            self.assert_code('VOICE_STYLE_INVALID', lambda: self.bank.select('happy', 0.5, style))
        self.assert_code('FIXED_INVALID', lambda: self.bank.select('happy', 0.5, 'warm', fixed=1))
        self.assert_code('REFERENCE_SELECTION_INVALID', lambda: self.bank.resolve(None))


if __name__ == '__main__':
    unittest.main()
