"""Request validation regressions and numeric benchmark on owned tones only."""
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import statistics
import time
import unittest
from unittest.mock import patch

from . import common, pipeline as p
from . import test_reference_bank as bank_fixtures
from .test_review import CID, write


def fixture(cleanup, count=20, approved=7, rated=4):
    case = bank_fixtures.ReferenceBankTests(methodName='test_valid_approval_export_and_private_resolution')
    cleanup(case.doCleanups)
    case.setUp()
    ids = case.add(count)
    case.approve(ids[:approved])
    case.bank.build()
    for cid in ids[:rated]:
        case.fabricate_best(cid)
    return case, ids


def measure(case, repeats=3):
    """Only synthetic wall times/call counts; no paths, IDs, text or config."""
    timings, counts = [], []
    for _ in range(repeats):
        calls = Counter()
        digest = p.digest

        def counted_digest(path):
            calls['digest_calls'] += 1
            if Path(path).name == case.source.name:
                calls['source_hashes'] += 1
            elif Path(path).parent.name == case.audio.parent.name:
                calls['candidate_hashes'] += 1
            return digest(path)

        with ExitStack() as stack:
            stack.enter_context(patch.object(p, 'digest', side_effect=counted_digest))
            for name in ('record', 'candidates'):
                mock = stack.enter_context(patch.object(p, name, wraps=getattr(p, name)))
                calls[name] = mock
            started = time.perf_counter()
            case.bank.summary()
            selection = case.select()
            case.bank.resolve(selection)
            timings.append(time.perf_counter() - started)
            counts.append({key: value.call_count if hasattr(value, 'call_count') else value
                           for key, value in calls.items()})
    return {'candidates': 20, 'approvals': 7, 'ratings': 4, 'repeats': repeats,
            'median_s': statistics.median(timings), 'samples_s': timings, 'calls': counts}


class RequestSnapshotTests(unittest.TestCase):
    def test_synthetic_selection_contract(self):
        case, ids = fixture(self.addCleanup)
        self.assertEqual(case.bank.summary()['eligible'], 7)
        selection = case.select()
        self.assertEqual(selection['candidate_id'], ids[3])
        self.assertEqual(case.bank.resolve(selection)['candidate_id'], ids[3])

    def test_new_requests_rehash_source_and_even_unapproved_candidate_bytes(self):
        case, ids = fixture(self.addCleanup, count=3, approved=2, rated=0)
        selection = case.select()
        operations = (case.bank.summary, case.select, lambda: case.bank.resolve(selection))
        for operation in operations:
            with patch.object(p, 'digest', wraps=p.digest) as hashes:
                operation()
            paths = [call.args[0].name for call in hashes.call_args_list]
            self.assertIn(case.source.name, paths)
            self.assertTrue(all(cid + '.wav' in paths for cid in ids))
        # Same size and restored mtime: no stat-only trust, even for an
        # unapproved candidate that can never be selected for TTS.
        for path, code in ((case.source, 'SOURCE_CHANGED'),
                           (case.audio.with_name(ids[-1] + '.wav'), 'CANDIDATE_CHANGED')):
            before, stamp = path.read_bytes(), path.stat()
            try:
                path.write_bytes(before[:-1] + bytes([before[-1] ^ 1]))
                os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                for operation in operations:
                    case.assert_code(code, operation)
            finally:
                path.write_bytes(before)
                os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

    def test_scoped_reuse_keeps_config_metadata_review_approval_and_exports_live(self):
        case, _ = fixture(self.addCleanup, count=2, approved=1, rated=0)
        store = case.bank.store
        snapshot = store._snapshot()
        reference = store.reference(CID, _snapshot=snapshot)
        approval = case.workspace / 'metadata' / (CID + '.approval.private.json')
        files = [(case.config_path, 'CLONING_CONSENT_REQUIRED',
                  lambda x: x['consent'].update(voice_cloning_allowed=False)),
                 (case.config_path, 'ANALYSIS_CONSENT_REQUIRED',
                  lambda x: x['consent'].update(local_processing_allowed=False)),
                 (case.config_path, 'CANDIDATES_STALE',
                  lambda x: x.update(quality={'min_seconds': 2})),
                 (case.record_path, 'CANDIDATES_STALE',
                  lambda x: x['speaker_selection'].update(selection_id='f' * 32)),
                 (case.diarization_path, 'DIARIZATION_CHANGED',
                  lambda x: x.update(turns=[])),
                 (case.candidates_path, 'CANDIDATES_STALE',
                  lambda x: x[0].update(audio_sha256='0' * 64)),
                 (case.review_path, 'APPROVAL_STALE',
                  lambda x: x['candidates'][0].update(transcript='changed owned test')),
                 (case.review_path, 'HUMAN_REVIEW_REQUIRED',
                  lambda x: x['candidates'][0].update(listened=False)),
                 (case.review_path, 'HUMAN_REVIEW_REQUIRED',
                  lambda x: x['candidates'][0].update(exclude=True)),
                 (approval, 'APPROVAL_STALE', lambda x: x.update(approved=False)),
                 (approval, 'APPROVAL_STALE', lambda x: x.update(binding='0' * 64))]
        for path, code, mutate in files:
            with self.subTest(code=code, kind=path.suffix):
                before = path.read_bytes()
                try:
                    document = common.read_json(path)
                    mutate(document)
                    write(path, document)
                    case.assert_code(code, lambda: store.reference(CID, _snapshot=snapshot))
                finally:
                    path.write_bytes(before)
        for name in ('session.private.json', 'provenance.private.json', 'reference.wav'):
            path = reference['session_path'].parent / name
            before = path.read_bytes()
            try:
                path.write_bytes(before + b'changed owned export')
                case.assert_code('EXPORTED_REFERENCE_CHANGED',
                                 lambda: store.reference(CID, _snapshot=snapshot))
            finally:
                path.write_bytes(before)
        before = approval.read_bytes()
        try:
            approval.unlink()
            case.assert_code('APPROVED_REFERENCE_REQUIRED',
                             lambda: store.reference(CID, _snapshot=snapshot))
        finally:
            approval.write_bytes(before)

    def test_every_consent_and_human_review_flag_remains_required_with_reuse(self):
        case, _ = fixture(self.addCleanup, count=1, approved=1, rated=0)
        store = case.bank.store
        snapshot = store._snapshot()
        consent = ('all_parties_analysis_permission', 'local_processing_allowed',
                   'speaker_permission', 'rights_holder_permission',
                   'voice_cloning_allowed', 'reviewed_by_user')
        for key in consent:
            with self.subTest(consent=key):
                before = case.config_path.read_bytes()
                try:
                    document = common.read_json(case.config_path)
                    document['consent'][key] = False
                    write(case.config_path, document)
                    code = ('ANALYSIS_CONSENT_REQUIRED' if key in consent[:2]
                            else 'CLONING_CONSENT_REQUIRED')
                    case.assert_code(code, lambda: store.reference(CID, _snapshot=snapshot))
                finally:
                    case.config_path.write_bytes(before)
        for key in bank_fixtures.bank.HUMAN_FLAGS:
            with self.subTest(review_flag=key):
                before = case.review_path.read_bytes()
                try:
                    document = common.read_json(case.review_path)
                    document['candidates'][0][key] = False
                    write(case.review_path, document)
                    case.assert_code('HUMAN_REVIEW_REQUIRED',
                                     lambda: store.reference(CID, _snapshot=snapshot))
                finally:
                    case.review_path.write_bytes(before)

    def test_final_fresh_selection_gate_blocks_mutation_during_rating_scan(self):
        case, ids = fixture(self.addCleanup, count=2, approved=1, rated=1)
        reference = case.bank.store.reference(CID)
        approval = case.workspace / 'metadata' / (CID + '.approval.private.json')
        changes = [(case.source, 'SOURCE_CHANGED', None),
                   (case.audio.with_name(ids[-1] + '.wav'), 'CANDIDATE_CHANGED', None),
                   (reference['reference_audio'], 'EXPORTED_REFERENCE_CHANGED', None),
                   (case.config_path, 'CLONING_CONSENT_REQUIRED',
                    lambda x: x['consent'].update(voice_cloning_allowed=False)),
                   (case.review_path, 'HUMAN_REVIEW_REQUIRED',
                    lambda x: x['candidates'][0].update(no_private_information=False)),
                   (approval, 'APPROVAL_STALE', lambda x: x.update(approved=False)),
                   (case.diarization_path, 'DIARIZATION_CHANGED', lambda x: x.update(turns=[]))]
        ratings = case.bank._ratings
        for path, code, mutate in changes:
            with self.subTest(code=code):
                before = path.read_bytes()

                def during_ratings(*args, **kwargs):
                    result = ratings(*args, **kwargs)
                    if mutate:
                        document = common.read_json(path)
                        mutate(document)
                        write(path, document)
                    else:
                        path.write_bytes(before[:-1] + bytes([before[-1] ^ 1]))
                    return result

                try:
                    with patch.object(case.bank, '_ratings', side_effect=during_ratings):
                        case.assert_code(code, case.select)
                finally:
                    path.write_bytes(before)

    def test_generated_rating_audio_is_rehashed_after_current_scan(self):
        case, _ = fixture(self.addCleanup, count=1, approved=1, rated=1)
        choice = case.bank.store.selected()
        job = case.bank.store.load_job(choice['job_id'])
        audio = case.bank.store.job_output(job['job_id']) / (choice['audio_id'] + '.wav')
        current = case.bank._current

        def after_current(*args, **kwargs):
            result = current(*args, **kwargs)
            audio.write_bytes(audio.read_bytes() + b'changed owned generated audio')
            return result

        with patch.object(case.bank, '_current', side_effect=after_current):
            selection = case.select()
        self.assertIsNone(selection['rank_descriptors']['listening_rating'])
        self.assertIsNone(case.bank.store.selected())

    def test_summary_final_gate_rejects_changes_after_eligibility_scan(self):
        case, ids = fixture(self.addCleanup, count=2, approved=1, rated=0)
        reference = case.bank.store.reference(CID)
        approval = case.workspace / 'metadata' / (CID + '.approval.private.json')
        changes = [(case.source, 'SOURCE_CHANGED', None),
                   (case.audio.with_name(ids[-1] + '.wav'), 'CANDIDATE_CHANGED', None),
                   (reference['reference_audio'], 'EXPORTED_REFERENCE_CHANGED', None),
                   (case.config_path, 'CANDIDATES_STALE',
                    lambda x: x['consent'].update(voice_cloning_allowed=False)),
                   (case.review_path, 'HUMAN_REVIEW_REQUIRED',
                    lambda x: x['candidates'][0].update(no_private_information=False)),
                   (approval, 'APPROVAL_STALE', lambda x: x.update(approved=False)),
                   (case.record_path, 'CANDIDATES_STALE',
                    lambda x: x['speaker_selection'].update(speaker='SPEAKER_00'))]
        current = case.bank._current
        for path, code, mutate in changes:
            with self.subTest(code=code):
                before = path.read_bytes()

                def after_current(*args, **kwargs):
                    result = current(*args, **kwargs)
                    if mutate:
                        document = common.read_json(path)
                        mutate(document)
                        write(path, document)
                    else:
                        path.write_bytes(before[:-1] + bytes([before[-1] ^ 1]))
                    return result

                try:
                    with patch.object(case.bank, '_current', side_effect=after_current):
                        case.assert_code(code, case.bank.summary)
                finally:
                    path.write_bytes(before)

    def test_full_byte_validation_count_is_bounded_per_request(self):
        case, _ = fixture(self.addCleanup, count=3, approved=3, rated=3)
        with patch.object(p, 'record', wraps=p.record) as records, \
                patch.object(p, '_validated_candidates', wraps=p._validated_candidates) as candidates:
            case.bank.summary()
            selection = case.select()
            case.bank.resolve(selection)
        # Summary start/final + select start/final + independent resolve.
        self.assertEqual(records.call_count, 5)
        self.assertEqual(candidates.call_count, 5)


if __name__ == '__main__':
    import sys
    if '--benchmark' in sys.argv:
        with ExitStack() as stack:
            case, _ = fixture(stack.callback)
            print(json.dumps(measure(case)))
    else:
        unittest.main()
