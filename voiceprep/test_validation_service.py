"""Fake store/bridge only: orchestration without media, models or private files."""
import copy
import threading
import unittest
from unittest.mock import MagicMock, patch

from .common import PrepError
from .validation_service import ValidationService, fixed_failure


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.store = MagicMock()
        self.store.sync_approved.return_value = {'references': [], 'export_errors': []}
        self.store.list_jobs.return_value = []
        self.store.selected.return_value = None
        self.bridge = MagicMock(running=False)
        self.factory = MagicMock(return_value=self.bridge)
        with patch('voiceprep.validation_service.ValidationStore', return_value=self.store):
            self.service = ValidationService('owned.json', '1' * 32, synthetic=True,
                                             bridge_factory=self.factory)
        self.addCleanup(self.service.close)

    def approve(self):
        self.store.sync_approved.return_value = {
            'references': [{'candidate_id': '2' * 32, 'reference_id': '3' * 32}],
            'export_errors': []}

    def test_start_and_empty_poll_never_load_or_generate(self):
        self.service.start()
        self.service.start()
        state = self.service.state()
        self.assertEqual(state['references'], [])
        self.assertEqual(state['worker'], {'running': False, 'busy': False})
        self.bridge.generate.assert_not_called()
        self.bridge.clear_cache.assert_not_called()

    def test_auto_export_watcher_without_synthesis(self):
        self.approve()
        self.service.start()
        self.assertEqual(len(self.service.state()['references']), 1)
        self.bridge.generate.assert_not_called()

    def test_no_approved_reference_rejects_generate(self):
        with self.assertRaisesRegex(PrepError, '^APPROVED_REFERENCE_REQUIRED$'):
            self.service.mutate({'action': 'generate', 'candidate_ids': ['2' * 32], 'target_slot': 0})
        self.store.create_job.assert_not_called()
        self.bridge.generate.assert_not_called()

    def test_unused_controls_do_not_start_worker(self):
        for action in ('clear_cache', 'unload', 'refresh'):
            self.service.mutate({'action': action})
        self.bridge.generate.assert_not_called()
        self.bridge.unload.assert_not_called()
        self.bridge.clear_cache.assert_not_called()

    def test_invalid_payload_is_fixed(self):
        for value in (None, {}, {'action': 'approve'}, {'action': 'refresh', 'path': 'secret'}):
            with self.assertRaisesRegex(PrepError, '^VALIDATION_PAYLOAD_INVALID$'):
                self.service.mutate(value)

    def test_async_job_poll_and_duplicate_rejection(self):
        self.approve()
        job = {'job_id': '4' * 32, 'status': 'completed', 'reference_bindings': [
            {'candidate_id': '2' * 32, 'approval_binding': 'a' * 64}]}
        self.store.create_job.return_value = copy.deepcopy(job)
        self.store.load_job.return_value = copy.deepcopy(job)
        entered, release = threading.Event(), threading.Event()
        def generate(_):
            entered.set()
            self.assertTrue(release.wait(5))
        self.bridge.generate.side_effect = generate
        self.addCleanup(release.set)
        payload = {'action': 'generate', 'candidate_ids': ['2' * 32], 'target_slot': 0}
        result = self.service.mutate(payload)
        self.assertTrue(entered.wait(2))
        self.assertTrue(result['accepted'])
        self.assertTrue(self.service.state()['worker']['busy'])
        for request in (payload, {'action': 'unload'}, {'action': 'clear_cache'}):
            with self.assertRaisesRegex(PrepError, '^VALIDATION_BUSY$'):
                self.service.mutate(request)
        release.set()
        self.service._job_thread.join(5)
        self.assertFalse(self.service.state()['worker']['busy'])
        self.bridge.generate.assert_called_once_with(job['job_id'])
        self.store.reference.assert_called_with('2' * 32, 'a' * 64)

    def test_worker_failure_never_leaks_raw_exception(self):
        self.bridge.running = True
        self.bridge.generate.side_effect = ValueError('PRIVATE TRANSCRIPT SHOULD NEVER ESCAPE')
        self.store.load_job.return_value = {'job_id': '4' * 32, 'status': 'queued'}
        self.service._generate('4' * 32)
        written = self.store.write_job.call_args.args[0]
        self.assertEqual(written['error'], 'VALIDATION_FAILED')
        self.assertEqual(written['status'], 'failed')
        self.bridge.clear_cache.assert_called_once_with()

    def test_revocation_after_job_fails_closed(self):
        self.store.load_job.return_value = {'job_id': '4' * 32, 'status': 'completed',
            'reference_bindings': [{'candidate_id': '2' * 32, 'approval_binding': 'a' * 64}]}
        self.store.reference.side_effect = PrepError('APPROVAL_STALE')
        self.service._generate('4' * 32)
        self.assertEqual(self.store.write_job.call_args.args[0]['error'], 'APPROVAL_STALE')

    def test_revoked_reference_invalidates_idle_ram_cache(self):
        self.bridge.running = True
        self.approve()
        self.service._refresh()
        self.store.sync_approved.return_value = {'references': [], 'export_errors': []}
        self.service._refresh()
        self.bridge.clear_cache.assert_called_once_with()

    def test_restart_marks_orphan_failed_without_retry(self):
        self.store.list_jobs.return_value = [{'job_id': '4' * 32, 'status': 'running'}]
        self.store.load_job.return_value = {'job_id': '4' * 32, 'status': 'running'}
        self.service.start()
        self.assertEqual(self.store.write_job.call_args.args[0]['error'], 'WORKER_INTERRUPTED')
        self.bridge.generate.assert_not_called()

    def test_rating_selection_audio_delegate_without_inference(self):
        rating = {'action': 'rate'}
        self.service.mutate(rating)
        self.store.rate.assert_called_once_with(rating)
        self.service.mutate({'action': 'select', 'job_id': '4' * 32, 'audio_id': '5' * 32})
        self.store.select.assert_called_once_with('4' * 32, '5' * 32)
        self.service.audio('5' * 32)
        self.store.audio.assert_called_once_with('5' * 32)
        self.bridge.generate.assert_not_called()

    def test_failure_allowlist(self):
        self.assertEqual(fixed_failure(PrepError('CUDA_OOM')), 'CUDA_OOM')
        self.assertEqual(fixed_failure(PrepError('a private path')), 'VALIDATION_FAILED')


if __name__ == '__main__':
    unittest.main()
