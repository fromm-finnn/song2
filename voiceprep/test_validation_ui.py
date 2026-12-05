"""Owned fixtures only: no validation service, private config, models or GPU."""
import copy
import http.client
import io
import json
import math
import os
from pathlib import Path
import queue
import re
import struct
import subprocess
import sys
import threading
from types import ModuleType
import unittest
from unittest.mock import MagicMock, patch
import wave

from . import review, validation
from .common import PrepError

CID = '1' * 32
AID = '2' * 32
JID = '3' * 32
RID = '4' * 32


class FakeService:
    """In-memory test tone, explicitly fabricated state and manual ratings."""

    def __init__(self, empty=False):
        self.calls = []
        self.started = False
        self.closed = False
        self.error = None
        self.fail_start = False
        self.snapshot = {
            'settings': {'model': 'owned-fixture-base', 'revision': 'owned-fixture-revision',
                         'language': 'Korean', 'seed': 20261205,
                         'generation_parameters': {'do_sample': False},
                         'targets': ['안녕하세요. 오늘도 만나서 반가워요.',
                                     '창밖에 비가 내려서 우산을 챙겼어요.',
                                     '천천히 읽고 발음을 확인해 주세요.',
                                     '내일 오후 세 시에 다시 만나요.'],
                         'prompt_cache_capacity': 4, 'max_references': 4},
            'references': [] if empty else [
                {'candidate_id': CID, 'reference_id': 'owned-reference',
                 'audio_id': CID, 'duration_s': 1.0,
                 'transcript': 'OWNED FIXTURE: test tone, not speech <script>text only</script>'}],
            'jobs': [], 'worker': {'running': False, 'busy': False},
            'selected': None, 'export_errors': []}
        stream = io.BytesIO()
        with wave.open(stream, 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b''.join(struct.pack('<h', int(1000 * math.sin(i * math.tau * 440 / 16000)))
                                     for i in range(16000)))
        self.wav = stream.getvalue()

    def start(self):
        self.started = True
        if self.fail_start:
            raise ValueError('OWNED-SECRET-PATH')

    def close(self):
        self.closed = True

    def state(self):
        if self.error:
            raise self.error
        return copy.deepcopy(self.snapshot)

    def audio(self, audio_id):
        if audio_id not in (CID, AID):
            raise PrepError('AUDIO_UNKNOWN')
        return self.wav

    def mutate(self, payload):
        self.calls.append(copy.deepcopy(payload))
        action = payload.get('action')
        if action == 'generate':
            if payload != {'action': 'generate', 'candidate_ids': [CID], 'target_slot': 0}:
                raise PrepError('REFERENCES_INVALID')
            memory = {'allocated_mib': 1.0, 'reserved_mib': 2.0,
                      'peak_allocated_mib': 3.0, 'peak_reserved_mib': 4.0}
            self.snapshot['jobs'] = [{
                'job_id': JID, 'status': 'completed', 'error': None,
                'settings': copy.deepcopy(self.snapshot['settings']),
                'items': [{'audio_id': AID, 'candidate_id': CID, 'reference_id': 'owned-reference',
                           'target_slot': 0, 'rating': None,
                           'metrics': {'model_load_s': 0.1, 'prompt_build_s': 0.2,
                                       'cache_hit': False, 'synthesis_s': 0.3,
                                       'audio_duration_s': 1.0, 'rtf': 0.3,
                                       'synthesis_memory': memory,
                                       'model_memory': {'seconds': 0.1, 'after': memory},
                                       'prompt_memory': None}}]}]
            return {'accepted': True, 'job_id': JID}
        if action in ('rate', 'select'):
            if payload.get('job_id') != JID or payload.get('audio_id') != AID or not self.snapshot['jobs']:
                raise PrepError('JOB_UNKNOWN')
            item = self.snapshot['jobs'][0]['items'][0]
            if action == 'rate':
                if (payload.get('listened') is not True or
                        any(type(payload.get(k)) is not int or not 1 <= payload[k] <= 5
                            for k in ('speaker_similarity', 'pronunciation', 'naturalness')) or
                        not isinstance(payload.get('notes'), str) or len(payload['notes']) > 1000):
                    raise PrepError('RATING_INVALID')
                item['rating'] = {k: v for k, v in payload.items()
                                  if k not in ('action', 'job_id', 'audio_id')}
                return {'saved': True}
            if item['rating'] is None or item['rating']['listened'] is not True:
                raise PrepError('RATING_REQUIRED')
            self.snapshot['selected'] = {'job_id': JID, 'audio_id': AID, 'candidate_id': CID}
            return {'selected': True}
        if action in ('refresh', 'clear_cache', 'unload'):
            return {'saved': True}
        if action == 'owned_fixed_error':
            raise PrepError('RATING_INVALID')
        if action == 'owned_raw_error':
            raise PrepError('OWNED-SECRET-PATH')
        raise PrepError('VALIDATION_ACTION_INVALID')


class LaunchTests(unittest.TestCase):
    def run_main(self, service, args=None, interrupt=False):
        module = ModuleType('voiceprep.validation_service')
        module.ValidationService = MagicMock(return_value=service)
        server = MagicMock()
        server.__enter__.return_value = server
        server.origin = 'http://127.0.0.1:7863'
        if interrupt:
            server.serve_forever.side_effect = KeyboardInterrupt
        # Restore the shared message mapping so this test never changes review tests.
        with patch.dict(review.MESSAGES), patch.dict(sys.modules, {module.__name__: module}), \
                patch.object(review, 'offline') as offline, \
                patch.object(review, 'ReviewServer', return_value=server) as factory, \
                patch('sys.stdout', new_callable=io.StringIO) as output:
            result = validation.main(args or ['--config', 'owned-fixture.json', '--recording', RID])
            return result, output.getvalue(), module.ValidationService, factory, offline

    def test_default_port_and_injected_html_and_no_automatic_generation(self):
        service = FakeService()
        code, output, constructor, factory, offline = self.run_main(service)
        self.assertEqual(code, 0)
        self.assertEqual(output, 'http://127.0.0.1:7863/\n')
        constructor.assert_called_once_with(Path('owned-fixture.json'), RID, synthetic=False)
        factory.assert_called_once_with(service, 7863, page_html=validation.HTML)
        offline.assert_called_once_with()
        self.assertTrue(service.started and service.closed)
        self.assertEqual(service.calls, [])

    def test_custom_port_owned_synthetic_and_interrupt_cleanup(self):
        service = FakeService()
        code, _, constructor, factory, _ = self.run_main(service, [
            '--config', 'owned-fixture.json', '--recording', RID, '--port', '18763', '--synthetic'], True)
        self.assertEqual(code, 0)
        constructor.assert_called_once_with(Path('owned-fixture.json'), RID, synthetic=True)
        self.assertEqual(factory.call_args.args[1], 18763)
        self.assertTrue(service.closed)

    def test_start_failure_is_fixed_and_closes_service(self):
        service = FakeService()
        service.fail_start = True
        code, output, _, factory, _ = self.run_main(service)
        self.assertEqual((code, output), (1, 'VALIDATION_FAILED\n'))
        self.assertTrue(service.closed)
        factory.assert_not_called()

    def test_cleanup_failure_is_fixed_and_nonzero(self):
        service = FakeService()
        service.close = MagicMock(side_effect=ValueError('OWNED-SECRET-PATH'))
        code, output, _, _, _ = self.run_main(service)
        self.assertEqual(code, 1)
        self.assertTrue(output.endswith('VALIDATION_FAILED\n'))
        self.assertNotIn('OWNED-SECRET', output)

    def test_invalid_arguments_do_not_construct_or_change_runtime_environment(self):
        for args in (['--config', 'OWNED-SECRET'],
                     ['--config', 'x', '--recording', RID, '--port', '0'],
                     ['--config', 'x', '--recording', RID, '--port', 'not-a-port'],
                     ['--config', 'x', '--recording', 'OWNED-SECRET']):
            code, output, constructor, factory, offline = self.run_main(FakeService(), args)
            self.assertEqual(code, 1)
            self.assertIn(output.strip(), ('ARGUMENT_INVALID', 'RECORDING_ID_INVALID'))
            self.assertNotIn('OWNED-SECRET', output)
            constructor.assert_not_called()
            factory.assert_not_called()
            offline.assert_not_called()

    def test_page_is_local_static_and_preserves_explicit_review(self):
        html = validation.HTML
        for forbidden in ('innerHTML', 'outerHTML', 'localStorage', 'sessionStorage',
                          'https://', 'http://', 'autoplay', 'action:\'approve\'', 'document.write'):
            self.assertNotIn(forbidden, html)
        for required in ('__NONCE__', '__CSRF__', 'X-Review-CSRF', '/api/state', '/api/review',
                         'textContent', "listened.checked=false", 'supports_emotion_instruction=false',
                         'peak_allocated_mib', 'peak_reserved_mib', 'model_memory', 'prompt_memory',
                         "candidate_ids:[...chosen]", "action:'rate'", "action:'select'", "action:'refresh'",
                         "action:'clear_cache'", "action:'unload'", 'setTimeout', "preload='none'",
                         '미평가 (null)', 'maxLength=1000'):
            self.assertIn(required, html)
        self.assertIn('승인 대기', html)
        self.assertIn('id="generate" class="primary" type="button" disabled', html)
        self.assertNotIn('target_text', html)

    def test_review_errors_are_not_registered_on_import(self):
        # Importing validation must not replace review's user-facing action messages.
        self.assertNotEqual(review.MESSAGES.get('ACTION_INVALID'), validation.MESSAGES.get('VALIDATION_ACTION_INVALID'))
        self.assertEqual(review.safe_code(PrepError('OWNED-SECRET')), 'REVIEW_FAILED')

    def test_mobile_styles_allow_nested_audio_and_uuid_text_to_shrink(self):
        # Guard the native audio minimum and unbroken UUID regression. Actual
        # 390px document/element geometry still needs main's browser retest.
        css = re.search(r'<style[^>]*>(.*?)</style>', validation.HTML, re.S).group(1)
        self.assertIn('*{box-sizing:border-box}', css)
        self.assertRegex(css, r'body\{[^}]*overflow-wrap:anywhere')
        self.assertRegex(css, r'section,article,label,\.ratings\{min-width:0;max-width:100%\}')
        audio = re.search(r'(?:^|\n)audio\{([^}]*)\}', css).group(1)
        for declaration in ('display:block', 'width:100%', 'max-width:100%', 'min-width:0'):
            self.assertIn(declaration, audio.split(';'))
        self.assertRegex(css, r'\.ratings select\{[^}]*min-width:0')
        self.assertNotRegex(css, r'overflow(?:-x)?\s*:\s*(?:hidden|clip)')

    def test_current_service_codes_have_fixed_server_and_frontend_messages(self):
        codes = (
            'APPROVED_REFERENCE_REQUIRED', 'APPROVAL_STALE', 'REFERENCE_EXPORT_REQUIRED',
            'EXPORTED_REFERENCE_CHANGED', 'EXPORT_REGISTRY_INVALID', 'REFERENCE_VALIDATION_FAILED',
            'REFERENCE_SELECTION_INVALID', 'TARGET_SLOT_INVALID', 'VALIDATION_JOB_INVALID',
            'COMPARISON_SETTINGS_CHANGED', 'VALIDATION_RESULT_UNAVAILABLE', 'GENERATED_AUDIO_CHANGED',
            'VALIDATION_PAYLOAD_INVALID', 'LISTENING_RATING_REQUIRED', 'VALIDATION_AUDIO_INVALID',
            'VALIDATION_BUSY', 'VALIDATION_FAILED', 'WORKER_TIMEOUT', 'WORKER_FAILED',
            'WORKER_NOT_READY', 'ZSTTS_ENVIRONMENT_REQUIRED', 'WORKER_INTERRUPTED',
            'WORKER_START_FAILED', 'WORKER_EXITED', 'WORKER_IO_FAILED', 'WORKER_PROTOCOL_INVALID',
            'INFERENCE_FAILED', 'CUDA_OOM', 'REFERENCE_CHANGED', 'JOB_FAILED',
            'ENVIRONMENT_VERSION_CHANGED', 'CUDA_BF16_REQUIRED', 'MODEL_SNAPSHOT_INVALID',
            'REFERENCE_FORMAT_INVALID')
        with patch.dict(review.MESSAGES):
            validation.install_messages()
            for code in codes:
                with self.subTest(code=code):
                    self.assertIsInstance(validation.MESSAGES[code], str)
                    self.assertTrue(validation.MESSAGES[code])
                    self.assertEqual(review.safe_code(PrepError(code)), code)
                    self.assertRegex(validation.HTML, r'\b' + re.escape(code) + r":'[^']+'")
            self.assertEqual(review.safe_code(PrepError('OWNED-SECRET')), 'REVIEW_FAILED')


def serve_fixture(empty=False):
    """Standalone browser/HTTP helper: fabricated memory and test tone only.

    Prints only an ephemeral owned port. Never accepts a private config/path.
    The caller owns shutdown of this child process.
    """
    validation.install_messages()
    service = FakeService(empty=empty)
    service.start()
    try:
        with review.ReviewServer(service, port=0, page_html=validation.HTML) as server:
            print(server.server_port, flush=True)
            server.serve_forever(poll_interval=0.1)
    finally:
        service.close()


@unittest.skipUnless(os.environ.get('VOICEPREP_REVIEW_HTTP_SMOKE') == '1',
                     'opt in to owned child-process loopback HTTP fixtures')
class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        code = 'from voiceprep.test_validation_ui import serve_fixture; serve_fixture()'
        cls.child = subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True,
                                     cwd=Path(__file__).resolve().parent.parent)
        cls.addClassCleanup(cls.stop_child)
        ready = queue.Queue()
        threading.Thread(target=lambda: ready.put(cls.child.stdout.readline()), daemon=True).start()
        cls.port = int(ready.get(timeout=15).strip())
        cls.origin = 'http://127.0.0.1:' + str(cls.port)
        status, headers, page = cls.request('GET', '/')
        if status != 200:
            raise AssertionError('OWNED_FIXTURE_START_FAILED')
        cls.cookie = headers['Set-Cookie'].split(';')[0]
        cls.csrf = re.search(r"const csrf='([A-Za-z0-9_-]+)'", page.decode('utf-8')).group(1)

    @classmethod
    def stop_child(cls):
        cls.child.terminate()
        cls.child.communicate(timeout=10)

    @classmethod
    def request(cls, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection('127.0.0.1', cls.port, timeout=5)
        try:
            connection.request(method, path, body, headers or {})
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def post(self, payload, headers=None):
        auth = {'Cookie': self.cookie, 'Origin': self.origin, 'X-Review-CSRF': self.csrf,
                'Content-Type': 'application/json; charset=utf-8'}
        return self.request('POST', '/api/review', json.dumps(payload), {**auth, **(headers or {})})

    def test_health_is_fixed_and_has_no_session_or_private_data(self):
        status, headers, body = self.request('GET', '/health')
        self.assertEqual((status, json.loads(body)), (200, {'status': 'ok'}))
        self.assertNotIn('Set-Cookie', headers)
        self.assertNotIn(self.csrf, str(headers))
        self.assertEqual(headers['Cache-Control'], 'no-store')

    def test_injected_page_tokens_security_headers_and_default_review_page(self):
        status, headers, page = self.request('GET', '/')
        self.assertEqual(status, 200)
        self.assertIn('로컬 참조 음성 비교 평가', page.decode('utf-8'))
        self.assertNotIn(b'__NONCE__', page)
        self.assertNotIn(b'__CSRF__', page)
        self.assertIn("script-src 'nonce-" + self.csrf, headers['Content-Security-Policy'])
        self.assertEqual(headers['X-Frame-Options'], 'DENY')
        self.assertIn('voiceprep_review_' + str(self.port), headers['Set-Cookie'])
        with review.ReviewServer(FakeService(), port=0) as server:
            self.assertEqual(server.page_html, review.HTML)

    def test_state_audio_ranges_and_session_reuse_existing_routes(self):
        auth = {'Cookie': self.cookie}
        self.assertEqual(self.request('GET', '/api/state')[0], 403)
        status, _, state = self.request('GET', '/api/state', headers=auth)
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(state)['settings']['targets']), 4)
        status, _, audio = self.request('GET', '/audio/' + CID + '.wav',
                                       headers={**auth, 'Range': 'bytes=0-43'})
        self.assertEqual(status, 206)
        self.assertEqual(len(audio), 44)
        self.assertTrue(audio.startswith(b'RIFF'))
        self.assertEqual(self.request('GET', '/audio/' + CID + '.wav',
                                     headers={**auth, 'Range': 'bytes=0-1,4-5'})[0], 416)
        for path in ('/config.json', '/audio/%2e%2e.wav', '/api/state?config=x'):
            self.assertNotEqual(self.request('GET', path, headers=auth)[0], 200)

    def test_mutation_security_and_fixed_error_boundary(self):
        for headers, expected in (({'X-Review-CSRF': 'owned-wrong-token'}, 'CSRF_INVALID'),
                                  ({'Origin': 'null'}, 'ORIGIN_REJECTED'),
                                  ({'Host': 'localhost:' + str(self.port)}, 'HOST_REJECTED')):
            _, _, raw = self.post({'action': 'refresh'}, headers)
            self.assertEqual(json.loads(raw)['code'], expected)
        for action, expected in (('owned_fixed_error', 'RATING_INVALID'),
                                 ('owned_raw_error', 'REVIEW_FAILED')):
            _, _, raw = self.post({'action': action})
            self.assertEqual(json.loads(raw)['code'], expected)
            self.assertNotIn(b'OWNED-SECRET', raw)

    def test_owned_generate_unrated_then_explicit_rating_and_selection(self):
        status, _, body = self.post({'action': 'generate', 'candidate_ids': [CID], 'target_slot': 0})
        self.assertEqual((status, json.loads(body)['accepted']), (200, True))
        state = json.loads(self.request('GET', '/api/state', headers={'Cookie': self.cookie})[2])
        self.assertIsNone(state['jobs'][0]['items'][0]['rating'])
        self.assertIsNone(state['selected'])
        selection = {'action': 'select', 'job_id': JID, 'audio_id': AID}
        self.assertEqual(json.loads(self.post(selection)[2])['code'], 'RATING_REQUIRED')
        rating = {'action': 'rate', 'job_id': JID, 'audio_id': AID, 'listened': False,
                  'speaker_similarity': 3, 'pronunciation': 4, 'naturalness': 5, 'notes': 'Owned test only'}
        self.assertEqual(json.loads(self.post(rating)[2])['code'], 'RATING_INVALID')
        rating['listened'] = True
        self.assertEqual(self.post(rating)[0], 200)
        self.assertEqual(self.post(selection)[0], 200)
        for action in ('refresh', 'clear_cache', 'unload'):
            self.assertEqual(self.post({'action': action})[0], 200)


if __name__ == '__main__':
    unittest.main()
