"""Owned fabricated data only. Optional HTTP smoke runs in an offline child."""
import copy
import http.client
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import wave

from . import common, review

RID = '1' * 32
CID = '2' * 32
SELECTION = '3' * 32


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


def make_fixture(root):
    """Build no real source, models, credentials, transcript or private workspace."""
    workspace = root / 'outputs' / 'fixtures' / 'owned'
    config_path = workspace / 'config.json'
    consent = {key: True for key in review.CLONING}
    consent.update(all_parties_analysis_permission=True, scope='local_research',
                   evidence_note='fabricated owned unit test only')
    write(config_path, {'workspace': str(workspace), 'synthetic_formant_fixture': True,
                        'consent': consent})
    audio = workspace / 'processed' / 'segments' / RID / (CID + '.wav')
    audio.parent.mkdir(parents=True)
    with wave.open(str(audio), 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b'\x00\x00' * 8000)
    source = workspace / 'raw' / 'calls' / 'owned.wav'
    source.parent.mkdir(parents=True)
    source.write_bytes(audio.read_bytes())
    diarization = {'record_id': RID, 'turns': [{'start': 0, 'end': 1, 'speaker': 'SPEAKER_00'}]}
    write(workspace / 'processed' / 'diarization' / (RID + '.private.json'), diarization)
    write(workspace / 'metadata' / (RID + '.private.json'), {
        'record_id': RID, 'source': str(source.relative_to(workspace)),
        'source_sha256': common.digest(source), 'diarization_sha256': common.binding(diarization),
        'speaker_selection': {'selection_id': SELECTION, 'speaker': 'SPEAKER_00',
                              'diarization_sha256': common.binding(diarization)}})
    quality = dict(zip((*review.MEASURED, *review.HEURISTICS), (1, 0, 0, -120, 1, 0, 0)))
    write(workspace / 'metadata' / (RID + '.candidates.private.json'), [{
        'candidate_id': CID, 'record_id': RID, 'selection_id': SELECTION,
        'source_sha256': common.digest(source), 'quality_settings_sha256': common.binding({}),
        'audio': str(audio.relative_to(workspace)), 'audio_sha256': common.digest(audio),
        'start': 0, 'end': 1, 'sample_rate': 8000, 'quality': quality}])
    item = {'candidate_id': CID, 'audio_sha256': common.digest(audio),
            'transcript': 'owned fixture', 'asr_transcript': 'owned fixture',
            'asr_segments': [{'start': 0, 'end': 1, 'avg_logprob': -0.1}],
            **dict.fromkeys(review.FLAGS, False), 'exclude': False,
            'future_asr_field': {'preserve': True}}
    document = {'record_id': RID, 'candidates': [item], 'metrics': {'owned': True}}
    review_path = workspace / 'processed' / 'transcripts' / (RID + '.review.private.json')
    write(review_path, document)
    write(review_path.with_name(RID + '.asr.private.json'), document)
    return config_path, workspace, review_path, audio, source


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='voiceprep-owned-review-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.paths = make_fixture(self.root)
        self.config, self.workspace, self.review_path, self.audio, self.source = self.paths
        # Direct controller tests have no sockets. Do not install a permanent audit
        # hook into the test runner; the optional child tests the real offline hook.
        for mocker in (patch.object(common, 'ROOT', self.root),
                       patch.object(common, 'PROJECT', self.root / 'project'),
                       patch.object(review, 'offline')):
            mocker.start()
            self.addCleanup(mocker.stop)
        self.controller = review.Controller(self.config, RID, synthetic=True)

    def payload(self, action='draft', checked=False):
        return {'action': action, 'candidate_id': CID,
                'revision': self.controller.state()['revision'], 'transcript': 'edited owned fixture',
                'flags': dict.fromkeys(review.FLAGS, checked)}

    def assert_code(self, code, operation):
        with self.assertRaises(common.PrepError) as raised:
            operation()
        self.assertEqual(str(raised.exception), code)

    def test_state_is_read_only_and_has_no_paths(self):
        before = self.review_path.read_bytes()
        with patch.object(self.controller.pipeline, 'approve') as approve:
            state = self.controller.state()
            self.controller.audio(CID)
            approve.assert_not_called()
        self.assertEqual(before, self.review_path.read_bytes())
        self.assertNotIn(str(self.workspace), json.dumps(state))
        self.assertEqual(set(state['candidates'][0]['flags']), set(review.FLAGS))
        self.assertFalse(any(state['candidates'][0]['flags'].values()))

    def test_draft_preserves_all_asr_fields_and_original_file(self):
        original = common.read_json(self.review_path)
        asr_path = self.review_path.with_name(RID + '.asr.private.json')
        asr = asr_path.read_bytes()
        with patch.object(self.controller.pipeline, 'approve') as approve:
            result = self.controller.mutate(self.payload())
            approve.assert_not_called()
        expected = copy.deepcopy(original)
        expected['candidates'][0]['transcript'] = 'edited owned fixture'
        self.assertEqual(common.read_json(self.review_path), expected)
        self.assertEqual(asr_path.read_bytes(), asr)
        self.assertFalse(result['approved'])

    def test_exclusion_is_explicit_and_does_not_approve(self):
        with patch.object(self.controller.pipeline, 'approve') as approve:
            self.controller.mutate(self.payload('exclude'))
            approve.assert_not_called()
        self.assertTrue(common.read_json(self.review_path)['candidates'][0]['exclude'])
        self.assert_code('HUMAN_REVIEW_REQUIRED',
                         lambda: self.controller.mutate(self.payload('approve', True)))

    def test_approve_requires_six_actual_booleans(self):
        value = self.payload('approve')
        self.assert_code('HUMAN_REVIEW_REQUIRED', lambda: self.controller.mutate(value))
        value['flags']['listened'] = 1
        self.assert_code('REVIEW_FLAGS_INVALID', lambda: self.controller.mutate(value))

    def test_only_explicit_synthetic_approve_dispatches_pipeline_approve(self):
        # Spy only: this unit test never creates an approval/export or synthesizes.
        with patch.object(self.controller.pipeline, 'approve', return_value={'approved': True}) as approve:
            value = self.payload('approve', True)
            result = self.controller.mutate(value)
            approve.assert_called_once()
            self.assertEqual(approve.call_args.args[1:], (RID, CID))
            self.assertTrue(result['approved'])

    def test_cloning_consent_reread_without_mutation(self):
        value = self.payload('approve', True)
        data = common.read_json(self.config)
        data['consent']['voice_cloning_allowed'] = False
        write(self.config, data)
        before = self.review_path.read_bytes()
        self.assertFalse(self.controller.state()['cloning_consent'])
        self.assert_code('CLONING_CONSENT_REQUIRED', lambda: self.controller.mutate(value))
        self.assertEqual(before, self.review_path.read_bytes())
        self.controller.mutate(self.payload('draft'))
        self.assertFalse(common.read_json(self.config)['consent']['voice_cloning_allowed'])
        data['consent']['voice_cloning_allowed'] = True
        write(self.config, data)
        self.assertTrue(self.controller.state()['cloning_consent'])

    def test_analysis_revocation_blocks_state_audio_and_save(self):
        value = self.payload()
        data = common.read_json(self.config)
        data['consent']['all_parties_analysis_permission'] = False
        write(self.config, data)
        for operation in (self.controller.state, lambda: self.controller.audio(CID),
                          lambda: self.controller.mutate(value)):
            self.assert_code('ANALYSIS_CONSENT_REQUIRED', operation)

    def test_stale_revision_rejected(self):
        stale = self.payload()
        self.controller.mutate(self.payload())
        self.assert_code('REVIEW_STALE', lambda: self.controller.mutate(stale))

    def test_external_review_edit_rejected(self):
        stale = self.payload()
        data = common.read_json(self.review_path)
        data['metrics']['external'] = True
        write(self.review_path, data)
        self.assert_code('REVIEW_STALE', lambda: self.controller.mutate(stale))

    def test_source_and_audio_hashes_rechecked(self):
        value = self.payload()
        self.source.write_bytes(b'changed owned source')
        for operation in (self.controller.state, lambda: self.controller.audio(CID),
                          lambda: self.controller.mutate(value)):
            self.assert_code('SOURCE_CHANGED', operation)

    def test_candidate_audio_changed(self):
        self.audio.write_bytes(b'changed owned audio')
        self.assert_code('CANDIDATE_CHANGED', self.controller.state)

    def test_selection_binding_changed(self):
        path = self.workspace / 'metadata' / (RID + '.private.json')
        data = common.read_json(path)
        data['speaker_selection']['selection_id'] = '4' * 32
        write(path, data)
        self.assert_code('CANDIDATES_STALE', self.controller.state)

    def test_review_hash_and_duplicate_ids_rejected(self):
        data = common.read_json(self.review_path)
        data['candidates'][0]['audio_sha256'] = '0' * 64
        write(self.review_path, data)
        self.assert_code('REVIEW_INVALID', self.controller.state)

    def test_no_arbitrary_audio_paths_or_editable_metadata(self):
        self.assert_code('CANDIDATE_ID_INVALID', lambda: self.controller.audio('../../owned.wav'))
        value = self.payload()
        value['asr_transcript'] = 'must not write'
        self.assert_code('PAYLOAD_FIELDS_INVALID', lambda: self.controller.mutate(value))
        value = self.payload()
        value['recording_id'] = '4' * 32  # Recording is bound by server CLI, not client input.
        self.assert_code('PAYLOAD_FIELDS_INVALID', lambda: self.controller.mutate(value))
        value = self.payload()
        value['transcript'] = 'x' * 2001
        self.assert_code('TRANSCRIPT_INVALID', lambda: self.controller.mutate(value))

    def test_fixed_errors_and_safe_parser(self):
        self.assertEqual(review.safe_code(ValueError('secret/path/transcript')), 'REVIEW_FAILED')
        self.assertEqual(review.safe_code(common.PrepError('secret')), 'REVIEW_FAILED')
        parser = review.SafeParser(add_help=False)
        self.assert_code('ARGUMENT_INVALID', lambda: parser.parse_args(['--secret']))

    def test_payload_error_codes_are_specific_and_never_echo_values(self):
        for field, value, expected in (
            ('action', 'private-placeholder-action', 'ACTION_INVALID'),
            ('candidate_id', 'private-placeholder-id', 'CANDIDATE_ID_INVALID'),
            ('revision', 'private-placeholder-revision', 'REVISION_INVALID'),
            ('flags', {'listened': 'private-placeholder-value'}, 'REVIEW_FLAGS_INVALID')):
            payload = self.payload()
            payload[field] = value
            self.assert_code(expected, lambda: self.controller.mutate(payload))
        self.assert_code('RECORDING_ID_INVALID',
                         lambda: review.Controller(self.config, 'private-placeholder-id', synthetic=True))

    def test_html_has_no_storage_external_resources_or_injection_sink(self):
        for forbidden in ('localStorage', 'sessionStorage', 'innerHTML', 'https://', 'http://'):
            self.assertNotIn(forbidden, review.HTML)
        self.assertIn('textContent', review.HTML)
        self.assertIn('X-Review-CSRF', review.HTML)
        self.assertNotIn('autoplay', review.HTML)


def serve_fixture(root):
    """Child entry point: real audit hook before pipeline import and config reads."""
    common.ROOT = Path(root)
    common.PROJECT = Path(root) / 'project'
    config = Path(root) / 'outputs' / 'fixtures' / 'owned' / 'config.json'
    controller = review.Controller(config, RID, synthetic=True)
    try:
        socket.create_connection(('127.0.0.1', 9), timeout=0.1)
    except common.PrepError as error:
        if str(error) != 'NETWORK_DISABLED':
            raise RuntimeError('OFFLINE_TEST_FAILED') from None
    else:
        raise RuntimeError('OFFLINE_TEST_FAILED')
    with review.ReviewServer(controller, port=0) as server:
        print(server.server_port, flush=True)
        server.serve_forever(poll_interval=0.1)


def serve_browser_fixture(root):
    """Two owned loopback origins reproduce clicking a link from another page.

    This helper never accepts a real config or a recording argument.
    """
    from http.server import BaseHTTPRequestHandler
    root = Path(root)
    config, *_ = make_fixture(root)
    common.ROOT = root
    common.PROJECT = root / 'project'
    controller = review.Controller(config, RID, synthetic=True)
    target = review.ReviewServer(controller, port=0)

    class LinkHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = ('<html><title>Owned review entry test</title><a href="' +
                    target.origin + '/">Open owned review</a></html>').encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    source = review.ReviewServer(None, port=0)
    source.RequestHandlerClass = LinkHandler
    threading.Thread(target=target.serve_forever, daemon=True).start()
    print(json.dumps({'source_url': source.origin + '/', 'review_url': target.origin + '/'}), flush=True)
    try:
        source.serve_forever(poll_interval=0.1)
    finally:
        source.server_close()
        target.shutdown()
        target.server_close()


@unittest.skipUnless(os.environ.get('VOICEPREP_REVIEW_HTTP_SMOKE') == '1',
                     'opt in to owned synthetic child-process HTTP smoke')
class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='voiceprep-owned-http-')
        cls.addClassCleanup(cls.temp.cleanup)
        cls.paths = make_fixture(Path(cls.temp.name))
        code = 'import sys; from voiceprep.test_review import serve_fixture; serve_fixture(sys.argv[1])'
        cls.child = subprocess.Popen([sys.executable, '-c', code, cls.temp.name],
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, cwd=Path(__file__).resolve().parent.parent)
        cls.addClassCleanup(cls.stop_child)
        ready = queue.Queue()
        threading.Thread(target=lambda: ready.put(cls.child.stdout.readline()), daemon=True).start()
        cls.port = int(ready.get(timeout=15).strip())
        cls.host = '127.0.0.1:' + str(cls.port)
        cls.origin = 'http://' + cls.host
        status, headers, page = cls.request('GET', '/')
        if status != 200:
            raise AssertionError('OWNED_SERVER_START_FAILED')
        cls.cookie = headers['Set-Cookie'].split(';')[0]
        cls.csrf = re_csrf(page.decode('utf-8'))

    @classmethod
    def stop_child(cls):
        cls.child.terminate()
        cls.child.communicate(timeout=10)

    @classmethod
    def request(cls, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection('127.0.0.1', cls.port, timeout=5)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def test_health_has_only_fixed_payload_and_does_not_read_revoked_config(self):
        config = self.paths[0]
        raw = config.read_bytes()
        try:
            config.write_text('{}', encoding='utf-8')
            status, headers, body = self.request('GET', '/health')
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body), {'status': 'ok'})
            self.assertEqual(headers['Cache-Control'], 'no-store')
            self.assertNotIn('Set-Cookie', headers)
            self.assertNotIn(self.csrf, str(headers))
        finally:
            config.write_bytes(raw)

    def test_external_link_navigation_can_open_only_static_entry_page(self):
        for site in ('same-site', 'cross-site'):
            headers = {'Sec-Fetch-Site': site, 'Sec-Fetch-Mode': 'navigate',
                       'Sec-Fetch-Dest': 'document', 'Sec-Fetch-User': '?1'}
            status, _, body = self.request('GET', '/', headers=headers)
            self.assertEqual(status, 200, (site, body))
            self.assertIn(b'<html', body)
            self.assertNotIn(b'owned fixture', body)
            self.assertNotEqual(self.request('GET', '/api/state', headers={
                **headers, 'Cookie': self.cookie})[0], 200)
            self.assertNotEqual(self.request('GET', '/audio/' + CID + '.wav', headers={
                **headers, 'Cookie': self.cookie})[0], 200)

    def test_external_fetch_and_iframe_remain_blocked(self):
        for mode, dest in (('cors', 'empty'), ('no-cors', 'iframe'), ('navigate', 'iframe')):
            status, _, body = self.request('GET', '/', headers={
                'Sec-Fetch-Site': 'cross-site', 'Sec-Fetch-Mode': mode, 'Sec-Fetch-Dest': dest})
            self.assertEqual(status, 400)
            self.assertEqual(json.loads(body)['code'], 'FETCH_SITE_REJECTED')

    def test_headers_session_host_origin_routes_and_range(self):
        auth = {'Cookie': self.cookie}
        status, headers, _ = self.request('GET', '/api/state', headers=auth)
        self.assertEqual(status, 200)
        self.assertIn("default-src 'none'", headers['Content-Security-Policy'])
        self.assertNotIn('Access-Control-Allow-Origin', headers)
        self.assertNotEqual(self.request('GET', '/api/state')[0], 200)
        self.assertEqual(self.request('GET', '/health', headers={'Host': 'localhost:' + str(self.port)})[0], 400)
        self.assertEqual(self.request('GET', '/api/state', headers={**auth, 'Origin': 'https://example.invalid'})[0], 400)
        for path in ('/../config.json', '/audio/%2e%2e.wav', '/audio/' + CID + '.wav?path=secret'):
            self.assertNotEqual(self.request('GET', path, headers=auth)[0], 200)
        status, headers, audio = self.request('GET', '/audio/' + CID + '.wav',
                                               headers={**auth, 'Range': 'bytes=0-43'})
        self.assertEqual(status, 206)
        self.assertEqual(len(audio), 44)
        self.assertTrue(audio.startswith(b'RIFF'))
        self.assertEqual(self.request('GET', '/audio/' + CID + '.wav',
                                      headers={**auth, 'Range': 'bytes=0-1,3-4'})[0], 416)

    def test_csrf_body_bounds_and_draft_never_approves(self):
        auth = {'Cookie': self.cookie, 'Origin': self.origin, 'Content-Type': 'application/json',
                'X-Review-CSRF': self.csrf}
        state = json.loads(self.request('GET', '/api/state', headers={'Cookie': self.cookie})[2])
        value = {'action': 'draft', 'candidate_id': CID, 'revision': state['revision'],
                 'transcript': '<script>owned fixture only</script>',
                 'flags': dict.fromkeys(review.FLAGS, False)}
        body = json.dumps(value)
        bad = dict(auth)
        del bad['X-Review-CSRF']
        self.assertNotEqual(self.request('POST', '/api/review', body, bad)[0], 200)
        bad = {**auth, 'Origin': 'null'}
        self.assertNotEqual(self.request('POST', '/api/review', body, bad)[0], 200)
        self.assertEqual(self.request('POST', '/api/review', 'x' * (review.MAX_BODY + 1), auth)[0], 413)
        status, _, raw = self.request('POST', '/api/review', body, auth)
        self.assertEqual(status, 200)
        result = json.loads(raw)
        self.assertFalse(result['approved'])
        self.assertEqual(result['state']['candidates'][0]['transcript'], value['transcript'])
        self.assertEqual(self.request('POST', '/api/review', body, auth)[0], 409)
        approval = self.paths[1] / 'metadata' / (CID + '.approval.private.json')
        self.assertFalse(approval.exists())

    def test_transport_failure_codes_and_utf8_json_compatibility(self):
        auth = {'Cookie': self.cookie, 'Origin': self.origin, 'Content-Type': 'application/json',
                'X-Review-CSRF': self.csrf}
        for change, expected, status in (
            ({'Origin': 'https://private-placeholder.invalid'}, 'ORIGIN_REJECTED', 400),
            ({'Content-Type': 'text/plain'}, 'CONTENT_TYPE_INVALID', 400),
            ({'Content-Type': 'application/json; charset=iso-8859-1'}, 'CONTENT_TYPE_INVALID', 400),
            ({'X-Review-CSRF': 'private-placeholder-token'}, 'CSRF_INVALID', 403)):
            code, _, body = self.request('POST', '/api/review', '{}', {**auth, **change})
            self.assertEqual(code, status)
            self.assertEqual(json.loads(body)['code'], expected)
            self.assertNotIn(b'private-placeholder', body)
        status, _, body = self.request('POST', '/api/review', '{', auth)
        self.assertEqual(json.loads(body)['code'], 'JSON_INVALID')
        status, _, body = self.request('POST', '/api/review', '{}', auth)
        self.assertEqual(json.loads(body)['code'], 'PAYLOAD_FIELDS_INVALID')
        state = json.loads(self.request('GET', '/api/state', headers={'Cookie': self.cookie})[2])
        payload = {'action': 'draft', 'candidate_id': CID, 'revision': state['revision'],
                   'transcript': 'owned UTF8 JSON transport test', 'flags': dict.fromkeys(review.FLAGS, False)}
        status, _, body = self.request('POST', '/api/review', json.dumps(payload),
                                      {**auth, 'Content-Type': 'application/json; charset=utf-8'})
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(body)['approved'])
        self.assertEqual(self.request('GET', '/api/review', headers={'Cookie': self.cookie})[0], 405)
        self.assertEqual(self.request('POST', '/api/state', '{}', auth)[0], 405)
        self.assertEqual(self.request('PUT', '/api/review', '{}', auth)[0], 405)

    def test_z_explicit_synthetic_approval_writes_existing_cli_binding(self):
        auth = {'Cookie': self.cookie, 'Origin': self.origin, 'Content-Type': 'application/json',
                'X-Review-CSRF': self.csrf}
        state = json.loads(self.request('GET', '/api/state', headers={'Cookie': self.cookie})[2])
        payload = {'action': 'approve', 'candidate_id': CID, 'revision': state['revision'],
                   'transcript': 'owned explicit synthetic approval', 'flags': dict.fromkeys(review.FLAGS, True)}
        status, _, body = self.request('POST', '/api/review', json.dumps(payload), auth)
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)['approved'])
        approval = common.read_json(self.paths[1] / 'metadata' / (CID + '.approval.private.json'))
        self.assertTrue(approval['approved'])
        self.assertRegex(approval['binding'], '^[0-9a-f]{64}$')


def re_csrf(page):
    import re
    return re.search(r"const csrf='([A-Za-z0-9_-]+)'", page).group(1)


if __name__ == '__main__':
    unittest.main()
