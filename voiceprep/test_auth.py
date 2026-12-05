"""Offline tests use fabricated credentials only; never read the real store."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import urllib.error
import urllib.request

from voiceprep import auth


FAKE = 'hf_' + 'fabricatedtestcredential' * 2


class AuthenticationTests(unittest.TestCase):
    def test_token_shape(self):
        self.assertEqual(auth.validate_token(FAKE), FAKE)
        for value in ('', 'bad', FAKE + '\n', None, FAKE + ' '):
            with self.assertRaises(auth.AuthError):
                auth.validate_token(value)

    @unittest.skipUnless(os.name == 'nt', 'Windows DPAPI')
    def test_dpapi_round_trip_dummy_only(self):
        encrypted = auth.crypt(FAKE.encode())
        self.assertNotIn(FAKE.encode(), encrypted)
        self.assertEqual(auth.crypt(encrypted, decrypt=True), FAKE.encode())

    def test_atomic_encrypted_store(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'private' / 'dummy.dpapi'
            with patch.object(auth, 'crypt', return_value=b'ENCRYPTED'):
                auth.save_token(FAKE, path)
            self.assertEqual(path.read_bytes(), b'ENCRYPTED')
            self.assertEqual(len(list(path.parent.iterdir())), 1)
            with patch.object(auth, 'crypt', return_value=FAKE.encode()):
                self.assertEqual(auth.load_token(path), FAKE)

    def test_missing_store(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(auth.AuthError, '^AUTH_NOT_CONFIGURED$'):
                auth.load_token(Path(folder) / 'absent')

    def test_cross_host_redirect_denied(self):
        handler = auth.SameHostRedirect()
        request = urllib.request.Request(auth.ACCESS_URL, method='HEAD')
        for destination in ('http://huggingface.co/x', 'https://other.invalid/x',
                            'https://huggingface.co:444/x'):
            with self.assertRaises(auth.AuthError):
                handler.redirect_request(request, None, 302, '', {}, destination)

    def test_access_head_only(self):
        response = Mock(status=200)
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        opener = Mock()
        opener.open.return_value = response
        with patch.object(auth.urllib.request, 'build_opener', return_value=opener):
            auth.verify_access(FAKE)
        request = opener.open.call_args.args[0]
        self.assertEqual(request.get_method(), 'HEAD')
        self.assertEqual(request.full_url, auth.ACCESS_URL)
        response.read.assert_not_called()

    def test_fixed_http_errors(self):
        for status, expected in ((401, 'AUTH_FAILED'), (403, 'MODEL_ACCESS_DENIED'),
                                 (429, 'AUTH_RATE_LIMITED'), (500, 'AUTH_CHECK_FAILED')):
            opener = Mock()
            opener.open.side_effect = urllib.error.HTTPError(auth.ACCESS_URL, status, FAKE, {}, None)
            with patch.object(auth.urllib.request, 'build_opener', return_value=opener):
                with self.assertRaisesRegex(auth.AuthError, '^' + expected + '$'):
                    auth.verify_access(FAKE)

    def test_network_exception_redacted(self):
        opener = Mock()
        opener.open.side_effect = RuntimeError(FAKE)
        with patch.object(auth.urllib.request, 'build_opener', return_value=opener):
            with self.assertRaisesRegex(auth.AuthError, '^AUTH_NETWORK_FAILED$'):
                auth.verify_access(FAKE)

    def test_no_echo_fallback(self):
        with patch.object(auth.sys.stdin, 'isatty', return_value=False), \
                patch.object(auth.getpass, 'getpass') as prompt, contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(auth.main(['login']), 1)
        prompt.assert_not_called()
        self.assertEqual(output.getvalue().strip(), 'INTERACTIVE_TERMINAL_REQUIRED')

    def test_cli_argument_redacted(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(auth.main(['login', FAKE]), 1)
        self.assertNotIn(FAKE, output.getvalue())

    def test_failed_login_does_not_store(self):
        with patch.object(auth.sys.stdin, 'isatty', return_value=True), \
                patch.object(auth.getpass, 'getpass', return_value=FAKE), \
                patch.object(auth, 'verify_access', side_effect=auth.AuthError('AUTH_FAILED')), \
                patch.object(auth, 'save_token') as save, contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(auth.main(['login']), 1)
        save.assert_not_called()
        self.assertEqual(output.getvalue().strip(), 'AUTH_FAILED')

    def test_success_output_only(self):
        with patch.object(auth.sys.stdin, 'isatty', return_value=True), \
                patch.object(auth.getpass, 'getpass', return_value=FAKE), \
                patch.object(auth, 'verify_access'), patch.object(auth, 'save_token'), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(auth.main(['login']), 0)
        self.assertEqual(output.getvalue().strip(), 'AUTH_OK: COMMUNITY_1_ACCESS_CONFIRMED')


if __name__ == '__main__':
    unittest.main()
