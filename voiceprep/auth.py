"""User-operated masked HF login. Never pass a token on the command line."""
import argparse
import ctypes
from ctypes import wintypes
import getpass
import os
from pathlib import Path
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import warnings


ROOT = Path(__file__).resolve().parent
STORE = ROOT / 'private' / 'hf_token.dpapi'
ACCESS_URL = ('https://huggingface.co/pyannote/speaker-diarization-community-1/'
              'resolve/3533c8cf8e369892e6b79ff1bf80f7b0286a54ee/config.yaml')


class AuthError(Exception):
    """Only fixed, non-sensitive codes may leave this module's CLI."""


class Blob(ctypes.Structure):
    _fields_ = [('size', wintypes.DWORD), ('data', ctypes.POINTER(ctypes.c_ubyte))]


def crypt(data, *, decrypt=False):
    """Windows DPAPI, current-user scope; no system/global credential changes."""
    if os.name != 'nt':
        raise AuthError('WINDOWS_REQUIRED')
    if not data or len(data) > 65536:
        raise AuthError('CREDENTIAL_INVALID')
    dll = ctypes.WinDLL('crypt32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    array = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source = Blob(len(data), array)
    result = Blob()
    if decrypt:
        operation = dll.CryptUnprotectData
        second = None
    else:
        operation = dll.CryptProtectData
        second = 'SONGI voiceprep HF download credential'
    operation.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p if decrypt else wintypes.LPCWSTR,
                         ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                         wintypes.DWORD, ctypes.POINTER(Blob)]
    operation.restype = wintypes.BOOL
    try:
        # CRYPTPROTECT_UI_FORBIDDEN, not CRYPTPROTECT_LOCAL_MACHINE.
        if not operation(ctypes.byref(source), second, None, None, None, 1, ctypes.byref(result)):
            raise AuthError('CREDENTIAL_DECRYPT_FAILED' if decrypt else 'CREDENTIAL_SAVE_FAILED')
        return ctypes.string_at(result.data, result.size)
    finally:
        ctypes.memset(array, 0, len(data))
        if result.data:
            ctypes.memset(result.data, 0, result.size)
            kernel.LocalFree(ctypes.cast(result.data, ctypes.c_void_p))


def validate_token(token):
    if not isinstance(token, str) or not re.fullmatch(r'hf_[A-Za-z0-9]{20,200}', token):
        raise AuthError('TOKEN_FORMAT_INVALID')
    return token


class SameHostRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        destination = urllib.parse.urlsplit(newurl)
        if destination.scheme != 'https' or destination.hostname != 'huggingface.co' or destination.port not in (None, 443):
            raise AuthError('AUTH_REDIRECT_REJECTED')
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def verify_access(token):
    """HEAD of a gated config only. No account information or response body logged."""
    validate_token(token)
    opener = urllib.request.build_opener(SameHostRedirect())
    request = urllib.request.Request(ACCESS_URL, method='HEAD',
        headers={'Authorization': 'Bearer ' + token, 'User-Agent': 'SONGI-local-voiceprep/1'})
    try:
        with opener.open(request, timeout=20) as response:
            if response.status != 200:
                raise AuthError('AUTH_FAILED')
    except urllib.error.HTTPError as error:
        code = error.code
        error.close()
        raise AuthError({401: 'AUTH_FAILED', 403: 'MODEL_ACCESS_DENIED',
                         429: 'AUTH_RATE_LIMITED'}.get(code, 'AUTH_CHECK_FAILED')) from None
    except AuthError:
        raise
    except Exception:
        raise AuthError('AUTH_NETWORK_FAILED') from None


def save_token(token, path=STORE):
    encrypted = crypt(validate_token(token).encode('ascii'))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.dpapi', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(encrypted)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def load_token(path=STORE):
    """For the bounded download helper only; never print or serialize its result."""
    try:
        if not path.is_file():
            raise AuthError('AUTH_NOT_CONFIGURED')
        if path.stat().st_size > 65536:
            raise AuthError('CREDENTIAL_INVALID')
        return validate_token(crypt(path.read_bytes(), decrypt=True).decode('ascii'))
    except AuthError:
        raise
    except Exception:
        raise AuthError('CREDENTIAL_READ_FAILED') from None


class SafeParser(argparse.ArgumentParser):
    def error(self, message):
        # Never echo unknown arguments: a user might accidentally paste a token.
        raise AuthError('ARGUMENT_INVALID')


def main(argv=None):
    try:
        parser = SafeParser(description=__doc__)
        parser.add_argument('action', choices=['login', 'check'])
        args = parser.parse_args(argv)
        if args.action == 'login':
            if not sys.stdin.isatty():
                raise AuthError('INTERACTIVE_TERMINAL_REQUIRED')
            with warnings.catch_warnings():
                warnings.simplefilter('error', getpass.GetPassWarning)
                token = getpass.getpass('New HF Read Token (hidden): ')
            verify_access(token)
            save_token(token)
            del token
        else:
            token = load_token()
            verify_access(token)
            del token
        print('AUTH_OK: COMMUNITY_1_ACCESS_CONFIRMED', flush=True)
        return 0
    except AuthError as error:
        print(str(error), flush=True)
    except (KeyboardInterrupt, EOFError):
        print('AUTH_CANCELLED', flush=True)
    except Exception:
        # Never print raw network/crypto/library exception messages or traceback.
        print('AUTH_OPERATION_FAILED', flush=True)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
