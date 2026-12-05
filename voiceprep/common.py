"""Privacy boundaries shared by user-operated, single-job offline tools."""
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
MODELS = ROOT / 'models'
FORMATS = {'.wav', '.flac', '.mp3', '.m4a'}


class PrepError(Exception):
    pass


def require(condition, code):
    if not condition:
        raise PrepError(code)


@contextmanager
def quiet():
    """Discard Python and native diagnostics; never save raw library exceptions."""
    with open(os.devnull, 'w') as sink:
        sys.stdout.flush()
        sys.stderr.flush()
        originals = [os.dup(1), os.dup(2)]
        try:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            with redirect_stdout(sink), redirect_stderr(sink):
                yield
        finally:
            for fd, original in zip((1, 2), originals):
                os.dup2(original, fd)
                os.close(original)


def offline():
    # Must precede imports of HF/pyannote/ASR and any private media processing.
    os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
        HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_PROGRESS_BARS='1',
        TRANSFORMERS_OFFLINE='1', PYANNOTE_METRICS_ENABLED='0', OTEL_SDK_DISABLED='true',
        HF_HOME=str(ROOT / 'cache' / 'hf'), PYTHONFAULTHANDLER='0')
    os.environ.pop('HF_TOKEN', None)
    os.environ.pop('HUGGING_FACE_HUB_TOKEN', None)
    def audit(event, args):
        if event in {'socket.connect', 'socket.connect_ex', 'socket.getaddrinfo', 'socket.sendto'}:
            raise PrepError('NETWORK_DISABLED')
    sys.addaudithook(audit)


def local_path(value, base):
    require(isinstance(value, str) and value.strip() and '://' not in value
        and not value.startswith(('\\\\', '//')) and '\x00' not in value, 'LOCAL_PATH_REQUIRED')
    path = Path(value)
    # No NTFS alternate streams. Permit the drive-letter colon only.
    require(':' not in value[2:] if re.match(r'^[A-Za-z]:', value) else ':' not in value,
            'LOCAL_PATH_REQUIRED')
    require(not path.drive or path.is_absolute(), 'LOCAL_PATH_REQUIRED')
    path = Path(os.path.abspath(path if path.is_absolute() else base / path))
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.WinDLL('kernel32')
        kernel.GetDriveTypeW.argtypes = [ctypes.c_wchar_p]
        require(kernel.GetDriveTypeW(path.anchor) != 4, 'NETWORK_DRIVE_REJECTED')
    # Inspect parent-first before resolve()/opening children. Windows SMB is not a
    # Python socket and would bypass the socket audit hook via a junction/UNC path.
    for part in [*reversed(path.parents), path]:
        try:
            info = os.lstat(part)
        except FileNotFoundError:
            break
        require(not stat.S_ISLNK(info.st_mode) and
            not (getattr(info, 'st_file_attributes', 0) & 1024), 'REPARSE_POINT_REJECTED')
    resolved = path.resolve()
    require(not str(resolved).startswith(('\\\\', '//')), 'LOCAL_PATH_REQUIRED')
    return resolved


def inside(path, parent):
    path = local_path(str(path), Path.cwd())
    require(path.is_relative_to(parent.resolve()), 'PATH_OUTSIDE_WORKSPACE')
    return path


def identifier(value):
    require(isinstance(value, str) and re.fullmatch(r'[a-f0-9]{32}', value), 'ID_INVALID')
    return value


def read_json(path):
    path = local_path(str(path), Path.cwd())
    require(path.stat().st_size < 16 * 1024 * 1024, 'METADATA_TOO_LARGE')
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, value, *, exclusive=False):
    path = local_path(str(path), Path.cwd())
    path.parent.mkdir(parents=True, exist_ok=True)
    path = local_path(str(path), Path.cwd())
    if exclusive:
        with path.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8'))
        os.replace(temporary, path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def binding(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode('utf-8')).hexdigest()


def configuration(path, synthetic=False):
    path = local_path(str(path), Path.cwd())
    if synthetic:
        inside(path, ROOT / 'outputs' / 'fixtures')
    else:
        require(not path.is_relative_to(PROJECT), 'PRIVATE_CONFIG_OUTSIDE_PROJECT_REQUIRED')
    data = read_json(path)
    consent = data.get('consent', {})
    require(all(consent.get(key) is True for key in ('all_parties_analysis_permission',
        'local_processing_allowed')) and consent.get('scope') == 'local_research'
        and isinstance(consent.get('evidence_note'), str) and consent['evidence_note'].strip(),
        'ANALYSIS_CONSENT_REQUIRED')
    workspace = local_path(data['workspace'], path.parent)
    if synthetic:
        inside(workspace, ROOT / 'outputs' / 'fixtures')
        require(data.get('synthetic_formant_fixture') is True, 'SYNTHETIC_ONLY')
    else:
        require(not workspace.is_relative_to(PROJECT), 'PRIVATE_WORKSPACE_OUTSIDE_PROJECT_REQUIRED')
    data['_workspace'] = workspace
    data['_config'] = path
    data['_synthetic'] = synthetic
    settings = data.get('quality', {})
    for name, low, high, default in (
        ('min_seconds', 1, 30, 3), ('max_seconds', 1, 30, 10),
        ('max_clipping_fraction', 0, 1, 0.001), ('max_silence_fraction', 0, 1, 0.35),
        ('min_rms_dbfs', -120, 0, -38), ('silence_dbfs', -120, 0, -42),
        ('boundary_padding_seconds', 0, 0.5, 0.12),
        ('max_noise_flatness_heuristic', 0, 1, 0.6)):
        number = settings.get(name, default)
        require(type(number) in (int, float) and math.isfinite(number) and low <= number <= high,
                'QUALITY_SETTINGS_INVALID')
    require(settings.get('min_seconds', 3) <= settings.get('max_seconds', 10), 'QUALITY_SETTINGS_INVALID')
    require(type(data.get('num_speakers', 2)) is int and data.get('num_speakers', 2) == 2,
            'TWO_SPEAKERS_REQUIRED')
    for name, default in (('segmentation_batch_size', 2), ('embedding_batch_size', 4)):
        require(type(data.get(name, default)) is int and 1 <= data.get(name, default) <= 8,
                'BATCH_SIZE_INVALID')
    require(type(data.get('max_candidates', 20)) is int and 1 <= data.get('max_candidates', 20) <= 100,
            'CANDIDATE_LIMIT_INVALID')
    require(type(data.get('max_call_minutes', 120)) in (int, float) and
        math.isfinite(data.get('max_call_minutes', 120)) and 0 < data.get('max_call_minutes', 120) <= 120,
        'CALL_LIMIT_INVALID')
    return data
