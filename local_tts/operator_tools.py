"""Sanitized local maintenance; never emits media, transcripts or raw errors."""
import argparse
import http.cookiejar
import json
from pathlib import Path
import re
import socket
import urllib.error
import urllib.request

PROJECT = Path(__file__).resolve().parent.parent


def app_error_summary():
    logs = list((PROJECT / 'outputs/logs').glob('*.stderr.log'))
    if not logs:
        return {'status': 'NO_APP_LOG'}
    text = max(logs, key=lambda p: p.stat().st_mtime).read_text(encoding='utf-8', errors='replace')
    allowed = {'InvalidPathError', 'FileNotFoundError', 'ValueError', 'TypeError',
               'KeyError', 'RuntimeError', 'ConnectionResetError', 'AttributeError'}
    kinds = [value for value in re.findall(r'^([A-Za-z_.]+Error):', text, re.M)
             if value.split('.')[-1] in allowed]
    return {'status': 'APP_ERROR_SUMMARY', 'exception_types': kinds[-8:],
            'gradio_cache_guard_in_trace': '_check_allowed' in text,
            'audio_postprocess_in_trace': 'postprocess' in text and 'audio.py' in text}


def release_validation_worker(port=7863):
    # Root is static HTML only; never fetch private state/media. Keep the existing
    # session/CSRF/Origin boundary instead of bypassing its validation.
    origin = 'http://127.0.0.1:' + str(port)
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
                                        urllib.request.ProxyHandler({}))
    # Entry revalidates all approved exports/results, not just liveness. Existing
    # review datasets can take longer than the handler's socket-read timeout.
    with opener.open(origin + '/', timeout=30) as response:
        page = response.read(256 * 1024).decode('utf-8')
    token = re.search(r"const csrf='([A-Za-z0-9_-]+)'", page)
    if token is None:
        return {'status': 'VALIDATION_SESSION_FAILED'}
    request = urllib.request.Request(origin + '/api/review',
        data=b'{"action":"unload"}', headers={'Origin': origin,
            'X-Review-CSRF': token.group(1), 'Content-Type': 'application/json'}, method='POST')
    with opener.open(request, timeout=40) as response:
        result = json.loads(response.read(4096))
    return {'status': 'VALIDATION_GPU_RELEASED' if result.get('unloaded') is True
            else 'VALIDATION_GPU_RELEASE_UNCONFIRMED'}


def preservation(config_path, recording_id, verify=False):
    from voiceprep import pipeline as p
    from voiceprep.common import configuration, digest, offline, quiet, read_json, write_json
    from voiceprep.validation_store import ValidationStore
    offline()
    with quiet():
        config = configuration(config_path)
        paths = p.stage_paths(config)
        manifest = paths['metadata'] / 'phase47_preservation.private.json'
        if verify:
            entries = read_json(manifest)['files']
            matching = sum(Path(file).is_file() and digest(Path(file)) == saved
                           for file, saved in entries.items())
            return {'status': 'PRESERVATION_CHECKED', 'files': len(entries),
                    'unchanged': matching, 'changed': len(entries) - matching}
        recording = p.record(config, recording_id)
        entries = p.candidates(config, recording_id)
        files = {Path(config_path).resolve(), recording['_source'], p.record_path(config, recording_id),
                 paths['metadata'] / (recording_id + '.candidates.private.json'),
                 paths['diarization'] / (recording_id + '.private.json'), p.review_path(config, recording_id),
                 paths['transcripts'] / (recording_id + '.asr.private.json')}
        files.update(entry['_audio'] for entry in entries)
        store = ValidationStore(config_path, recording_id)
        for folder in (store.root(), paths['references']):
            if folder.exists():
                files.update(path for path in folder.rglob('*') if path.is_file())
        write_json(manifest, {'files': {str(path): digest(path) for path in files}})
    return {'status': 'PRESERVATION_SNAPSHOT_SAVED', 'files': len(files)}


def main(argv=None):
    # Arguments contain no secrets and parser failures still avoid echoing values.
    class Parser(argparse.ArgumentParser):
        def error(self, message):
            raise ValueError()
    try:
        parser = Parser(add_help=False)
        parser.add_argument('action', choices=['snapshot', 'verify', 'release-validation', 'diagnose-app'])
        parser.add_argument('--config', type=Path,
                            default=PROJECT.parent / 'SONGI_PRIVATE_VOICE/metadata/config.private.json')
        parser.add_argument('--recording', default='')
        args = parser.parse_args(argv)
        if args.action == 'diagnose-app':
            result = app_error_summary()
        elif args.action == 'release-validation':
            result = release_validation_worker()
        else:
            result = preservation(args.config, args.recording, verify=args.action == 'verify')
        print(json.dumps(result, ensure_ascii=True), flush=True)
        return 0
    except urllib.error.HTTPError as error:
        allowed = {'VALIDATION_BUSY', 'SESSION_REQUIRED', 'CSRF_INVALID', 'ORIGIN_REJECTED',
                   'HOST_REJECTED', 'CONTENT_TYPE_INVALID', 'WORKER_TIMEOUT', 'WORKER_FAILED'}
        try:
            code = json.loads(error.read(4096)).get('code')
        except Exception:
            code = None
        print(json.dumps({'status': code if code in allowed else 'LOCAL_HTTP_REJECTED',
                          'http_status': error.code}), flush=True)
        return 1
    except (socket.timeout, TimeoutError):
        print('{"status":"LOCAL_HTTP_TIMEOUT"}', flush=True)
        return 1
    except Exception:
        print('{"status":"LOCAL_MAINTENANCE_FAILED"}', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
