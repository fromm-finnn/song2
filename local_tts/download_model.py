"""Download only the approved Base snapshot; no app imports or credentials."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_ID = 'Qwen/Qwen3-TTS-12Hz-0.6B-Base'
REVISION = '5d83992436eae1d760afd27aff78a71d676296fc'
MODEL_DIR = ROOT / 'models' / MODEL_ID.split('/')[-1]


def main():
    os.environ['HF_HOME'] = str(ROOT / 'cache' / 'huggingface')
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '300'
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(MODEL_ID, revision=REVISION, files_metadata=True, token=False)
    snapshot_download(MODEL_ID, revision=REVISION, local_dir=MODEL_DIR,
                      token=False, max_workers=2)
    files = []
    for entry in info.siblings:
        path = MODEL_DIR / entry.rfilename
        if not path.is_file() or path.stat().st_size != entry.size:
            raise RuntimeError(f'Missing or incorrect size: {entry.rfilename}')
        with path.open('rb') as file:
            digest = hashlib.file_digest(file, 'sha256').hexdigest()
        expected = entry.lfs.sha256 if entry.lfs else None
        if expected and digest != expected:
            raise RuntimeError(f'Hash mismatch: {entry.rfilename}')
        files.append({'name': entry.rfilename, 'bytes': entry.size, 'sha256': digest,
                      'matches_remote_lfs_sha256': digest == expected if expected else None})
    record = {'model': MODEL_ID, 'revision': info.sha, 'files': files,
              'total_bytes': sum(f['bytes'] for f in files)}
    (MODEL_DIR / 'download_manifest.json').write_text(
        json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps({'model': MODEL_ID, 'revision': info.sha,
                      'verified_files': len(files), 'total_bytes': record['total_bytes']}))


if __name__ == '__main__':
    main()
