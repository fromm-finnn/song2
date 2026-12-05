"""Download the two explicitly approved pinned snapshots. No private input accepted."""
import argparse
import os
import sys
from .common import ROOT, MODELS, quiet, write_json, digest, PrepError, require

SNAPSHOTS = {
    'diarization': ('pyannote/speaker-diarization-community-1',
        '3533c8cf8e369892e6b79ff1bf80f7b0286a54ee',
        ['config.yaml', 'embedding/pytorch_model.bin', 'segmentation/pytorch_model.bin',
         'plda/plda.npz', 'plda/xvec_transform.npz', 'README.md', 'embedding/README.md', 'plda/README.md']),
    'asr': ('Systran/faster-whisper-small', '536b0662742c02347bc0e980a01041f333bce120',
        ['config.json', 'model.bin', 'tokenizer.json', 'vocabulary.txt', 'README.md'])}


def download(kind):
    os.environ.update(HF_HOME=str(ROOT / 'cache' / 'hf'), HF_HUB_DISABLE_TELEMETRY='1',
        HF_HUB_DISABLE_PROGRESS_BARS='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
    from .auth import load_token, verify_access
    with quiet():
        from huggingface_hub import HfApi, hf_hub_download
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()
        token = load_token() if kind == 'diarization' else False
        if token:
            verify_access(token)
        repo, revision, names = SNAPSHOTS[kind]
        info = HfApi().model_info(repo, revision=revision, token=token, files_metadata=True)
        available = {item.rfilename: item for item in info.siblings}
        require(sum(available[name].size for name in names) < 600_000_000, 'DOWNLOAD_BUDGET_CHANGED')
        entries = []
        for name in names:
            path = hf_hub_download(repo, name, revision=revision, token=token,
                local_dir=MODELS / kind, cache_dir=ROOT / 'cache' / 'hf')
            from pathlib import Path
            path = Path(path)
            item = available[name]
            require(path.stat().st_size == item.size, 'MODEL_SIZE_MISMATCH')
            sha = digest(path)
            if item.lfs:
                require(sha == item.lfs.sha256, 'MODEL_HASH_MISMATCH')
            entries.append({'file': name, 'bytes': item.size, 'sha256': sha})
        del token
        write_json(MODELS / kind / 'verified.json', {'repo': repo, 'revision': revision, 'files': entries})
    print('DOWNLOAD_OK ' + kind + ' files=' + str(len(entries)), flush=True)


class SafeParser(argparse.ArgumentParser):
    def error(self, message):
        raise PrepError('ARGUMENT_INVALID')


def main():
    try:
        parser = SafeParser(description=__doc__)
        parser.add_argument('model', choices=['diarization', 'asr', 'all'])
        args = parser.parse_args()
        for kind in SNAPSHOTS if args.model == 'all' else [args.model]:
            download(kind)
        return 0
    except KeyboardInterrupt:
        print('DOWNLOAD_CANCELLED', flush=True)
    except Exception as error:
        # Never expose token-bearing requests, URLs, headers or exception objects.
        print('DOWNLOAD_FAILED ' + type(error).__name__, flush=True)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
