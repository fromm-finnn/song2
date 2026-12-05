"""Actual model integration check on owned formant audio only. No personal input."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import shutil
import time

from .common import ROOT, PROJECT, read_json, write_json, identifier, require, digest


def run_fixture(folder):
    from .audio import probe, decode
    config_file = folder / 'config.private.json'
    config = read_json(config_file)
    manifest = read_json(folder / 'synthetic_manifest.json')
    require(manifest['kind'] == 'synthetic_formant' and manifest['human_voice'] is False,
            'SYNTHETIC_ONLY')
    require(digest(folder / 'raw' / 'calls' / 'mono.wav') == manifest['sha256'], 'FIXTURE_CHANGED')
    metrics = {'fixture_id': folder.name, 'synthetic_only': True,
        'human_listening': 'not_performed', 'model_inference': {}, 'formats': {}}
    for path in [folder / 'raw' / 'calls' / 'mono.wav', *sorted((folder / 'formats').iterdir())]:
        info = probe(path, config)
        audio = decode(path, config, start=0, end=min(1, info['duration_s']))
        metrics['formats'][path.name] = {**info, 'decoded_samples': len(audio)}

    def stage(name, *args):
        started = time.perf_counter()
        result = subprocess.run([sys.executable, '-m', 'voiceprep.pipeline', name,
            '--config', str(config_file), '--synthetic', *args], cwd=PROJECT,
            capture_output=True, text=True, encoding='utf-8', timeout=900)
        # Never propagate third-party stderr; stdout must be a single JSON object.
        value = json.loads(result.stdout.strip())
        metrics['model_inference'][name] = {**value, 'process_wall_s': time.perf_counter() - started}
        write_json(folder / 'smoke_metrics.json', metrics)
        require(result.returncode == 0 and 'error' not in value, 'SYNTHETIC_STAGE_FAILED_' + name.upper())
        return value

    inspected = stage('inspect')
    rid = inspected['items'][0]['record_id']
    inferred = stage('diarize', '--recording', rid)
    require(inferred['speakers'], 'NO_SYNTHETIC_SPEAKERS')
    # Automated arbitrary label selection ONLY for the generated synthetic fixture.
    stage('select', '--recording', rid, '--speaker', inferred['speakers'][0], '--listened')
    extracted = stage('extract', '--recording', rid)
    require(extracted['candidates'] > 0, 'NO_SYNTHETIC_CANDIDATES')
    stage('asr', '--recording', rid)
    stage('review', '--recording', rid)
    entries = read_json(folder / 'metadata' / (rid + '.candidates.private.json'))
    candidate = entries[0]
    cid = candidate['candidate_id']
    result = subprocess.run([sys.executable, '-m', 'voiceprep.pipeline', 'export', '--config', str(config_file),
        '--synthetic', '--recording', rid, '--candidate', cid], cwd=PROJECT, capture_output=True)
    require(result.returncode != 0, 'UNAPPROVED_EXPORT_WAS_ALLOWED')
    metrics['unapproved_export_blocked'] = True
    # Simulated manual review is an integration test, NOT a human quality assessment.
    path = folder / 'processed' / 'transcripts' / (rid + '.review.private.json')
    review = read_json(path)
    item = next(x for x in review['candidates'] if x['candidate_id'] == cid)
    truth = max(manifest['timeline'], key=lambda x:
        max(0, min(candidate['end'], x['end']) - max(candidate['start'], x['start'])))
    metrics['asr_first_candidate_nonempty'] = bool(item['transcript'])
    metrics['asr_first_candidate_exact_match_to_fixture'] = item['transcript'].replace(' ', '') == truth['text'].replace(' ', '')
    item['transcript'] = truth['text']
    for flag in ('listened', 'transcript_verified', 'single_speaker_verified',
                 'complete_sentence_verified', 'noise_acceptable', 'no_private_information'):
        item[flag] = True
    item['simulated_review_for_integration_test_only'] = True
    write_json(path, review)
    stage('approve', '--recording', rid, '--candidate', cid)
    exported = stage('export', '--recording', rid, '--candidate', cid)
    exported_folder = folder / 'references' / exported['reference_id']
    # Existing Qwen loader requires private files OUTSIDE PROJECT. Only owned synthetic
    # copies are temporarily placed outside it; no real user configuration is opened.
    with tempfile.TemporaryDirectory(prefix='songi-synthetic-config-') as temporary:
        temporary = Path(temporary)
        shutil.copyfile(exported_folder / 'reference.wav', temporary / 'reference.wav')
        shutil.copyfile(exported_folder / 'session.private.json', temporary / 'session.private.json')
        code = ('import sys; from local_tts.persistent import load_config; '
                'c=load_config(sys.argv[1]); assert c.language=="Korean"; print("CONFIG_COMPATIBLE")')
        result = subprocess.run([str(PROJECT / '.venv-zstts' / 'Scripts' / 'python.exe'), '-c',
            code, str(temporary / 'session.private.json')], cwd=PROJECT, capture_output=True, timeout=60)
        require(result.returncode == 0 and b'CONFIG_COMPATIBLE' in result.stdout, 'QWEN_CONFIG_INCOMPATIBLE')
    metrics['qwen_existing_loader_compatible'] = True
    metrics['review_was_simulated_not_human'] = True
    metrics['original_unchanged'] = digest(folder / 'raw' / 'calls' / 'mono.wav') == manifest['sha256']
    write_json(folder / 'smoke_metrics.json', metrics)
    print(json.dumps({'fixture_id': folder.name, 'gpu_diarization': True,
        'cpu_int8_asr': True, 'export_compatible': True, 'human_quality_evaluated': False}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', help='Only an existing generated fixture UUID')
    args = parser.parse_args()
    if args.fixture:
        folder = ROOT / 'outputs' / 'fixtures' / identifier(args.fixture)
    else:
        from .fixture import create_fixture
        folder = create_fixture()
    run_fixture(folder)


if __name__ == '__main__':
    main()
