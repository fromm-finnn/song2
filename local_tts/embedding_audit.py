"""Local Qwen speaker-encoder diagnostics, not independent identity validation.

Uses already installed weights. Raw embeddings exist only in this process RAM.
All media/transcripts/hashes remain local; stdout contains numeric aggregates.
Does not approve, reject or synthesize any voice. This is not calibrated Korean
speaker verification or a measure of emotion/naturalness.
"""
import argparse
import math
from pathlib import Path
import time


def cosine(first, second):
    if not first or len(first) != len(second) or any(not math.isfinite(x) for x in [*first, *second]):
        raise ValueError('EMBEDDING_INVALID')
    norm_a = math.sqrt(sum(x * x for x in first))
    norm_b = math.sqrt(sum(x * x for x in second))
    if norm_a == 0 or norm_b == 0:
        raise ValueError('EMBEDDING_INVALID')
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(first, second)) / (norm_a * norm_b)))


def embedding(backend, path):
    import librosa
    samples, rate = backend.sf.read(path, dtype='float32', always_2d=False)
    if (samples.ndim != 1 or not 1 <= len(samples) / rate <= 30
            or not backend.np.isfinite(samples).all()):
        raise ValueError('EMBEDDING_AUDIO_INVALID')
    if rate != 24000:
        samples = librosa.resample(y=samples, orig_sr=rate, target_sr=24000)
    with backend.torch.inference_mode():
        vector = backend.model.model.extract_speaker_embedding(audio=samples, sr=24000)
    return vector.detach().float().cpu().tolist()


def audit(config_path, recording_id, include_generated=False):
    from local_tts.persistent import TorchBackend, MODEL_ID, REVISION
    from voiceprep import pipeline as p
    from voiceprep.common import digest, identifier, inside, read_json, require, write_json
    from voiceprep.validation_store import ValidationStore
    store = ValidationStore(config_path, recording_id)
    config = store.config()
    choice = store.selected()
    require(choice is not None, 'HUMAN_SELECTED_REFERENCE_REQUIRED')
    fixed = store.reference(choice['candidate_id'])
    entries = p.candidates(config, recording_id)
    backend = TorchBackend()
    try:
        _, loading = backend.timed(backend.load)
        started = time.perf_counter()
        reference = embedding(backend, fixed['reference_audio'])
        candidate_scores = []
        for item in entries:
            before = digest(item['_audio'])
            vector = embedding(backend, item['_audio'])
            require(digest(item['_audio']) == before == item['audio_sha256'], 'CANDIDATE_CHANGED')
            candidate_scores.append({'candidate_id': item['candidate_id'], 'audio_sha256': before,
                                     'cosine_to_default': cosine(reference, vector)})
        generated = []
        if include_generated:
            from local_tts.integration_worker import SCHEMA, paths
            folder = config['_workspace'] / 'metadata/local_jobs'
            for path in sorted(folder.glob('*.private.json')):
                job_id = identifier(path.name.split('.')[0])
                job = read_json(path)
                if (job.get('schema') != SCHEMA or job.get('recording_id') != recording_id
                        or job.get('status') != 'completed' or job.get('action') != 'synthesize'):
                    continue
                selected = job['selected']
                current = store.reference(selected['candidate_id'], selected['approval_binding'])
                _, _, wav = paths(config['_workspace'], job_id)
                require(digest(wav) == job['generated_audio_sha'], 'GENERATED_AUDIO_CHANGED')
                own_reference = embedding(backend, current['reference_audio'])
                output = embedding(backend, wav)
                generated.append({'job_id': job_id, 'generated_audio_sha': digest(wav),
                    'reference_id': current['reference_id'],
                    'cosine_to_selected_reference': cosine(own_reference, output),
                    'cosine_to_fixed_default': cosine(reference, output)})
        require(store.reference(choice['candidate_id']) == fixed and store.selected() == choice,
                'REFERENCE_CHANGED')
        backend.torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        data = {'schema': 'songi-speaker-audit-v1', 'recording_id': recording_id,
            'default_candidate_id': choice['candidate_id'],
            'default_approval_binding': fixed['approval_binding'], 'model': MODEL_ID, 'revision': REVISION,
            'method': 'Qwen3TTS built-in speaker encoder cosine; self-model diagnostic only',
            'metric_independent': False, 'korean_calibrated': False, 'identity_verified': False,
            'entries': candidate_scores, 'generated': generated,
            'model_loading_s': loading['seconds'], 'embedding_analysis_s': elapsed}
        write_json(store.root() / 'speaker_audit.private.json', data)
        if include_generated:
            by_job = {item['job_id']: item for item in generated}
            # Only this new experiment schema is augmented, not older review data.
            root = config['_workspace'] / 'processed/local_evaluation'
            for path in root.glob('*/results.private.json'):
                report = read_json(path)
                if report.get('schema') != 'songi-local-reference-experiment-v1':
                    continue
                for row in report.get('rows', []):
                    wav = inside(Path(row['wav']), config['_workspace'])
                    measured = by_job.get(wav.stem)
                    if measured and digest(wav) == measured['generated_audio_sha']:
                        row['speaker_encoder_diagnostic'] = measured['cosine_to_selected_reference']
                        row['diagnostic_independent'] = False
                write_json(path, report)
        scores = [item['cosine_to_default'] for item in candidate_scores]
        synthesized = [item['cosine_to_selected_reference'] for item in generated]
        return {'status': 'AUDIT_COMPLETE', 'candidates_measured': len(scores),
                'candidate_cosine_min': min(scores) if scores else None,
                'candidate_cosine_max': max(scores) if scores else None,
                'generated_measured': len(synthesized),
                'generated_cosine_min': min(synthesized) if synthesized else None,
                'generated_cosine_max': max(synthesized) if synthesized else None,
                'independent_metric': False, 'identity_verified': False,
                'model_loading_s': loading['seconds'], 'embedding_analysis_s': elapsed}
    finally:
        backend.close()


def main(argv=None):
    import json
    from local_tts.persistent import block_network, quiet_libraries
    from voiceprep.common import offline
    result = {'status': 'SPEAKER_AUDIT_FAILED'}
    try:
        class Parser(argparse.ArgumentParser):
            def error(self, message):
                raise ValueError()
        parser = Parser(add_help=False)
        parser.add_argument('--config', type=Path, required=True)
        parser.add_argument('--recording', required=True)
        parser.add_argument('--generated', action='store_true')
        args = parser.parse_args(argv)
        block_network()
        offline()
        with quiet_libraries():
            result = audit(args.config, args.recording, args.generated)
    except Exception:
        pass
    print(json.dumps(result, ensure_ascii=True), flush=True)
    return 0 if result['status'] == 'AUDIT_COMPLETE' else 1


if __name__ == '__main__':
    raise SystemExit(main())
