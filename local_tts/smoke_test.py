"""Offline CUDA-only Korean Base-model feasibility. Never imports the SONGI app."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parent
MODEL_ID = 'Qwen/Qwen3-TTS-12Hz-0.6B-Base'
REVISION = '5d83992436eae1d760afd27aff78a71d676296fc'
TEXTS = ['안녕, 오늘 하루는 어떻게 보냈어?', '정말? 너무 잘됐다! 축하해.']


def setup_environment():
    for name, value in {
        'HF_HOME': str(ROOT / 'cache' / 'huggingface'),
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'HF_HUB_DISABLE_TELEMETRY': '1', 'GRADIO_ANALYTICS_ENABLED': 'False',
        'NUMBA_CACHE_DIR': str(ROOT / 'cache' / 'numba'),
    }.items():
        os.environ[name] = value


def gpu_snapshot():
    try:
        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        result = subprocess.run([
            'nvidia-smi', '--query-gpu=index,name,driver_version,memory.total,memory.used,memory.free',
            '--format=csv,noheader,nounits'], capture_output=True, text=True,
            timeout=5, check=True, creationflags=flags)
        fields = result.stdout.splitlines()[0].split(', ')
        return dict(zip(['index', 'name', 'driver', 'total_mib', 'used_mib', 'free_mib'], fields))
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


class GPUSampler:
    """Sample total device memory, not process memory; may miss short-lived peaks."""
    def __init__(self):
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop.is_set():
            value = gpu_snapshot()
            if value:
                self.samples.append({'elapsed_s': time.perf_counter() - self.started, **value})
            self.stop.wait(0.25)

    def __enter__(self):
        self.started = time.perf_counter()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=6)


def memory(torch):
    mib = 1024 ** 2
    return {
        'allocated_mib': torch.cuda.memory_allocated() / mib,
        'reserved_mib': torch.cuda.memory_reserved() / mib,
        'peak_allocated_mib': torch.cuda.max_memory_allocated() / mib,
        'peak_reserved_mib': torch.cuda.max_memory_reserved() / mib,
    }


def timed_cuda(torch, action):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = memory(torch)
    started = time.perf_counter()
    result = action()
    torch.cuda.synchronize()
    return result, {'seconds': time.perf_counter() - started, 'initial': initial,
                    'after': memory(torch)}


def validate_reference(manifest):
    record = json.loads(manifest.read_text(encoding='utf-8'))
    if record.get('permission_verified') is not True or record.get('voice_cloning_allowed') is not True:
        raise ValueError('Reference needs verified cloning permission')
    if record.get('kind') != 'synthetic_formant' or record.get('human_voice') is not False:
        raise ValueError('This phase accepts only the reviewed synthetic formant reference')
    if not record.get('permission_sources') or not record.get('permission_basis'):
        raise ValueError('Missing reference permission evidence')
    path = (manifest.parent / record['audio']).resolve()
    if not path.is_relative_to(manifest.parent.resolve()):
        raise ValueError('Reference must stay inside manifest directory')
    if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
        raise ValueError('Reference SHA-256 mismatch')
    if not record.get('transcript', '').strip():
        raise ValueError('Exact reference transcript required; ASR is not used')
    return record, path


def save_report(directory, report):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'metrics.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    if report['inferences']:
        fields = ['index', 'condition', 'text', 'synthesis_s', 'wav_save_s', 'audio_duration_s',
                  'sample_rate', 'frames', 'rtf_synthesis', 'peak_allocated_mib',
                  'peak_reserved_mib', 'wav']
        with (directory / 'metrics.csv').open('w', newline='', encoding='utf-8-sig') as file:
            writer = csv.DictWriter(file, fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(report['inferences'])


def main(argv=None):
    process_start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', action='store_true', help='CUDA math only; no model or audio')
    parser.add_argument('--load-only', action='store_true', help='Load the approved model; no cloning')
    parser.add_argument('--reference', type=Path, default=ROOT / 'references' / 'synthetic_ko.json')
    parser.add_argument('--seed', type=int, default=20261205)
    args = parser.parse_args(argv)
    setup_environment()
    directory = ROOT / 'outputs' / (datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
    report = {
        'timestamp': datetime.now(timezone.utc).isoformat(), 'status': 'started',
        'model': MODEL_ID, 'revision': REVISION, 'device': 'cuda:0', 'dtype': 'bfloat16',
        'attention_requested': 'sdpa', 'python': sys.version, 'platform': platform.platform(),
        'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()},
        'gpu_before': gpu_snapshot(), 'inferences': [], 'model_load': None,
        'reference_conditioning': None, 'quality': None, 'korean_listening_verified': None,
        'timing_definition': 'CUDA synchronized wall times. Model load excludes imports and download. '
                             'Reference prompt is timed separately then reused. Synthesis includes '
                             'codec decoding and waveform return; excludes reference construction and WAV IO. '
                             'First includes lazy kernels; no hidden warmup generation. RTF=synthesis/audio duration. '
                             'Cold process is not an OS cold filesystem cache measurement.',
    }
    phase = 'imports'
    try:
        import numpy as np
        import torch
        report['torch_cuda_build'] = torch.version.cuda
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; CPU fallback is forbidden')
        report['gpu_name'] = torch.cuda.get_device_name(0)
        report['compute_capability'] = torch.cuda.get_device_capability(0)
        report['bf16_supported'] = torch.cuda.is_bf16_supported()
        if not report['bf16_supported']:
            raise RuntimeError('BF16 unsupported; change dtype only through an explicit reviewed experiment')
        phase = 'cuda_probe'
        with torch.inference_mode():
            query = torch.randn(1, 2, 16, 64, device='cuda:0', dtype=torch.bfloat16)
            result = torch.nn.functional.scaled_dot_product_attention(query, query, query)
            torch.cuda.synchronize()
            if result.device.type != 'cuda' or not torch.isfinite(result).all().item():
                raise RuntimeError('CUDA SDPA test failed')
            report['cuda_probe'] = {'device': str(result.device), 'dtype': str(result.dtype), 'finite': True}
            del query, result
        torch.cuda.empty_cache()
        if args.probe:
            report['status'] = 'cuda_probe_passed'
            return 0
        phase = 'reference_validation'
        if not args.load_only:
            reference, audio_path = validate_reference(args.reference.resolve())
            import soundfile as sf
            ref_wav, ref_sr = sf.read(audio_path, dtype='float32')
            if ref_wav.ndim != 1 or not ref_wav.size or not np.isfinite(ref_wav).all() or np.max(np.abs(ref_wav)) == 0:
                raise ValueError('Reference must be finite, nonempty, non-silent mono audio')
            report['reference'] = {'id': reference['reference_id'], 'sha256': reference['sha256'],
                                   'transcript': reference['transcript'], 'kind': reference['kind'],
                                   'sample_rate': ref_sr, 'duration_s': len(ref_wav) / ref_sr,
                                   'prompt_reused_for_warm': True}
        phase = 'model_import'
        from qwen_tts import Qwen3TTSModel
        model_dir = ROOT / 'models' / MODEL_ID.split('/')[-1]
        manifest = json.loads((model_dir / 'download_manifest.json').read_text(encoding='utf-8'))
        if manifest['model'] != MODEL_ID or manifest['revision'] != REVISION:
            raise ValueError('Unexpected model snapshot')
        phase = 'model_load'
        with GPUSampler() as sampler:
            model, report['model_load'] = timed_cuda(torch, lambda: Qwen3TTSModel.from_pretrained(
                str(model_dir), device_map='cuda:0', dtype=torch.bfloat16,
                attn_implementation='sdpa', local_files_only=True))
            devices = sorted({str(p.device) for p in model.model.parameters()})
            report['parameter_devices'] = devices
            if any(not device.startswith('cuda') for device in devices):
                raise RuntimeError('Model parameters not entirely on CUDA; no silent offload allowed')
            report['attention_actual'] = {
                name or 'root': getattr(module.config, '_attn_implementation', None)
                for name, module in model.model.named_modules()
                if hasattr(module, 'config') and getattr(module.config, '_attn_implementation', None)
            }
            if any(value != 'sdpa' for value in report['attention_actual'].values()):
                raise RuntimeError('Model did not retain requested SDPA backend')
            if args.load_only:
                report['status'] = 'model_loaded_cuda'
            else:
                with torch.inference_mode():
                    phase = 'reference_conditioning'
                    prompt, report['reference_conditioning'] = timed_cuda(torch, lambda:
                        model.create_voice_clone_prompt(ref_audio=(ref_wav, ref_sr),
                                                        ref_text=reference['transcript'],
                                                        x_vector_only_mode=False))
                    # Same first sentence twice separates lazy first-generation cost from warm.
                    for index, text in enumerate([TEXTS[0], TEXTS[0], TEXTS[1]]):
                        phase = f'inference_{index}'
                        seed = args.seed + index
                        torch.manual_seed(seed)
                        torch.cuda.manual_seed_all(seed)
                        output, measure = timed_cuda(torch, lambda: model.generate_voice_clone(
                            text=text, language='Korean', voice_clone_prompt=prompt,
                            max_new_tokens=512, do_sample=True))
                        wavs, sr = output
                        samples = np.asarray(wavs[0])
                        if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
                            raise ValueError('Invalid generated waveform')
                        if np.max(np.abs(samples)) == 0:
                            raise ValueError('Generated waveform is silent')
                        duration = len(samples) / sr
                        directory.mkdir(parents=True, exist_ok=True)
                        name = f'{index:02d}_{"first" if index == 0 else "warm"}.wav'
                        started = time.perf_counter()
                        sf.write(directory / name, samples, sr, subtype='PCM_16')
                        save_s = time.perf_counter() - started
                        wav_info = sf.info(directory / name)
                        if wav_info.frames != len(samples) or wav_info.samplerate != sr:
                            raise ValueError('Saved WAV header mismatch')
                        report['inferences'].append({
                            'index': index, 'condition': 'first' if index == 0 else 'warm',
                            'text': text, 'seed': seed, 'generation': {'max_new_tokens': 512, 'do_sample': True},
                            'synthesis_s': measure['seconds'], 'memory': measure,
                            'peak_allocated_mib': measure['after']['peak_allocated_mib'],
                            'peak_reserved_mib': measure['after']['peak_reserved_mib'],
                            'wav_save_s': save_s, 'audio_duration_s': duration,
                            'sample_rate': sr, 'frames': len(samples),
                            'rtf_synthesis': measure['seconds'] / duration, 'wav': name,
                            'peak_absolute_amplitude': float(np.max(np.abs(samples))),
                            'listening_verified': None,
                        })
                        if index == 0:
                            report['first_wav_elapsed_s'] = time.perf_counter() - process_start
                        save_report(directory, report)
                        print(json.dumps({'completed': index, 'synthesis_s': measure['seconds'],
                                          'duration_s': duration, 'wav': name}), flush=True)
                report['status'] = 'generated_wavs_cuda'
            report['gpu_samples'] = sampler.samples
        report['gpu_samples'] = sampler.samples
        report['sampled_global_peak_used_mib'] = max(
            (float(sample['used_mib']) for sample in sampler.samples), default=None)
        report['allocator_peak_across_stages_mib'] = max(
            [report['model_load']['after']['peak_allocated_mib']]
            + ([report['reference_conditioning']['after']['peak_allocated_mib']]
               if report['reference_conditioning'] else [])
            + [run['peak_allocated_mib'] for run in report['inferences']])
        return 0
    except Exception as error:
        report.update(status='failed', failure_phase=phase, error_type=type(error).__name__,
                      error=str(error), traceback=traceback.format_exc())
        try:
            report['memory_on_failure'] = memory(torch)
        except Exception:
            pass
        print(f'FAILED during {phase}: {type(error).__name__}: {error}', file=sys.stderr)
        return 1
    finally:
        report['process_elapsed_s'] = time.perf_counter() - process_start
        report['gpu_after'] = gpu_snapshot()
        save_report(directory, report)
        print(json.dumps({'status': report['status'], 'report': str(directory / 'metrics.json')},
                         ensure_ascii=True), flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
