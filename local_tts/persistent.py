"""Private, bounded RAM-only prompt cache, CUDA-only inference. No app imports."""
from collections import OrderedDict
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
import gc
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import secrets
import sys
import threading
import time

from .smoke_test import MODEL_ID, REVISION, ROOT, memory, setup_environment, timed_cuda

PROJECT = ROOT.parent.resolve()
MAX_AUDIO_BYTES = 20 * 1024 * 1024
LANGUAGES = {'Korean', 'English', 'Chinese', 'Japanese', 'German', 'French',
             'Russian', 'Portuguese', 'Spanish', 'Italian'}
# Exact existing generate_voice_clone kwargs after qwen-tts 0.1.1's merge:
# pinned public Base generation_config.json defaults + the existing 512/True
# overrides, and generate_voice_clone's non_streaming_mode=False default.
# These are generation kwargs, not reference data, language, text or RNG seed.
GENERATION_OPTIONS = {
    'max_new_tokens': 512, 'do_sample': True,
    'top_k': 50, 'top_p': 1.0, 'temperature': 0.9, 'repetition_penalty': 1.05,
    'subtalker_dosample': True, 'subtalker_top_k': 50, 'subtalker_top_p': 1.0,
    'subtalker_temperature': 0.9, 'non_streaming_mode': False,
}


class PrivateError(Exception):
    """Only a fixed code may escape the private processing boundary."""
    def __init__(self, code):
        self.code = code
        super().__init__(code)


@contextmanager
def quiet_libraries():
    """Suppress Python AND native fd 1/2 diagnostics, which can contain input data.

    Process-global redirection: worker is single-job/thread, not a web server.
    No diagnostic copy is saved to disk. This is not an OS security sandbox.
    """
    with open(os.devnull, 'w') as sink:
        sys.stdout.flush()
        sys.stderr.flush()
        saved = [os.dup(1), os.dup(2)]
        try:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            with redirect_stdout(sink), redirect_stderr(sink):
                yield
        finally:
            for fd, original in zip((1, 2), saved):
                os.dup2(original, fd)
                os.close(original)


def block_network():
    """Deny Python network operations for the lifetime of this worker only."""
    def audit(event, args):
        if event in {'socket.connect', 'socket.connect_ex', 'socket.sendto', 'socket.getaddrinfo'}:
            raise PrivateError('NETWORK_DISABLED')
    sys.addaudithook(audit)
    setup_environment()


def local_path(value, base):
    if not isinstance(value, str) or not value.strip() or '://' in value or value.startswith(('\\\\', '//')):
        raise PrivateError('LOCAL_PATH_REQUIRED')
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


@dataclass(frozen=True, repr=False)
class Reference:
    audio: Path = field(repr=False)
    transcript: str = field(repr=False)
    consent: dict = field(repr=False)
    synthetic: bool = False

    def validate(self):
        needed = ('speaker_permission', 'rights_holder_permission', 'voice_cloning_allowed',
                  'local_processing_allowed', 'reviewed_by_user')
        if not isinstance(self.consent, dict) or any(self.consent.get(key) is not True for key in needed):
            raise PrivateError('CONSENT_REQUIRED')
        if self.consent.get('scope') != 'local_research' or not self.consent.get('evidence_note', '').strip():
            raise PrivateError('CONSENT_SCOPE_REQUIRED')
        if not isinstance(self.transcript, str) or not 1 <= len(self.transcript.strip()) <= 2000:
            raise PrivateError('REFERENCE_TRANSCRIPT_REQUIRED')
        if not self.synthetic and self.audio.resolve().is_relative_to(PROJECT):
            raise PrivateError('PRIVATE_FILES_OUTSIDE_PROJECT_REQUIRED')


@dataclass(repr=False)
class SessionConfig:
    reference: Reference
    output_root: Path
    targets: list
    language: str = 'Korean'
    seed: int = 20261205
    repeats: int = 3


def load_config(path):
    """User operates this locally. Never call this on their private file via agent tools."""
    try:
        path = local_path(str(path), Path.cwd())
        if path.is_relative_to(PROJECT):
            raise PrivateError('PRIVATE_FILES_OUTSIDE_PROJECT_REQUIRED')
        if path.stat().st_size > 128 * 1024:
            raise PrivateError('CONFIG_INVALID')
        raw = json.loads(path.read_text(encoding='utf-8-sig'))
        ref = Reference(local_path(raw['reference_audio_path'], path.parent),
                        raw['reference_transcript'], raw['consent'])
        ref.validate()  # Consent BEFORE touching the reference file.
        output = local_path(raw['output_path'], path.parent)
        if output.is_relative_to(PROJECT):
            raise PrivateError('PRIVATE_FILES_OUTSIDE_PROJECT_REQUIRED')
        targets, language = raw['target_texts'], raw.get('language', 'Korean')
        if not isinstance(targets, list) or not 1 <= len(targets) <= 20:
            raise PrivateError('CONFIG_INVALID')
        for target in targets:
            validate_target(target, language)
        seed, repeats = raw.get('seed', 20261205), raw.get('benchmark_repeats', 3)
        if type(seed) is not int or not 0 <= seed < 2**32 or type(repeats) is not int or not 2 <= repeats <= 10:
            raise PrivateError('CONFIG_INVALID')
        return SessionConfig(ref, output, targets, language, seed, repeats)
    except PrivateError:
        raise
    except Exception:
        raise PrivateError('CONFIG_INVALID') from None


def synthetic_config():
    """Only the already reviewed, non-personal fixture; no new download/synthesis."""
    manifest = ROOT / 'references' / 'synthetic_ko.json'
    from .smoke_test import validate_reference
    record, audio = validate_reference(manifest)
    consent = dict.fromkeys(('speaker_permission', 'rights_holder_permission', 'voice_cloning_allowed',
                             'local_processing_allowed', 'reviewed_by_user'), True)
    consent.update(scope='local_research', evidence_note=record['permission_basis'])
    return SessionConfig(Reference(audio, record['transcript'], consent, True),
                         ROOT / 'outputs' / 'persistent', ['안녕, 오늘 하루는 어떻게 보냈어?'])


def validate_target(text, language):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 2000:
        raise PrivateError('TARGET_INVALID')
    if any(ord(char) < 32 and char not in '\n\t' for char in text):
        raise PrivateError('TARGET_INVALID')
    if language not in LANGUAGES:
        raise PrivateError('LANGUAGE_INVALID')


class TorchBackend:
    def __init__(self):
        import importlib.metadata as metadata
        import numpy as np
        import soundfile as sf
        import torch
        from qwen_tts import Qwen3TTSModel
        expected = {'torch': '2.8.0+cu128', 'torchaudio': '2.8.0+cu128', 'qwen-tts': '0.1.1',
                    'transformers': '4.57.3', 'accelerate': '1.12.0'}
        if any(metadata.version(name) != version for name, version in expected.items()):
            raise PrivateError('ENVIRONMENT_VERSION_CHANGED')
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise PrivateError('CUDA_BF16_REQUIRED')
        self.torch, self.np, self.sf, self.model_type = torch, np, sf, Qwen3TTSModel
        self.model = None
        self.runtime = {'model': MODEL_ID, 'revision': REVISION, 'packages': expected,
                        'gpu': torch.cuda.get_device_name(0), 'cuda_build': torch.version.cuda,
                        'dtype': 'bfloat16', 'attention_backend': 'sdpa'}

    def load(self):
        directory = ROOT / 'models' / MODEL_ID.split('/')[-1]
        manifest = json.loads((directory / 'download_manifest.json').read_text(encoding='utf-8'))
        if manifest['model'] != MODEL_ID or manifest['revision'] != REVISION:
            raise PrivateError('MODEL_SNAPSHOT_INVALID')
        self.model = self.model_type.from_pretrained(str(directory), device_map='cuda:0',
            dtype=self.torch.bfloat16, attn_implementation='sdpa', local_files_only=True)
        if {str(p.device) for p in self.model.model.parameters()} != {'cuda:0'}:
            raise PrivateError('MODEL_DEVICE_INVALID')
        implementations = {getattr(module.config, '_attn_implementation', None)
                           for module in self.model.model.modules() if hasattr(module, 'config')}
        if implementations - {None, 'sdpa'} or 'sdpa' not in implementations:
            raise PrivateError('ATTENTION_BACKEND_INVALID')

    def timed(self, action):
        return timed_cuda(self.torch, action)

    def prompt(self, data, transcript):
        with self.sf.SoundFile(io.BytesIO(data)) as audio:
            if audio.channels != 1 or not 8000 <= audio.samplerate <= 96000 or not 1 <= len(audio) / audio.samplerate <= 30:
                raise PrivateError('REFERENCE_FORMAT_INVALID')
            samples, sr = audio.read(dtype='float32'), audio.samplerate
        if not self.np.isfinite(samples).all() or self.np.max(self.np.abs(samples)) == 0:
            raise PrivateError('REFERENCE_FORMAT_INVALID')
        with self.torch.inference_mode():
            prompt = self.model.create_voice_clone_prompt(ref_audio=(samples, sr),
                ref_text=transcript, x_vector_only_mode=False)
        return prompt

    def synthesize(self, prompt, text, language, seed):
        self.torch.manual_seed(seed)
        self.torch.cuda.manual_seed_all(seed)
        with self.torch.inference_mode():
            waves, sr = self.model.generate_voice_clone(text=text, language=language,
                voice_clone_prompt=prompt, **GENERATION_OPTIONS)
        samples = self.np.asarray(waves[0])
        if samples.ndim != 1 or not samples.size or not self.np.isfinite(samples).all() or self.np.max(self.np.abs(samples)) == 0:
            raise PrivateError('GENERATED_AUDIO_INVALID')
        return samples, sr

    def save_wav(self, output, samples, sr):
        with output.open('xb') as file:  # Never overwrite a previous sample.
            self.sf.write(file, samples, sr, format='WAV', subtype='PCM_16')
        info = self.sf.info(output)
        if info.frames != len(samples) or info.samplerate != sr:
            raise PrivateError('GENERATED_AUDIO_INVALID')

    def steady_memory(self):
        # Observation must not trigger process-wide GC on every warm request.
        # Owners are released explicitly at eviction/clear/unload/failure.
        self.torch.cuda.synchronize()
        return memory(self.torch)

    def collect(self):
        gc.collect()
        self.torch.cuda.synchronize()
        self.torch.cuda.empty_cache()

    def close(self):
        self.model = None
        self.collect()


class PersistentSession:
    """One loaded model + 1..4 private LRU prompts; default 1. No serialization.

    _prompt/_key alias the most recently used entry for existing callers.
    Cache size/capacity are current; evictions count capacity removals over the
    session object's lifetime (clear/close/failure do not count as evictions).
    """
    def __init__(self, backend_factory=TorchBackend, prompt_cache_capacity=1):
        if type(prompt_cache_capacity) is not int or not 1 <= prompt_cache_capacity <= 4:
            raise PrivateError('PROMPT_CACHE_CAPACITY_INVALID')
        self._factory, self._backend = backend_factory, None
        self._prompt_cache_capacity = prompt_cache_capacity
        self._prompts = OrderedDict()  # Private HMAC -> prompt; RAM only, never reported.
        self._prompt, self._key = None, None
        self._secret = secrets.token_bytes(32)  # Cache key never leaves this process.
        self._lock = threading.Lock()
        self._ready = False
        self.loads = self.builds = self.requests = 0
        self.preloads = 0
        self._prompt_cache_evictions = 0

    def _read_reference(self, reference):
        reference.validate()
        try:
            with reference.audio.open('rb') as file:
                data = file.read(MAX_AUDIO_BYTES + 1)
        except Exception:
            raise PrivateError('REFERENCE_READ_FAILED') from None
        if not 0 < len(data) <= MAX_AUDIO_BYTES:
            raise PrivateError('REFERENCE_SIZE_INVALID')
        return data

    def _digest(self, reference, data):
        payload = len(data).to_bytes(8, 'big') + data + reference.transcript.encode('utf-8')
        return hmac.new(self._secret, payload, hashlib.sha256).digest()

    def reference_stamp(self, reference):
        """Private in-process comparison only. Never log or serialize this value."""
        with self._lock:
            return self._digest(reference, self._read_reference(reference))

    def _clear_prompt(self, collect=True):
        self._prompt, self._key = None, None
        self._prompts.clear()  # Drop ALL tensor owners before collecting GPU memory.
        if collect and self._backend:
            self._backend.collect()

    def clear_prompt(self):
        with self._lock, quiet_libraries():
            self._clear_prompt()
            return self._backend.steady_memory() if self._backend else None

    def close(self):
        with self._lock, quiet_libraries():
            self._clear_prompt(collect=False)
            if self._backend:
                self._backend.close()
                result = self._backend.steady_memory()
                self._backend = None
                self._ready = False
                self._secret = secrets.token_bytes(32)
                return result
            return None

    def _prepare(self, reference):
        """The sole official model/prompt path for preload and synthesis."""
        validation_started = time.perf_counter()
        data = self._read_reference(reference)
        digest = self._digest(reference, data)
        validation_seconds = time.perf_counter() - validation_started
        lookup_started = time.perf_counter()
        cache_hit = digest in self._prompts
        lookup_seconds = time.perf_counter() - lookup_started
        backend_seconds = 0.0
        if self._backend is None:
            backend_started = time.perf_counter()
            self._backend = self._factory()
            backend_seconds = time.perf_counter() - backend_started
        if not self._ready:
            _, model_measure = self._backend.timed(self._backend.load)
            self._ready = True
            self.loads += 1
        else:
            model_measure = None
        prompt_measure = None
        cleanup_seconds = 0.0
        if cache_hit:
            self._prompts.move_to_end(digest)
            self._prompt, self._key = self._prompts[digest], digest
        else:
            self._prompt, self._key = None, None
            if len(self._prompts) >= self._prompt_cache_capacity:
                self._prompts.popitem(last=False)  # No lingering local tensor reference.
                self._prompt_cache_evictions += 1
                cleanup_started = time.perf_counter()
                self._backend.collect()  # Release evicted tensors BEFORE building a new prompt.
                cleanup_seconds = time.perf_counter() - cleanup_started
            self._prompt, prompt_measure = self._backend.timed(lambda:
                self._backend.prompt(data, reference.transcript))
            self._key = digest
            self._prompts[digest] = self._prompt
            self.builds += 1
        del data
        return digest, {'cache_hit': cache_hit,
                'model_load_s': model_measure['seconds'] if model_measure else 0.0,
                'prompt_build_s': prompt_measure['seconds'] if prompt_measure else 0.0,
                'backend_initialization_s': backend_seconds,
                'reference_validation_s': validation_seconds,
                'prompt_cache_lookup_s': lookup_seconds,
                'cache_cleanup_s': cleanup_seconds,
                'model_memory': model_measure, 'prompt_memory': prompt_measure}

    def _recheck_reference(self, reference, digest):
        started = time.perf_counter()
        if not hmac.compare_digest(digest, self._digest(reference, self._read_reference(reference))):
            raise PrivateError('REFERENCE_CHANGED')
        return time.perf_counter() - started

    def _cache_metrics(self):
        return {'request_index': self.requests, 'preload_count': self.preloads,
                'prompt_cache_size': len(self._prompts),
                'prompt_cache_capacity': self._prompt_cache_capacity,
                'prompt_cache_evictions': self._prompt_cache_evictions,
                'model_load_count': self.loads, 'prompt_build_count': self.builds}

    def _preload(self, reference):
        started = time.perf_counter()
        digest, metrics = self._prepare(reference)
        snapshot_started = time.perf_counter()
        steady = self._backend.steady_memory()
        metrics['memory_snapshot_s'] = time.perf_counter() - snapshot_started
        metrics['reference_recheck_s'] = self._recheck_reference(reference, digest)
        self.preloads += 1
        return {**metrics, **self._cache_metrics(),
                'synthesis_s': 0.0, 'wav_save_s': 0.0, 'audio_duration_s': 0.0,
                'frames': 0, 'sample_rate': 0, 'rtf': 0.0,
                'initial_memory': steady, 'steady_memory': steady,
                'request_total_s': time.perf_counter() - started,
                'runtime': self._backend.runtime, 'quality': None,
                'listening_verified': None}

    def _generate(self, reference, text, language, output, seed):
        started = time.perf_counter()
        reference.validate()  # Consent BEFORE touching reference files.
        validate_target(text, language)
        if not reference.synthetic and output.resolve().is_relative_to(PROJECT):
            raise PrivateError('PRIVATE_FILES_OUTSIDE_PROJECT_REQUIRED')
        digest, metrics = self._prepare(reference)
        snapshot_started = time.perf_counter()
        initial_memory = self._backend.steady_memory()
        snapshot_seconds = time.perf_counter() - snapshot_started
        (samples, sr), measure = self._backend.timed(lambda:
            self._backend.synthesize(self._prompt, text, language, seed))
        duration, frames = len(samples) / sr, len(samples)
        save_started = time.perf_counter()
        self._backend.save_wav(output, samples, sr)
        save_seconds = time.perf_counter() - save_started
        del samples
        snapshot_started = time.perf_counter()
        steady = self._backend.steady_memory()
        metrics['memory_snapshot_s'] = snapshot_seconds + time.perf_counter() - snapshot_started
        metrics['reference_recheck_s'] = self._recheck_reference(reference, digest)
        self.requests += 1
        return {**metrics, **self._cache_metrics(),
                'synthesis_s': measure['seconds'], 'audio_duration_s': duration,
                'rtf': measure['seconds'] / duration, 'sample_rate': sr, 'frames': frames,
                'wav_save_s': save_seconds, 'request_total_s': time.perf_counter() - started,
                'initial_memory': initial_memory, 'synthesis_memory': measure['after'],
                'steady_memory': steady, 'runtime': self._backend.runtime,
                'seed': seed, 'generation_options': GENERATION_OPTIONS.copy(), 'quality': None,
                'listening_verified': None}

    def _run(self, action):
        with self._lock, quiet_libraries():
            try:
                return action()
            except Exception as error:
                try:
                    self._clear_prompt()  # Fail closed, including revoked consent and changed input.
                except Exception:
                    self._prompt, self._key = None, None
                    self._prompts.clear()
                if isinstance(error, PrivateError):
                    raise PrivateError(error.code) from None
                code = 'INFERENCE_FAILED'
                torch = getattr(self._backend, 'torch', None)
                if torch and isinstance(error, torch.cuda.OutOfMemoryError):
                    code = 'CUDA_OOM'
                # Model runtime failures invalidate the model; no retry or CPU fallback.
                if self._backend:
                    try:
                        self._backend.close()
                    except Exception:
                        pass
                    self._backend = None
                self._ready = False
                # Do NOT serialize an exception/traceback; either can include private inputs.
                raise PrivateError(code) from None

    def preload(self, reference):
        """Explicitly load the existing model + approved prompt; never synthesize/save.

        Revalidate consent and reference bytes even on cache hits. This prepares
        model/prompt only; it does not claim warmed synthesis kernels or quality.
        """
        return self._run(lambda: self._preload(reference))

    def generate(self, reference, text, language, output, seed=20261205):
        return self._run(lambda: self._generate(reference, text, language, output, seed))
