"""App-owned local TTS broker. No model imports or process-wide offline hooks.

Create ONE broker per app and share it across providers/sessions. Construction
is lazy: only an explicitly selected local provider dispatches generation, even
when the app's LLM is Mock. The parent never loads private configs/references.
"""
from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import threading
import time
import uuid

from .schemas import CharacterResponse
from .tts import AudioResult, TTSError, TTSMode
from voiceprep.common import PROJECT, local_path, require, write_json
from voiceprep.validation_bridge import PersistentBridge, valid_id
from local_tts.integration_worker import (GENERATION_OPTIONS, MODEL_ID, REVISION,
    SCHEMA, SEED, failure_code, paths, read_bounded, validate_job, validate_result)


class _IntegrationBridge(PersistentBridge):
    worker_module = 'local_tts.integration_worker'


@dataclass(frozen=True)
class LocalAudioResult(AudioResult):
    local: dict = field(default_factory=dict)

    @property
    def metadata(self):
        return self.local

    def to_dict(self):
        return asdict(self)


class LocalTTSBroker:
    def __init__(self, config_path: Path, recording_id: str, private_root: Path, *,
                 bridge_factory=None, timeout=900):
        try:
            require(valid_id(recording_id), 'RECORDING_ID_INVALID')
            # Only path metadata is inspected; never read config to infer root.
            self.config_path = local_path(os.fspath(config_path), PROJECT)
            require(not self.config_path.is_relative_to(PROJECT),
                    'PRIVATE_FILES_OUTSIDE_PROJECT_REQUIRED')
            self.private_root = local_path(os.fspath(private_root), PROJECT)
            paths(self.private_root, '0' * 32)
            self.recording_id = recording_id
            self._bridge = (bridge_factory or _IntegrationBridge)(self.config_path, recording_id)
            # Validate timeout before any spool write, without starting a worker.
            import math
            require(type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0,
                    'TIMEOUT_INVALID')
        except Exception as error:
            raise TTSError(failure_code(error), 'Local TTS configuration is invalid.') from None
        self.timeout = timeout
        self._lock = threading.Lock()
        self._closed = False

    @property
    def running(self):
        return self._bridge.running

    @property
    def busy(self):
        return self._lock.locked()

    def _enter(self):
        if not self._lock.acquire(blocking=False):
            raise TTSError('LOCAL_TTS_BUSY', 'Local TTS is busy. Wait for the current request.')
        if self._closed:
            self._lock.release()
            raise TTSError('LOCAL_TTS_CLOSED', 'Local TTS is closed.')

    def _job(self, action, **values):
        job = {'schema': SCHEMA, 'job_id': uuid.uuid4().hex, 'recording_id': self.recording_id,
               'status': 'queued', 'action': action, 'model': MODEL_ID, 'revision': REVISION,
               'language': 'Korean', 'seed': SEED,
               'generation_parameters': dict(GENERATION_OPTIONS), **values}
        validate_job(job, job['job_id'], self.recording_id)
        return job

    def _dispatch(self, job):
        job_path, result_path, output = paths(self.private_root, job['job_id'])
        write_json(job_path, job, exclusive=True)
        self._bridge.generate(job['job_id'], timeout=self.timeout)
        # NEVER load the .private.json job: it contains the private selection.
        result = validate_result(read_bounded(result_path), job)
        if job['action'] == 'synthesize':
            output = local_path(str(output), PROJECT)
            require(output.is_file() and 0 < output.stat().st_size <= 30 * 1024 * 1024, 'OUTPUT_INVALID')
        return result, output

    def build_bank(self):
        """Return numeric bank summary, including selected_ready=0/1.

        Readiness verifies the fixed default's current approval/consent in the
        child; it does not load the model or assert neutral emotion or quality.
        """
        self._enter()
        try:
            result, _ = self._dispatch(self._job('bank'))
            return result['summary']
        except Exception as error:
            raise TTSError(failure_code(error), 'Local reference bank preparation failed.') from None
        finally:
            self._lock.release()

    def synthesize(self, response: CharacterResponse, reference_mode='emotion',
                   tts_mode: TTSMode = 'proposed') -> LocalAudioResult:
        self._enter()
        started = time.perf_counter()
        try:
            require(tts_mode in ('baseline', 'proposed')
                    and reference_mode in ('fixed', 'emotion'), 'ARGUMENT_INVALID')
            mode = 'fixed' if tts_mode == 'baseline' else reference_mode
            job = self._job('synthesize', target_text=response.dialogue,
                emotion=response.emotion.value, intensity=response.intensity,
                voice_style=response.voice_style, reference_mode=mode)
            result, output = self._dispatch(job)
            return LocalAudioResult(str(output), tts_mode, 'qwen3-local', MODEL_ID,
                'same-approved-speaker', round((time.perf_counter() - started) * 1000, 2),
                None, simulated=False, local={'selection': result['selection'],
                    'metrics': result['metrics'], 'seed': SEED, 'revision': REVISION,
                    'generation_parameters': dict(GENERATION_OPTIONS)})
        except Exception as error:
            raise TTSError(failure_code(error), 'Local speech generation failed.') from None
        finally:
            self._lock.release()

    def preload(self, response: CharacterResponse, reference_mode='fixed') -> dict:
        """Explicitly prepare an approved reference/model/RAM prompt; no speech.

        Uses the worker's common selection fields and pinned settings, omitting
        target_text entirely. The child checks current consent before and after.
        Construction, backend selection and ordinary Gemini turns never call it.
        """
        self._enter()
        try:
            require(reference_mode in ('fixed', 'emotion'), 'ARGUMENT_INVALID')
            job = self._job('preload', emotion=response.emotion.value,
                intensity=response.intensity, voice_style=response.voice_style,
                reference_mode=reference_mode)
            result, _ = self._dispatch(job)
            return result
        except Exception as error:
            raise TTSError(failure_code(error), 'Local TTS preload failed.') from None
        finally:
            self._lock.release()

    def _control(self, action):
        self._enter()
        try:
            getattr(self._bridge, action)()
            if action == 'close':
                self._closed = True
        except Exception as error:
            raise TTSError(failure_code(error), 'Local TTS cleanup failed.') from None
        finally:
            self._lock.release()

    def clear_cache(self):
        self._control('clear_cache')

    def unload(self):
        self._control('unload')

    def close(self):
        if not self._closed:
            self._control('close')


class LocalTTSProvider:
    provider = 'qwen3-local'
    model = MODEL_ID
    voice = 'same-approved-speaker'

    def __init__(self, broker: LocalTTSBroker, reference_mode='emotion'):
        if reference_mode not in ('fixed', 'emotion'):
            raise TTSError('ARGUMENT_INVALID', 'Invalid local reference mode.')
        self.broker, self.reference_mode = broker, reference_mode

    def generate(self, response: CharacterResponse, mode: TTSMode = 'proposed') -> AudioResult:
        # Explicit local selection stays real independently of the app's LLM mode.
        if mode not in ('baseline', 'proposed'):
            raise TTSError('ARGUMENT_INVALID', 'Invalid local TTS mode.')
        reference_mode = 'fixed' if mode == 'baseline' else self.reference_mode
        return self.broker.synthesize(response, reference_mode=reference_mode, tts_mode=mode)
