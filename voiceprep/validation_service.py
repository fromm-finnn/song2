"""One local comparison worker; exports automatically, synthesizes only on click."""
import threading

from .common import PrepError, require
from .validation_store import ValidationStore, controlled_settings
from .validation_bridge import ERROR_CODES


SAFE_FAILURES = {'WORKER_TIMEOUT', 'WORKER_FAILED', 'WORKER_NOT_READY', 'ZSTTS_ENVIRONMENT_REQUIRED',
                 'CUDA_OOM', 'INFERENCE_FAILED', 'APPROVAL_STALE', 'CLONING_CONSENT_REQUIRED',
                 'ANALYSIS_CONSENT_REQUIRED', 'EXPORTED_REFERENCE_CHANGED', 'GENERATED_AUDIO_CHANGED',
                 'COMPARISON_SETTINGS_CHANGED', 'REFERENCE_VALIDATION_FAILED', 'CONSENT_REQUIRED',
                 'CUDA_BF16_REQUIRED', 'ENVIRONMENT_VERSION_CHANGED', 'REFERENCE_FORMAT_INVALID',
                 'MODEL_SNAPSHOT_INVALID', 'WORKER_INTERRUPTED', 'VALIDATION_FAILED'}


def fixed_failure(error):
    code = str(error) if isinstance(error, PrepError) else ''
    return code if code in SAFE_FAILURES or code in ERROR_CODES else 'VALIDATION_FAILED'


class ValidationService:
    def __init__(self, config_path, recording, synthetic=False, bridge_factory=None):
        self.store = ValidationStore(config_path, recording, synthetic)
        if bridge_factory is None:
            from .validation_bridge import PersistentBridge
            bridge_factory = PersistentBridge
        self.bridge = bridge_factory(config_path, recording, synthetic=synthetic)
        self._lock = threading.RLock()
        self._busy = False
        self._closing = False
        self._stop = threading.Event()
        self._watcher = None
        self._job_thread = None
        self._known_references = set()

    def _refresh(self):
        snapshot = self.store.sync_approved()
        current = {x['reference_id'] for x in snapshot['references']}
        with self._lock:
            revoked = bool(self._known_references - current)
            self._known_references = current
            busy = self._busy
        if revoked and not busy and self.bridge.running:
            self.bridge.clear_cache()
        return snapshot

    def start(self):
        self._refresh()  # No inference/model import, even when exports exist.
        if self._watcher is not None:
            return
        # A stopped process cannot resume an in-flight GPU request safely.
        # Preserve its record, mark interrupted, and never silently retry it.
        for view in self.store.list_jobs():
            if view['status'] in ('queued', 'running'):
                job = self.store.load_job(view['job_id'])
                job.update(status='failed', error='WORKER_INTERRUPTED')
                self.store.write_job(job)

        def watch():
            while not self._stop.wait(3):
                try:
                    self._refresh()
                except Exception:
                    # Consent revocation fails closed on every later state/media/job request.
                    # No raw errors, paths, transcripts or polling logs.
                    with self._lock:
                        busy = self._busy
                    if not busy and self.bridge.running:
                        try:
                            self.bridge.clear_cache()
                        except Exception:
                            pass
        self._watcher = threading.Thread(target=watch, name='approved-export-watch', daemon=True)
        self._watcher.start()

    def state(self):
        snapshot = self._refresh()
        with self._lock:
            worker = {'running': bool(self.bridge.running), 'busy': self._busy}
        return {'settings': controlled_settings(), **snapshot, 'jobs': self.store.list_jobs(),
                'worker': worker, 'selected': self.store.selected()}

    def _generate(self, job_id):
        try:
            self.bridge.generate(job_id)
            job = self.store.load_job(job_id)
            require(job['status'] == 'completed', 'VALIDATION_FAILED')
            # Never deliver a formerly approved result after revocation during inference.
            for ref in job['reference_bindings']:
                self.store.reference(ref['candidate_id'], ref['approval_binding'])
        except Exception as error:
            try:
                job = self.store.load_job(job_id)
                job.update(status='failed', error=fixed_failure(error))
                self.store.write_job(job)
            except Exception:
                pass
            if self.bridge.running:
                try:
                    self.bridge.clear_cache()
                except Exception:
                    pass
        finally:
            with self._lock:
                self._busy = False

    def mutate(self, value):
        require(isinstance(value, dict) and isinstance(value.get('action'), str), 'VALIDATION_PAYLOAD_INVALID')
        action = value['action']
        if action == 'generate':
            require(set(value) == {'action', 'candidate_ids', 'target_slot'}, 'VALIDATION_PAYLOAD_INVALID')
            with self._lock:
                require(not self._closing and not self._busy, 'VALIDATION_BUSY')
                require(self.store.sync_approved()['references'], 'APPROVED_REFERENCE_REQUIRED')
                job = self.store.create_job(value['candidate_ids'], value['target_slot'])
                self._busy = True
                self._job_thread = threading.Thread(target=self._generate, args=(job['job_id'],),
                                                    name='controlled-reference-comparison', daemon=True)
                try:
                    self._job_thread.start()
                except Exception:
                    self._busy = False
                    job.update(status='failed', error='WORKER_FAILED')
                    self.store.write_job(job)
                    raise PrepError('WORKER_FAILED') from None
            return {'accepted': True, 'job_id': job['job_id']}
        if action == 'rate':
            return self.store.rate(value)
        if action == 'select':
            require(set(value) == {'action', 'job_id', 'audio_id'}, 'VALIDATION_PAYLOAD_INVALID')
            return self.store.select(value['job_id'], value['audio_id'])
        require(action in ('refresh', 'clear_cache', 'unload') and set(value) == {'action'},
                'VALIDATION_PAYLOAD_INVALID')
        if action == 'refresh':
            self._refresh()
            return {'refreshed': True}
        with self._lock:
            require(not self._busy, 'VALIDATION_BUSY')
            if self.bridge.running:
                if action == 'clear_cache':
                    self.bridge.clear_cache()
                else:
                    self.bridge.unload()
        return {'cleared': action == 'clear_cache', 'unloaded': action == 'unload'}

    def audio(self, audio_id):
        return self.store.audio(audio_id)

    def close(self):
        with self._lock:
            self._closing = True
        self._stop.set()
        if self._watcher is not None:
            self._watcher.join(timeout=4)
        self.bridge.close()
