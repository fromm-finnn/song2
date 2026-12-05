"""Private approval-bound exports and controlled comparison records. No models."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import uuid

from . import pipeline as p
from .common import (PROJECT, PrepError, binding, configuration, digest, identifier,
                     inside, read_json, require, write_json)


def controlled_settings():
    from local_tts.persistent import GENERATION_OPTIONS
    from local_tts.smoke_test import MODEL_ID, REVISION
    template = read_json(PROJECT / 'local_tts' / 'session.example.json')
    return {'model': MODEL_ID, 'revision': REVISION, 'language': 'Korean',
            'seed': 20261205, 'targets': template['target_texts'],
            'generation_parameters': dict(GENERATION_OPTIONS),
            'prompt_cache_capacity': 4, 'max_references': 4,
            'supports_emotion_instruction': False}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class _ValidationSnapshot:
    """One read operation's full byte validation, never retained on a store.

    Only source/candidate hashing and canonical stage paths are shared. Mutable
    config, provenance metadata, reviews, approvals and exports remain live reads.
    Summary finishes with revalidate(); selection finishes with reference()
    WITHOUT this snapshot. Neither publishes trust in obsolete candidate bytes.
    """
    def __init__(self, store):
        self.store = store
        self.config = store.config()
        self.paths = p.stage_paths(self.config)
        self.root = store.root(self.config)
        self.data = p.record(self.config, store.recording)
        self.diarization, self.choice = p.selected(self.config, self.data)
        self.candidates = p._validated_candidates(self.config, store.recording,
                                                self.data, self.choice, self.paths)
        self.record = {k: v for k, v in self.data.items() if not k.startswith('_')}
        self.manifest = [{k: v for k, v in x.items() if not k.startswith('_')}
                         for x in self.candidates]

    def payload(self, candidate_id):
        config = self.store.config()
        # Always run the canonical human/consent checks on current input.
        review = self.paths['transcripts'] / (self.store.recording + '.review.private.json')
        payload = p._reviewed_payload(config, candidate_id, self.candidates, review)
        require(config == self.config, 'CANDIDATES_STALE')
        rid = self.store.recording
        require(read_json(self.paths['metadata'] / (rid + '.private.json')) == self.record,
                'CANDIDATES_STALE')
        require(binding(read_json(self.paths['diarization'] / (rid + '.private.json'))) ==
                self.data.get('diarization_sha256'), 'DIARIZATION_CHANGED')
        require(read_json(self.paths['metadata'] / (rid + '.candidates.private.json')) == self.manifest,
                'CANDIDATES_STALE')
        return payload

    def revalidate(self):
        """New full byte validation at an output boundary; never a stat cache."""
        fresh = _ValidationSnapshot(self.store)
        require(fresh.config == self.config and fresh.record == self.record
                and fresh.manifest == self.manifest, 'CANDIDATES_STALE')
        return fresh


class ValidationStore:
    def __init__(self, config_path, recording, synthetic=False):
        self.config_path = Path(config_path)
        self.recording = identifier(recording)
        self.synthetic = synthetic
        self.lock = threading.RLock()

    def config(self):
        return configuration(self.config_path, self.synthetic)

    def root(self, config=None):
        config = config or self.config()
        return inside(p.stage_paths(config)['metadata'] / 'validation' / self.recording,
                      config['_workspace'])

    def _snapshot(self):
        return _ValidationSnapshot(self)

    def _approved(self, config, candidate_id, *, _snapshot=None):
        candidate_id = identifier(candidate_id)
        require(_snapshot is None or (_snapshot.store is self and config is _snapshot.config),
                'VALIDATION_SNAPSHOT_INVALID')
        paths = _snapshot.paths if _snapshot is not None else p.stage_paths(config)
        approval = paths['metadata'] / (candidate_id + '.approval.private.json')
        require(approval.is_file(), 'APPROVED_REFERENCE_REQUIRED')
        payload, audio = (_snapshot.payload(candidate_id) if _snapshot is not None else
                          p.approval_payload(config, self.recording, candidate_id))
        saved = read_json(approval)
        stamp = binding(payload)
        require(saved.get('approved') is True and saved.get('binding') == stamp, 'APPROVAL_STALE')
        return payload, audio, stamp

    def _registry(self, config, *, _snapshot=None):
        root = _snapshot.root if _snapshot is not None else self.root(config)
        path = root / 'exports.private.json'
        registry = read_json(path) if path.exists() else {'recording_id': self.recording, 'exports': {}}
        require(registry.get('recording_id') == self.recording
                and isinstance(registry.get('exports'), dict), 'EXPORT_REGISTRY_INVALID')
        return path, registry

    def _export_paths(self, config, entry, *, _snapshot=None):
        paths = _snapshot.paths if _snapshot is not None else p.stage_paths(config)
        folder = inside(paths['references'] / identifier(entry['reference_id']), paths['references'])
        files = {'session': folder / 'session.private.json', 'audio': folder / 'reference.wav',
                 'provenance': folder / 'provenance.private.json'}
        for name, file in files.items():
            file = inside(file, folder)
            require(file.is_file() and digest(file) == entry[name + '_sha256'], 'EXPORTED_REFERENCE_CHANGED')
        return files

    def sync_approved(self):
        """Idempotent export ONLY after existing human approval and current consent.

        Does not approve, generate, change review/config, or delete previous exports.
        """
        with self.lock:
            config = self.config()
            entries = p.candidates(config, self.recording)
            path, registry = self._registry(config)
            references, errors, changed = [], [], False
            for item in entries:
                cid = item['candidate_id']
                if not (p.stage_paths(config)['metadata'] / (cid + '.approval.private.json')).exists():
                    continue
                try:
                    payload, _, stamp = self._approved(config, cid)
                    saved = registry['exports'].get(cid)
                    if saved is None or saved.get('approval_binding') != stamp:
                        exported = p.export(config, self.recording, cid)
                        folder = p.stage_paths(config)['references'] / identifier(exported['reference_id'])
                        # Recheck source approval after IO; an obsolete copy is never registered.
                        require(self._approved(self.config(), cid)[2] == stamp, 'APPROVAL_STALE')
                        saved = {'candidate_id': cid, 'approval_binding': stamp,
                                 'reference_id': exported['reference_id'], 'exported_at': timestamp(),
                                 'session_sha256': digest(folder / 'session.private.json'),
                                 'audio_sha256': digest(folder / 'reference.wav'),
                                 'provenance_sha256': digest(folder / 'provenance.private.json')}
                        registry['exports'][cid] = saved
                        changed = True
                    self._export_paths(config, saved)
                    references.append({'candidate_id': cid, 'reference_id': saved['reference_id'],
                                       'audio_id': cid, 'duration_s': payload['candidate']['quality']['duration_s'],
                                       'transcript': payload['review']['transcript']})
                except PrepError as error:
                    allowed = {'APPROVAL_STALE', 'APPROVED_REFERENCE_REQUIRED', 'HUMAN_REVIEW_REQUIRED',
                               'CLONING_CONSENT_REQUIRED', 'EXPORTED_REFERENCE_CHANGED',
                               'CANDIDATE_CHANGED', 'CANDIDATES_STALE', 'TRANSCRIPT_INVALID'}
                    errors.append({'candidate_id': cid, 'code': str(error) if str(error) in allowed
                                   else 'REFERENCE_VALIDATION_FAILED'})
                except Exception:
                    errors.append({'candidate_id': cid, 'code': 'REFERENCE_VALIDATION_FAILED'})
            if changed:
                write_json(path, registry)
            return {'references': references, 'export_errors': errors}

    def reference(self, candidate_id, expected_binding=None, *, _snapshot=None):
        with self.lock:
            config = _snapshot.config if _snapshot is not None else self.config()
            _, _, stamp = self._approved(config, candidate_id, _snapshot=_snapshot)
            if expected_binding is not None:
                require(stamp == expected_binding, 'APPROVAL_STALE')
            _, registry = self._registry(config, _snapshot=_snapshot)
            entry = registry['exports'].get(candidate_id)
            require(entry is not None and entry['approval_binding'] == stamp, 'REFERENCE_EXPORT_REQUIRED')
            files = self._export_paths(config, entry, _snapshot=_snapshot)
            return {'candidate_id': candidate_id, 'approval_binding': stamp,
                    'reference_id': entry['reference_id'], 'session_path': files['session'],
                    'reference_audio': files['audio']}

    def job_output(self, job_id):
        # UUIDs are globally unique; do not repeat the recording UUID in WAV
        # ancestry. Deep Windows paths otherwise exceed MAX_PATH for codecs.
        config = self.config()
        root = inside(config['_workspace'] / 'processed' / 'validation', config['_workspace'])
        folder = inside(root / identifier(job_id), root)
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _job_path(self, job_id):
        root = self.root()
        return inside(root / 'jobs' / (identifier(job_id) + '.private.json'), root)

    def create_job(self, candidate_ids, target_slot):
        with self.lock:
            require(isinstance(candidate_ids, list) and 1 <= len(candidate_ids) <= 4
                    and all(isinstance(cid, str) for cid in candidate_ids)
                    and len(set(candidate_ids)) == len(candidate_ids), 'REFERENCE_SELECTION_INVALID')
            settings = controlled_settings()
            require(type(target_slot) is int and 0 <= target_slot < len(settings['targets']), 'TARGET_SLOT_INVALID')
            self.sync_approved()
            refs = [self.reference(identifier(cid)) for cid in candidate_ids]
            job = {'schema': 'songi-reference-comparison-v1', 'job_id': uuid.uuid4().hex,
                   'recording_id': self.recording, 'created_at': timestamp(), 'status': 'queued',
                   'settings': settings, 'conditions_hash': binding({'settings': settings, 'target_slot': target_slot}),
                   'target_slot': target_slot,
                   'reference_bindings': [{'candidate_id': ref['candidate_id'],
                                           'approval_binding': ref['approval_binding']} for ref in refs],
                   'items': [], 'error': None}
            write_json(self._job_path(job['job_id']), job, exclusive=True)
            return job

    def load_job(self, job_id):
        job = read_json(self._job_path(job_id))
        require(job.get('job_id') == job_id and job.get('recording_id') == self.recording
                and job.get('schema') == 'songi-reference-comparison-v1', 'VALIDATION_JOB_INVALID')
        settings, slot, refs = job.get('settings'), job.get('target_slot'), job.get('reference_bindings')
        require(settings == controlled_settings() and type(slot) is int
                and 0 <= slot < len(settings['targets']), 'COMPARISON_SETTINGS_CHANGED')
        require(job.get('conditions_hash') == binding({'settings': settings, 'target_slot': slot}),
                'COMPARISON_SETTINGS_CHANGED')
        require(isinstance(refs, list) and 1 <= len(refs) <= 4, 'VALIDATION_JOB_INVALID')
        seen = set()
        for ref in refs:
            cid = identifier(ref['candidate_id'])
            require(cid not in seen and isinstance(ref['approval_binding'], str)
                    and len(ref['approval_binding']) == 64, 'VALIDATION_JOB_INVALID')
            seen.add(cid)
        return job

    def write_job(self, job):
        require(job.get('recording_id') == self.recording, 'VALIDATION_JOB_INVALID')
        write_json(self._job_path(job['job_id']), job)
        fields = ['audio_id', 'candidate_id', 'reference_id', 'target_slot', 'seed', 'model',
                  'model_load_s', 'prompt_build_s', 'cache_hit', 'synthesis_s', 'audio_duration_s',
                  'rtf', 'peak_allocated_mib', 'peak_reserved_mib',
                  'speaker_similarity', 'pronunciation', 'naturalness']
        folder = self.job_output(job['job_id'])
        with (folder / 'results.private.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for item in job['items']:
                metrics = item['metrics']
                memories = [metrics.get('synthesis_memory') or {}]
                memories += [(metrics.get(name) or {}).get('after', {}) for name in ('model_memory', 'prompt_memory')]
                row = {key: item[key] for key in fields if key in item}
                row.update({key: metrics.get(key) for key in fields if key in metrics})
                row.update(seed=job['settings']['seed'], model=job['settings']['model'])
                for name in ('peak_allocated_mib', 'peak_reserved_mib'):
                    measured = [x[name] for x in memories if isinstance(x.get(name), (int, float))]
                    row[name] = max(measured) if measured else None
                row.update({key: (item.get('rating') or {}).get(key)
                            for key in ('speaker_similarity', 'pronunciation', 'naturalness')})
                writer.writerow(row)

    def _valid_item(self, job, audio_id, *, _snapshot=None):
        matches = [x for x in job['items'] if x['audio_id'] == identifier(audio_id)]
        require(len(matches) == 1 and job['status'] == 'completed', 'VALIDATION_RESULT_UNAVAILABLE')
        item = matches[0]
        self.reference(item['candidate_id'], item['approval_binding'], _snapshot=_snapshot)
        path = inside(self.job_output(job['job_id']) / (audio_id + '.wav'), self.job_output(job['job_id']))
        require(path.is_file() and digest(path) == item['audio_sha256'], 'GENERATED_AUDIO_CHANGED')
        return item, path

    def list_jobs(self):
        directory = self.root() / 'jobs'
        if not directory.exists():
            return []
        jobs = []
        for path in sorted(directory.glob('*.private.json'), reverse=True)[:100]:
            job = self.load_job(path.name.split('.')[0])
            valid = True
            try:
                for ref in job['reference_bindings']:
                    self.reference(ref['candidate_id'], ref['approval_binding'])
            except Exception:
                valid = False
            view = {key: job[key] for key in ('job_id', 'status', 'settings', 'target_slot', 'error', 'items')}
            view['items'] = [{key: value for key, value in item.items()
                              if key not in ('wav', 'audio_sha256', 'approval_binding')}
                             for item in job['items']] if valid else []
            if not valid:
                view.update(status='unavailable', error='APPROVAL_STALE')
            jobs.append(view)
        return jobs

    def rate(self, value):
        with self.lock:
            expected = {'action', 'job_id', 'audio_id', 'listened', 'speaker_similarity',
                        'pronunciation', 'naturalness', 'notes'}
            require(isinstance(value, dict) and set(value) == expected, 'VALIDATION_PAYLOAD_INVALID')
            require(value['listened'] is True and all(type(value[key]) is int and 1 <= value[key] <= 5
                    for key in ('speaker_similarity', 'pronunciation', 'naturalness'))
                    and isinstance(value['notes'], str) and len(value['notes']) <= 1000, 'LISTENING_RATING_REQUIRED')
            job = self.load_job(value['job_id'])
            item, _ = self._valid_item(job, value['audio_id'])
            item['rating'] = {key: value[key] for key in expected - {'action', 'job_id', 'audio_id'}}
            item['rating']['rated_at'] = timestamp()
            self.write_job(job)
            return {'rated': True}

    def select(self, job_id, audio_id):
        with self.lock:
            job = self.load_job(job_id)
            item, _ = self._valid_item(job, audio_id)
            rating = item.get('rating')
            require(rating and rating.get('listened') is True and all(type(rating.get(key)) is int
                    and 1 <= rating[key] <= 5 for key in ('speaker_similarity', 'pronunciation', 'naturalness')),
                    'LISTENING_RATING_REQUIRED')
            choice = {'job_id': job_id, 'audio_id': audio_id, 'candidate_id': item['candidate_id'],
                      'reference_id': item['reference_id'], 'approval_binding': item['approval_binding'],
                      'conditions_hash': job['conditions_hash'], 'selected_at': timestamp(), 'rating': rating}
            write_json(self.root() / 'selected_reference.private.json', choice)
            return {'selected': True}

    def selected(self, *, _snapshot=None):
        path = (_snapshot.root if _snapshot is not None else self.root()) / 'selected_reference.private.json'
        if not path.exists():
            return None
        choice = read_json(path)
        try:
            self._valid_item(self.load_job(choice['job_id']), choice['audio_id'], _snapshot=_snapshot)
            self.reference(choice['candidate_id'], choice['approval_binding'], _snapshot=_snapshot)
        except Exception:
            return None
        return {key: choice[key] for key in ('job_id', 'audio_id', 'candidate_id', 'reference_id')}

    def audio(self, audio_id):
        """Private bytes to loopback browser only; never return arbitrary file paths."""
        import io
        import wave
        with self.lock:
            audio_id = identifier(audio_id)
            try:
                ref = self.reference(audio_id)
                path = ref['reference_audio']
            except PrepError as problem:
                if str(problem) not in {'APPROVED_REFERENCE_REQUIRED', 'CANDIDATE_UNKNOWN'}:
                    raise
                found = []
                directory = self.root() / 'jobs'
                for file in directory.glob('*.private.json') if directory.exists() else []:
                    job = self.load_job(file.name.split('.')[0])
                    if any(x['audio_id'] == audio_id for x in job['items']):
                        found.append(self._valid_item(job, audio_id)[1])
                require(len(found) == 1, 'VALIDATION_RESULT_UNAVAILABLE')
                path = found[0]
            require(path.stat().st_size <= 20 * 1024 * 1024, 'VALIDATION_AUDIO_INVALID')
            data = path.read_bytes()
            require(len(data) <= 20 * 1024 * 1024, 'VALIDATION_AUDIO_INVALID')
            with wave.open(io.BytesIO(data), 'rb') as wav:
                require(wav.getsampwidth() == 2 and wav.getnchannels() == 1
                        and 8000 <= wav.getframerate() <= 96000 and wav.getnframes() > 0,
                        'VALIDATION_AUDIO_INVALID')
            return data
