"""Private, approval-bound reference selection; no models or app dependencies.

User-operated API: ReferenceBank(config_path, recording, synthetic=False).
build() returns summary counts and writes reference_bank.private.json at store.root().
It reuses every current candidate, review and original ASR; sync_approved() may
export existing approvals, but never creates approvals or edits reviews.
summary(), select() and resolve() reload JSON and revalidate current bindings.
resolve() alone returns private session_path/reference_audio Paths for the worker.

Optional human sidecar: store.root()/reference_emotions.private.json with
{"recording_id": recording, "entries": [{"candidate_id": cid,
 "approval_binding": stamp, "label": "neutral", "human_verified": true}]}.
Only exact current approval bindings count. The same human_emotion object in a
previous bank is preserved on rebuild. This module never invents human labels.
Pseudo confidence is an uncalibrated heuristic (always < .5), not probability or
SER validation. Intensity/style only break equal-quality, same-emotion/source ties
using descriptive relative RMS/pitch compatibility; they are not model controls.
Never print bank entries, private transcripts, exceptions, or resolved paths.
"""
import math
import re
import statistics

from . import pipeline as p
from .common import (PrepError, binding, digest, identifier, inside, read_json,
                     require, write_json)
from .validation_store import ValidationStore


EMOTIONS = ('neutral', 'happy', 'shy', 'angry', 'worried', 'surprised')
LABELS = (*EMOTIONS, 'unclassified')
SCHEMA = 'songi-reference-bank-v1'
PSEUDO_SELECTION_THRESHOLD = 0.40
HUMAN_FLAGS = ('listened', 'transcript_verified', 'single_speaker_verified',
               'complete_sentence_verified', 'noise_acceptable', 'no_private_information')
# These are cues for conservative pseudo labels, never quoted in stored reasons.
KEYWORDS = {
    'neutral': ('calm', '차분', '담담'),
    'happy': ('happy', '기쁘', '기뻐', '신나', '행복'),
    'shy': ('shy', '수줍', '부끄'),
    'angry': ('angry', '화가 나', '화났', '짜증'),
    'worried': ('worried', '걱정', '불안'),
    'surprised': ('surprised', '깜짝', '놀랐', '놀라워'),
}


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _documents(path, recording):
    if not path.exists():
        return {}
    document = read_json(path)
    require(isinstance(document, dict) and document.get('record_id') == recording
            and isinstance(document.get('candidates'), list), 'BANK_REVIEW_INVALID')
    result = {}
    for item in document['candidates']:
        cid = identifier(item['candidate_id'])
        require(cid not in result, 'BANK_REVIEW_INVALID')
        result[cid] = item
    return result


def _asr_check(original, review, sha):
    """Keep measured decoder metrics separate from a human transcript check."""
    source = original if original else review
    bound = bool(source) and source.get('audio_sha256') == sha
    segments = source.get('asr_segments', []) if bound else []
    segments = segments if isinstance(segments, list) else []
    logs = [x['avg_logprob'] for x in segments if isinstance(x, dict)
            and _number(x.get('avg_logprob')) and x['avg_logprob'] <= 0]
    silence = [x['no_speech_prob'] for x in segments if isinstance(x, dict)
               and _number(x.get('no_speech_prob')) and 0 <= x['no_speech_prob'] <= 1]
    complete = bool(segments) and len(logs) == len(silence) == len(segments)
    low_logprob = statistics.mean(logs) < -1 if logs else None
    high_no_speech = max(silence) > 0.6 if silence else None
    return {'avg_logprob': statistics.mean(logs) if logs else None,
            'no_speech_prob': statistics.mean(silence) if silence else None,
            'max_no_speech_prob': max(silence) if silence else None,
            'segment_count': len(segments), 'measured': complete,
            'avg_logprob_measured': bool(logs), 'no_speech_prob_measured': bool(silence),
            'human_transcript_verified': review.get('audio_sha256') == sha
                and review.get('transcript_verified') is True,
            'heuristic_flags': {'low_avg_logprob': low_logprob,
                                'high_no_speech_prob': high_no_speech},
            'calibrated': False, 'uncalibrated': True, 'uncertain': True,
            'reasons': ['ASR_DECODER_METRICS_NOT_ACCURACY'] +
                       ([] if complete else ['ASR_METRICS_MISSING']) +
                       (['ASR_LOW_LOGPROB_HEURISTIC'] if low_logprob else []) +
                       (['ASR_HIGH_NO_SPEECH_HEURISTIC'] if high_no_speech else [])}


def _measure(path, settings):
    """Bounded CPU descriptors. Pitch is autocorrelation, not a speaker embedding."""
    import numpy as np
    import soundfile as sf
    from scipy import signal

    header = sf.info(path)
    require(header.format == 'WAV' and header.channels == 1
            and 8000 <= header.samplerate <= 192000
            and 0 < header.frames <= header.samplerate * 31, 'BANK_AUDIO_INVALID')
    audio, rate = sf.read(path, dtype='float32', always_2d=False)
    require(audio.ndim == 1 and audio.size == header.frames
            and np.isfinite(audio).all(), 'BANK_AUDIO_INVALID')
    metrics, reasons = p.quality(audio, rate, settings)
    divisor = math.gcd(rate, 8000)
    samples = signal.resample_poly(audio.astype('float64'), 8000 // divisor, rate // divisor)
    frame, hop = 320, 160
    pitches, energies, crossings = [], [], []
    floor = 10 ** (settings.get('silence_dbfs', -42) / 20)
    for offset in range(0, len(samples) - frame + 1, hop):
        piece = samples[offset:offset + frame]
        energy = float(np.sqrt(np.mean(piece ** 2)))
        energies.append(energy)
        crossings.append(float(np.mean(np.diff(np.signbit(piece)) != 0)))
        if energy <= floor:
            continue
        centered = (piece - np.mean(piece)) * np.hanning(frame)
        corr = signal.correlate(centered, centered, mode='full', method='fft')[frame - 1:]
        if corr[0] <= 1e-12:
            continue
        low, high = 16, min(len(corr) - 1, 133)  # descriptive 60..500 Hz range
        peaks, _ = signal.find_peaks(corr[low:high + 1])
        if not len(peaks):
            continue
        lag = int(max(peaks + low, key=lambda index: corr[index]))
        if corr[lag] / corr[0] >= 0.5:
            pitches.append(8000 / lag)
    features = {'method': 'cpu-autocorrelation-descriptors-v1',
                'sample_rate': rate, 'duration_s': len(audio) / rate,
                'rms_dbfs': metrics['rms_dbfs'],
                'pitch_median_hz': float(np.median(pitches)) if pitches else None,
                'pitch_iqr_hz': float(np.percentile(pitches, 75) - np.percentile(pitches, 25))
                    if pitches else None,
                'pitch_frame_count': len(pitches), 'analysis_frame_count': len(energies),
                'voiced_frame_fraction_heuristic': len(pitches) / max(1, len(energies)),
                'energy_iqr': float(np.percentile(energies, 75) - np.percentile(energies, 25))
                    if energies else None,
                'zero_crossing_rate': float(np.mean(crossings)) if crossings else None,
                'relative_rms_db': None, 'relative_pitch_ratio': None,
                'calibrated': False, 'uncalibrated': True, 'uncertain': True,
                'reasons': ['ACOUSTIC_DESCRIPTORS_NOT_EMOTION_OR_IDENTITY']}
    return {'metrics': metrics, 'pass': not reasons, 'reasons': reasons}, features


def _pseudo(text, features, cohort_size):
    result = {'label': 'unclassified', 'confidence': 0.0, 'calibrated': False, 'uncalibrated': True,
              'uncertain': True, 'human_verified': False,
              'method': 'text-relative-acoustic-heuristic-v1',
              'reasons': ['PSEUDO_LABEL_NOT_GROUND_TRUTH']}
    text = text.casefold() if isinstance(text, str) else ''
    matches = [label for label, cues in KEYWORDS.items() if any(
        re.search(r'\b' + re.escape(cue) + r'\b', text) if cue.isascii() else cue in text
        for cue in cues)]
    if len(matches) != 1:
        result['reasons'].append('TEXT_CUES_AMBIGUOUS' if matches else 'TEXT_CUES_ABSENT')
        return result
    if re.search(r'\b(not|never)\b|안 |않|아니', text):
        result['reasons'].append('TEXT_NEGATION_UNRESOLVED')
        return result
    energy, pitch = features.get('relative_rms_db'), features.get('relative_pitch_ratio')
    if cohort_size < 3 or energy is None or pitch is None or features.get('pitch_frame_count', 0) < 3:
        result['reasons'].append('RELATIVE_ACOUSTICS_INSUFFICIENT')
        return result
    label = matches[0]
    supported = ((label in ('happy', 'angry', 'surprised') and energy >= 2 and pitch >= 1.10)
                 or (label in ('shy', 'worried') and energy <= -2 and pitch <= 1.0)
                 or (label == 'neutral' and abs(energy) <= 1 and 0.95 <= pitch <= 1.05))
    if not supported:
        result['reasons'].append('TEXT_ACOUSTICS_INCONCLUSIVE')
        return result
    result.update(label=label, confidence=0.35 if label in ('shy', 'worried') else 0.45)
    result['reasons'] += ['TEXT_KEYWORD_CUE', 'RELATIVE_ACOUSTIC_CUE', 'UNCALIBRATED_LOW_CONFIDENCE']
    return result


def _human(value, stamp):
    if (isinstance(value, dict) and stamp and value.get('approval_binding') == stamp
            and value.get('human_verified') is True and value.get('label') in LABELS):
        return {'label': value['label'], 'approval_binding': stamp, 'human_verified': True}
    return None


def _compatibility(features, intensity, style):
    """Descriptive tie-break, not perceived intensity/style or emotion transfer."""
    words = set(re.findall(r'[a-z]+', style.casefold()))
    gentle = bool(words & {'gentle', 'soft', 'calm', 'relaxed', 'quiet', 'subdued', 'tender'})
    bright = bool(words & {'bright', 'lively', 'energetic', 'excited', 'cheerful', 'strong', 'firm'})
    cue = 'ambiguous' if gentle and bright else 'gentle' if gentle else 'bright' if bright else 'none'
    result = {'score': None, 'intensity_score': None, 'style_score': None,
              'style_cue': cue, 'method': 'relative-rms-pitch-request-heuristic-v1',
              'calibrated': False, 'uncalibrated': True, 'perceptual_validated': False,
              'reasons': ['DESCRIPTIVE_COMPATIBILITY_NOT_PERCEPTUAL_QUALITY']}
    rms, pitch = features.get('relative_rms_db'), features.get('relative_pitch_ratio')
    if not (_number(rms) and _number(pitch) and pitch > 0
            and features.get('pitch_frame_count', 0) >= 3):
        result['reasons'].append('RELATIVE_ACOUSTICS_INSUFFICIENT')
        return result
    # Fixed descriptor scales, not quality rejection thresholds or population norms.
    descriptors = (max(-1.0, min(1.0, rms / 6)), max(-1.0, min(1.0, (pitch - 1) / 0.3)))

    def similarity(target):
        return sum(1 - abs(value - target) / 2 for value in descriptors) / len(descriptors)

    result['intensity_score'] = similarity(2 * intensity - 1)
    result['score'] = result['intensity_score']
    if cue in ('gentle', 'bright'):
        result['style_score'] = similarity(-1 if cue == 'gentle' else 1)
        result['score'] = (result['score'] + result['style_score']) / 2
        result['reasons'].append('STYLE_KEYWORD_DESCRIPTOR_HEURISTIC')
    elif cue == 'ambiguous':
        result['reasons'].append('STYLE_CUES_AMBIGUOUS')
    result['reasons'].append('INTENSITY_DESCRIPTOR_HEURISTIC')
    return result


class ReferenceBank:
    def __init__(self, config_path, recording, synthetic=False):
        self.store = ValidationStore(config_path, recording, synthetic)

    def _path(self, config=None):
        return inside(self.store.root(config) / 'reference_bank.private.json', self.store.root(config))

    def _load(self, config=None):
        path = self._path(config)
        require(path.is_file(), 'REFERENCE_BANK_REQUIRED')
        value = read_json(path)
        require(isinstance(value, dict) and value.get('schema') == SCHEMA
                and value.get('recording_id') == self.store.recording
                and isinstance(value.get('entries'), list), 'REFERENCE_BANK_INVALID')
        ids = [identifier(x['candidate_id']) for x in value['entries']]
        require(len(set(ids)) == len(ids), 'REFERENCE_BANK_INVALID')
        return value

    def _sidecar(self, config):
        path = inside(self.store.root(config) / 'reference_emotions.private.json', self.store.root(config))
        if not path.exists():
            return {}
        value = read_json(path)
        require(isinstance(value, dict) and value.get('recording_id') == self.store.recording
                and isinstance(value.get('entries'), list), 'HUMAN_EMOTION_SIDECAR_INVALID')
        result = {}
        for item in value['entries']:
            cid = identifier(item['candidate_id'])
            require(cid not in result, 'HUMAN_EMOTION_SIDECAR_INVALID')
            result[cid] = item
        return result

    def _speaker_audit(self, config, candidates, *, _snapshot=None):
        """Optional existing Qwen audit only; no encoder/model/vector IO here."""
        path = inside(self.store.root(config) / 'speaker_audit.private.json', self.store.root(config))
        if not path.exists():
            return {}
        try:
            value = read_json(path)
            require(isinstance(value, dict) and value.get('schema') == 'songi-speaker-audit-v1'
                    and value.get('recording_id') == self.store.recording
                    and value.get('metric_independent') is False
                    and value.get('identity_verified') is False
                    and isinstance(value.get('model'), str) and value['model']
                    and isinstance(value.get('revision'), str) and value['revision']
                    and isinstance(value.get('entries'), list), 'SPEAKER_AUDIT_INVALID')
            selected = self.store.selected(_snapshot=_snapshot)
            if not selected or selected['candidate_id'] != value.get('default_candidate_id'):
                return {}
            default = self.store.reference(selected['candidate_id'], _snapshot=_snapshot)
            if (default['approval_binding'] != value.get('default_approval_binding')
                    or default['reference_id'] != selected['reference_id']):
                return {}
            hashes = {x['candidate_id']: x['audio_sha256'] for x in candidates}
            result, seen = {}, set()
            for item in value['entries']:
                cid = identifier(item['candidate_id'])
                require(cid not in seen, 'SPEAKER_AUDIT_INVALID')
                seen.add(cid)
                score = item.get('cosine_to_default')
                if (cid in hashes and item.get('audio_sha256') == hashes[cid]
                        and _number(score) and -1 <= score <= 1):
                    result[cid] = float(score)
            return result
        except (PrepError, KeyError, TypeError, ValueError, OSError):
            # A missing/stale/malformed diagnostic never changes the approval gate.
            return {}

    @staticmethod
    def _attach_audit(entries, scores):
        for entry in entries:
            check = entry['auto_checks']['speaker_consistency']
            score = scores.get(entry['candidate_id'])
            check.update(embedding_similarity=score,
                embedding_similarity_method='QwenSelfEncoderDiagnostic' if score is not None else None,
                embedding_similarity_measured=score is not None,
                embedding_similarity_provenance='current-selected-default-bound-audit'
                    if score is not None else 'no-current-bound-measurement',
                metric_independent=False, identity_verified=False,
                calibrated=False, uncalibrated=True, uncertain=True)
            check['reasons'] = [x for x in check['reasons'] if x not in
                ('EMBEDDINGS_UNAVAILABLE', 'QWEN_SELF_ENCODER_DIAGNOSTIC_NOT_IDENTITY')]
            check['reasons'].append('QWEN_SELF_ENCODER_DIAGNOSTIC_NOT_IDENTITY'
                                    if score is not None else 'EMBEDDINGS_UNAVAILABLE')

    def build(self):
        """Compute every candidate; return sanitized counts only. No ASR/model run."""
        with self.store.lock:
            config = self.store.config()
            data = p.record(config, self.store.recording)
            diarization, choice = p.selected(config, data)
            candidates = p.candidates(config, self.store.recording)
            old = self._load(config) if self._path(config).exists() else {'entries': []}
            previous = {x['candidate_id']: x.get('human_emotion') for x in old['entries']}
            sidecar = self._sidecar(config)
            reviews = _documents(p.review_path(config, self.store.recording), self.store.recording)
            originals = _documents(p.stage_paths(config)['transcripts'] /
                                   (self.store.recording + '.asr.private.json'), self.store.recording)
            # Exports are allowed only through the existing human approval gate.
            self.store.sync_approved()
            entries, texts = [], {}
            for candidate in candidates:
                cid, sha = identifier(candidate['candidate_id']), candidate['audio_sha256']
                try:
                    quality, features = _measure(candidate['_audio'], config.get('quality', {}))
                except Exception:
                    # Keep every candidate and fail closed without exposing native
                    # library errors (which may contain private filesystem paths).
                    quality = {'metrics': {}, 'pass': False, 'reasons': ['ACOUSTIC_ANALYSIS_UNAVAILABLE']}
                    features = {'method': 'cpu-autocorrelation-descriptors-v1',
                        'rms_dbfs': None, 'pitch_median_hz': None, 'pitch_frame_count': 0,
                        'relative_rms_db': None, 'relative_pitch_ratio': None,
                        'calibrated': False, 'uncalibrated': True, 'uncertain': True,
                        'reasons': ['ACOUSTIC_ANALYSIS_UNAVAILABLE']}
                require(digest(candidate['_audio']) == sha, 'CANDIDATE_CHANGED')
                overlap_free = not any(turn['speaker'] != choice['speaker'] and
                    min(candidate['end'], turn['end']) > max(candidate['start'], turn['start'])
                    for turn in diarization['turns'])
                same_selection = (candidate.get('record_id') == self.store.recording
                    and candidate['selection_id'] == choice['selection_id']
                    and choice['speaker'] == 'SPEAKER_01')
                speaker_pass = same_selection and overlap_free
                review = reviews.get(cid, {})
                review_bound = review.get('audio_sha256') == sha
                flags = {key: review_bound and review.get(key) is True for key in HUMAN_FLAGS}
                reviewed = all(flags.values()) and review.get('exclude') is False
                stamp, reference_id = None, None
                approval_reasons = []
                try:
                    stamp = self.store._approved(config, cid)[2]
                    reference_id = self.store.reference(cid, stamp)['reference_id']
                except PrepError:
                    approval_reasons.append('CURRENT_APPROVED_EXPORT_UNAVAILABLE')
                human = _human(sidecar[cid] if cid in sidecar else previous.get(cid), stamp)
                texts[cid] = review.get('transcript', '') if review_bound else ''
                entries.append({'candidate_id': cid, 'approval_binding': stamp,
                    'reference_id': reference_id, 'audio_sha256': sha,
                    'quality': quality, 'asr_check': _asr_check(originals.get(cid, {}), review, sha),
                    'acoustic_features': features, 'pseudo_emotion': None, 'human_emotion': human,
                    'human_review': {'flags': flags, 'reviewed': reviewed,
                                     'exclude': review.get('exclude') is True},
                    'auto_checks': {'quality_pass': quality['pass'], 'speaker_consistency': {
                        'pass': speaker_pass, 'method': 'recording-selection-overlap-heuristic',
                        'same_recording_selection': same_selection, 'overlap_excluded': overlap_free,
                        'provenance': {'recording_id': self.store.recording,
                            'selection_id': choice['selection_id'], 'speaker': choice['speaker'],
                            'speaker_source': 'existing-human-speaker-selection',
                            'overlap_source': 'existing-diarization'},
                        'embedding_similarity': None, 'identity_verified': False,
                        'calibrated': False, 'uncertain': True,
                        'reasons': ['SPEAKER_SELECTION_HEURISTIC', 'EMBEDDINGS_UNAVAILABLE'] +
                            ([] if speaker_pass else ['SPEAKER_SELECTION_OR_OVERLAP_FAILED'])},
                        'reasons': list(quality['reasons']) + approval_reasons},
                    'eligible': bool(reviewed and stamp and reference_id and quality['pass'] and speaker_pass)})
            usable = [x['acoustic_features'] for x in entries
                      if x['quality']['pass'] and x['auto_checks']['speaker_consistency']['pass']]
            energies = [x['rms_dbfs'] for x in usable]
            pitches = [x['pitch_median_hz'] for x in usable if x['pitch_median_hz'] is not None]
            for entry in entries:
                features = entry['acoustic_features']
                if energies and features['rms_dbfs'] is not None:
                    features['relative_rms_db'] = features['rms_dbfs'] - statistics.median(energies)
                if pitches and features['pitch_median_hz'] is not None:
                    features['relative_pitch_ratio'] = features['pitch_median_hz'] / statistics.median(pitches)
                entry['pseudo_emotion'] = _pseudo(texts[entry['candidate_id']], features, len(usable))
            self._attach_audit(entries, self._speaker_audit(config, candidates))
            # Candidate provenance is checked again before publishing a new snapshot.
            require(binding([{k: v for k, v in x.items() if not k.startswith('_')} for x in candidates]) ==
                    binding([{k: v for k, v in x.items() if not k.startswith('_')}
                             for x in p.candidates(self.store.config(), self.store.recording)]), 'CANDIDATES_STALE')
            require(reviews == _documents(p.review_path(config, self.store.recording), self.store.recording)
                    and originals == _documents(p.stage_paths(config)['transcripts'] /
                        (self.store.recording + '.asr.private.json'), self.store.recording), 'BANK_REVIEW_CHANGED')
            write_json(self._path(config), {'schema': SCHEMA, 'recording_id': self.store.recording,
                'selection_id': choice['selection_id'], 'speaker': choice['speaker'],
                'quality_settings_sha256': binding(config.get('quality', {})),
                'calibrated': False, 'entries': entries})
            return self.summary()

    def _current(self, *, _snapshot=None):
        """Read-only validation. Cached eligible=true never overrides the store."""
        snapshot = _snapshot if _snapshot is not None else self.store._snapshot()
        config = snapshot.config
        bank = self._load(config)
        choice = snapshot.choice
        require(bank.get('selection_id') == choice['selection_id']
                and bank.get('speaker') == choice['speaker']
                and bank.get('quality_settings_sha256') == binding(config.get('quality', {})),
                'REFERENCE_BANK_STALE')
        candidates = {x['candidate_id']: x for x in snapshot.candidates}
        valid = []
        for entry in bank['entries']:
            current = candidates.get(entry['candidate_id'])
            if not (current and entry.get('approval_binding')
                    and choice['speaker'] == 'SPEAKER_01'
                    and current['audio_sha256'] == entry.get('audio_sha256')):
                entry.update(approval_binding=None, human_emotion=None, eligible=False)
                continue
            if not (entry.get('eligible') is True
                    and entry['quality'].get('pass') is True
                    and entry['human_review'].get('reviewed') is True
                    and entry['auto_checks']['speaker_consistency'].get('pass') is True):
                try:
                    require(self.store._approved(config, entry['candidate_id'], _snapshot=snapshot)[2] == entry['approval_binding'],
                            'APPROVAL_STALE')
                except PrepError:
                    entry.update(approval_binding=None, human_emotion=None, eligible=False)
                continue
            try:
                ref = self.store.reference(entry['candidate_id'], entry['approval_binding'], _snapshot=snapshot)
            except PrepError:
                entry.update(approval_binding=None, human_emotion=None, eligible=False)
                continue
            if ref['reference_id'] == entry.get('reference_id'):
                valid.append(entry)
        self._attach_audit(bank['entries'], self._speaker_audit(config, list(candidates.values()),
                                                             _snapshot=snapshot))
        return bank, valid

    def summary(self):
        """Numeric aggregates only; no IDs, text, paths, labels from private prose."""
        with self.store.lock:
            snapshot = self.store._snapshot()
            bank, valid = self._current(_snapshot=snapshot)
            human_counts, pseudo_counts = dict.fromkeys(LABELS, 0), dict.fromkeys(LABELS, 0)
            for entry in bank['entries']:
                human = _human(entry.get('human_emotion'), entry.get('approval_binding'))
                if human:
                    human_counts[human['label']] += 1
                label = (entry.get('pseudo_emotion') or {}).get('label', 'unclassified')
                pseudo_counts[label if label in LABELS else 'unclassified'] += 1
            counts = dict.fromkeys(LABELS, 0)
            coverage = dict.fromkeys(LABELS, 0)
            for entry in bank['entries']:
                label, _ = self._emotion(entry)
                counts[label] += 1
            for entry in valid:
                coverage[self._emotion(entry)[0]] += 1
            result = {'candidates': len(bank['entries']), 'eligible': len(valid),
                    'human': sum(human_counts.values()), 'pseudo': sum(
                        pseudo_counts[label] for label in EMOTIONS),
                    'emotion_counts': counts, 'human_emotion_counts': human_counts,
                    'pseudo_emotion_counts': pseudo_counts,
                    'coverage': coverage,
                    'human_neutral_eligible': sum(self._emotion(x) == ('neutral', 'human') for x in valid),
                    'quality_pass': sum(x['quality']['pass'] is True for x in bank['entries']),
                    'human_reviewed': sum(x['human_review']['reviewed'] is True for x in bank['entries'])}
            # Aggregates must not publish eligibility from a scan whose bytes or
            # consent changed while it ran. Share only this final pass's hashes;
            # each approval, review and exported file is still checked live.
            fresh = snapshot.revalidate()
            valid_ids = {entry['candidate_id'] for entry in valid}
            for entry in bank['entries']:
                if not entry.get('approval_binding'):
                    continue
                if entry['candidate_id'] in valid_ids:
                    ref = self.store.reference(entry['candidate_id'], entry['approval_binding'],
                                               _snapshot=fresh)
                    require(ref['reference_id'] == entry['reference_id'], 'REFERENCE_BANK_STALE')
                else:
                    require(self.store._approved(fresh.config, entry['candidate_id'],
                            _snapshot=fresh)[2] == entry['approval_binding'], 'APPROVAL_STALE')
            return result

    @staticmethod
    def _emotion(entry):
        human = _human(entry.get('human_emotion'), entry.get('approval_binding'))
        if human:
            return human['label'], 'human'
        pseudo = entry.get('pseudo_emotion') or {}
        score = pseudo.get('confidence')
        if (pseudo.get('label') in EMOTIONS and _number(score)
                and PSEUDO_SELECTION_THRESHOLD <= score < 0.5
                and pseudo.get('calibrated') is False):
            return pseudo['label'], 'pseudo'
        return 'unclassified', 'unclassified'

    def _ratings(self, entries, *, _snapshot=None):
        """Only current, completed, hash-verified existing listening results count."""
        ratings = {}
        root = _snapshot.root if _snapshot is not None else self.store.root()
        directory = inside(root / 'jobs', root)
        for path in sorted(directory.glob('*.private.json')) if directory.exists() else []:
            try:
                job = self.store.load_job(identifier(path.name.split('.')[0]))
                if job['status'] != 'completed':
                    continue
                for item in job['items']:
                    if (item.get('candidate_id'), item.get('approval_binding')) not in entries:
                        continue
                    rating = item.get('rating') or {}
                    scores = [rating.get(key) for key in
                              ('speaker_similarity', 'pronunciation', 'naturalness')]
                    if rating.get('listened') is not True or not all(type(x) is int and 1 <= x <= 5 for x in scores):
                        continue
                    self.store._valid_item(job, item['audio_id'], _snapshot=_snapshot)
                    cid = item['candidate_id']
                    ratings[cid] = max(ratings.get(cid, 0), sum(scores) / 15)
            except (PrepError, KeyError, TypeError, ValueError, OSError):
                continue
        return ratings

    def select(self, emotion, intensity, style, fixed=False):
        """Return bounded metadata; no paths/text. Empty bank raises NO_ELIGIBLE_REFERENCE."""
        require(isinstance(emotion, str) and emotion in EMOTIONS, 'EMOTION_INVALID')
        # Canonicalize str Enum values without importing the application schema.
        emotion = next(label for label in EMOTIONS if label == emotion)
        require(_number(intensity) and 0 <= intensity <= 1, 'INTENSITY_INVALID')
        require(isinstance(style, str) and 1 <= len(style) <= 300 and style.strip()
                and all(ord(char) >= 32 and ord(char) != 127 for char in style), 'VOICE_STYLE_INVALID')
        require(type(fixed) is bool, 'FIXED_INVALID')
        with self.store.lock:
            snapshot = self.store._snapshot()
            _, entries = self._current(_snapshot=snapshot)
            require(entries, 'NO_ELIGIBLE_REFERENCE')
            ratings = self._ratings({(x['candidate_id'], x['approval_binding']) for x in entries},
                                    _snapshot=snapshot)

            def quality(entry):
                value = entry['quality']['metrics'].get('ranking_heuristic')
                return max(0.0, min(1.0, value)) if _number(value) else 0.0

            def rank(entry):
                return (-quality(entry), -ratings.get(entry['candidate_id'], 0), entry['candidate_id'])

            compatibility = {x['candidate_id']: _compatibility(x['acoustic_features'], intensity, style)
                             for x in entries}

            def emotion_rank(entry):
                source = self._emotion(entry)[1]
                score = compatibility[entry['candidate_id']]['score']
                return (0 if source == 'human' else 1 if source == 'pseudo' else 2,
                        -quality(entry), -(score if score is not None else 0),
                        -ratings.get(entry['candidate_id'], 0), entry['candidate_id'])

            default = sorted(entries, key=rank)[0]
            selected = self.store.selected(_snapshot=snapshot)
            if selected:
                matches = [x for x in entries if x['candidate_id'] == selected['candidate_id']
                           and x['reference_id'] == selected['reference_id']]
                if matches:
                    default = matches[0]
            matches = [x for x in entries if self._emotion(x)[0] == emotion]
            if not fixed and matches:
                chosen = sorted(matches, key=emotion_rank)[0]
                fallback, reason = False, None
            else:
                chosen, fallback = default, not fixed
                reason = 'FIXED_DEFAULT' if fixed else 'REQUESTED_EMOTION_UNAVAILABLE'
            label, source = self._emotion(chosen)
            neutral_verified = self._emotion(default) == ('neutral', 'human')
            conditioned = not fixed and bool(matches)
            ranking = sorted(matches if conditioned else entries, key=emotion_rank if conditioned else rank)
            ordinal = len(ranking) - next(i for i, x in enumerate(ranking)
                                         if x['candidate_id'] == chosen['candidate_id'])
            conditioning = dict(compatibility[chosen['candidate_id']])
            conditioning.update(used_in_ranking=conditioned and conditioning['score'] is not None,
                                scope='same-emotion-source-quality-tie-break',
                                bypass_reason=None if conditioned else 'DEFAULT_REFERENCE_PRESERVED')
            # Last check covers revocation while rankings/ratings were being read.
            ref = self.store.reference(chosen['candidate_id'], chosen['approval_binding'])
            require(ref['reference_id'] == chosen['reference_id'], 'REFERENCE_BANK_STALE')
            return {'candidate_id': chosen['candidate_id'], 'reference_id': ref['reference_id'],
                    'approval_binding': ref['approval_binding'], 'requested_emotion': str(emotion),
                    'reference_emotion': label, 'emotion_source': source,
                    'fallback': fallback, 'fallback_reason': reason, 'fixed': fixed,
                    'rank_score': ordinal, 'rank_score_kind': 'ordinal_within_current_selection_pool',
                    'rank_descriptors': {'quality_heuristic': quality(chosen),
                        'compatibility_heuristic': conditioning['score'] if conditioned else None,
                        'listening_rating': ratings.get(chosen['candidate_id'])},
                    'selection_conditioning': conditioning,
                    'baseline_neutral_verified': neutral_verified,
                    'reference_neutral_verified': (label, source) == ('neutral', 'human'),
                    'neutral_verified': (label, source) == ('neutral', 'human'),
                    'intensity': float(intensity), 'voice_style_applied': False,
                    'emotion_control_verified': False, 'calibrated': False}

    def resolve(self, selection):
        """Worker-only private Paths; revalidate bank AND current approval/export hashes."""
        require(isinstance(selection, dict), 'REFERENCE_SELECTION_INVALID')
        cid = identifier(selection.get('candidate_id'))
        stamp = selection.get('approval_binding')
        require(isinstance(stamp, str) and re.fullmatch(r'[a-f0-9]{64}', stamp), 'REFERENCE_SELECTION_INVALID')
        with self.store.lock:
            config = self.store.config()
            bank = self._load(config)
            require(bank.get('quality_settings_sha256') == binding(config.get('quality', {})),
                    'REFERENCE_BANK_STALE')
            # Read only selection metadata here. The canonical reference() below
            # validates its source hash, diarization binding and all candidate WAV
            # hashes itself; calling p.record/_current here would repeat that IO.
            record = read_json(p.record_path(config, self.store.recording))
            require(isinstance(record, dict) and record.get('record_id') == self.store.recording,
                    'REFERENCE_BANK_STALE')
            choice = record.get('speaker_selection') or {}
            require(bank.get('selection_id') == choice.get('selection_id')
                    and bank.get('speaker') == choice.get('speaker') == 'SPEAKER_01',
                    'REFERENCE_BANK_STALE')
            entries = [x for x in bank['entries'] if x['candidate_id'] == cid]
            require(len(entries) == 1, 'REFERENCE_SELECTION_STALE')
            entry = entries[0]
            require(entry.get('approval_binding') == stamp
                    and entry.get('reference_id') == selection.get('reference_id')
                    and entry.get('eligible') is True and entry['quality'].get('pass') is True
                    and entry['human_review'].get('reviewed') is True
                    and entry['auto_checks']['speaker_consistency'].get('pass') is True,
                    'REFERENCE_SELECTION_STALE')
            try:
                ref = self.store.reference(cid, expected_binding=stamp)
            except PrepError as error:
                if str(error) in {'SOURCE_CHANGED', 'CANDIDATE_CHANGED', 'CANDIDATES_STALE',
                                  'DIARIZATION_CHANGED', 'SPEAKER_SELECTION_REQUIRED'}:
                    raise
                raise PrepError('REFERENCE_SELECTION_STALE') from None
            require(ref['reference_id'] == selection.get('reference_id'), 'REFERENCE_SELECTION_STALE')
            require(digest(ref['reference_audio']) == entry.get('audio_sha256'), 'REFERENCE_SELECTION_STALE')
            return ref
