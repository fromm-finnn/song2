"""Staged offline processing. Agent processing requires explicit user authorization;
private audio, transcripts and configuration must never be emitted to chat/logs.
"""
import argparse
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time
import uuid

from .common import (ROOT, PROJECT, MODELS, FORMATS, PrepError, require, quiet, offline,
    local_path, inside, identifier, read_json, write_json, digest, binding, configuration)
from .audio import (probe, decode, save_wav, quality, clean_turns, run_tool, bounded_turns,
                    analysis_audio, reference_audio, play_windows_wav)


def stage_paths(config):
    workspace = config['_workspace']
    return {key: inside(workspace / suffix, workspace) for key, suffix in {
        'raw': 'raw/calls', 'metadata': 'metadata', 'diarization': 'processed/diarization',
        'segments': 'processed/segments', 'transcripts': 'processed/transcripts',
        'references': 'references'}.items()}


def record_path(config, record_id):
    return stage_paths(config)['metadata'] / (identifier(record_id) + '.private.json')


def record(config, record_id):
    data = read_json(record_path(config, record_id))
    source = inside(local_path(data['source'], config['_workspace']), stage_paths(config)['raw'])
    require(source.is_file() and digest(source) == data['source_sha256'], 'SOURCE_CHANGED')
    data['_source'] = source
    return data


def update_record(config, data):
    write_json(record_path(config, data['record_id']), {k: v for k, v in data.items() if not k.startswith('_')})


def inspect_calls(config):
    paths = stage_paths(config)
    require(paths['raw'].is_dir(), 'RAW_CALLS_DIRECTORY_REQUIRED')
    index_path = paths['metadata'] / 'index.private.json'
    index = read_json(index_path) if index_path.exists() else {}
    reports = []
    # Non-recursive: do not accidentally traverse unrelated personal directories.
    for path in sorted(paths['raw'].iterdir()):
        if path.suffix.lower() not in FORMATS:
            continue
        inside(path, paths['raw'])
        if not path.is_file():
            continue
        relative = str(path.relative_to(config['_workspace']))
        sha = digest(path)
        key = binding([relative, sha])
        if key not in index:
            info = probe(path, config)
            record_id = uuid.uuid4().hex
            data = {'record_id': record_id, 'source': relative, 'source_sha256': sha,
                    'media': info, 'speaker_selection': None}
            update_record(config, data)
            # Channel samples are NOT claimed to identify or isolate people.
            for channel in range(info['channels']):
                audio, rate = reference_audio(path, config, start=0, end=min(10, info['duration_s']), channel=channel)
                save_wav(paths['segments'] / record_id / ('channel_' + str(channel) + '.wav'), audio, rate)
            index[key] = record_id
            write_json(index_path, index)
        data = record(config, index[key])
        reports.append({'record_id': identifier(data['record_id']), 'duration_s': float(data['media']['duration_s']),
                        'channels': int(data['media']['channels'])})
    return {'recordings': len(reports), 'items': reports}


def verify_model(kind):
    folder = MODELS / kind
    require((folder / 'verified.json').is_file(), 'MODEL_NOT_DOWNLOADED')
    manifest = read_json(folder / 'verified.json')
    from .download import SNAPSHOTS
    repo, revision, expected = SNAPSHOTS[kind]
    require(manifest['repo'] == repo and manifest['revision'] == revision and
            {x['file'] for x in manifest['files']} == set(expected), 'MODEL_MANIFEST_INVALID')
    for item in manifest['files']:
        file = inside(folder / item['file'], folder)
        require(file.stat().st_size == item['bytes'] and digest(file) == item['sha256'], 'MODEL_HASH_MISMATCH')
    return folder


def diarize(config, record_id, channel=None, confirmed=False):
    data = record(config, record_id)
    require(channel is None or (confirmed and data['media']['channels'] == 2 and channel in (0, 1)),
            'ISOLATED_CHANNEL_CONFIRMATION_REQUIRED')
    folder = verify_model('diarization')
    # Imports, model creation and inference stay in this one stage process.
    with quiet():
        import numpy as np
        import torch
        from pyannote.audio import Pipeline
        require(torch.cuda.is_available(), 'CUDA_REQUIRED')
        audio = analysis_audio(data['_source'], config, channel=channel)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        pipeline = Pipeline.from_pretrained(str(folder), token=False)
        # Public batch-size controls; keep 8GB hardware below the upstream batch=32 peak.
        pipeline.segmentation_batch_size = int(config.get('segmentation_batch_size', 2))
        pipeline.embedding_batch_size = int(config.get('embedding_batch_size', 4))
        pipeline.to(torch.device('cuda:0'))
        torch.cuda.synchronize()
        loading = time.perf_counter() - started
        started = time.perf_counter()
        output = pipeline({'waveform': torch.from_numpy(audio[np.newaxis, :]), 'sample_rate': 16000},
            num_speakers=1 if channel is not None else int(config.get('num_speakers', 2)))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        annotation = output.speaker_diarization
        turns = [{'start': float(segment.start), 'end': float(segment.end), 'speaker': str(speaker)}
                 for segment, _, speaker in annotation.itertracks(yield_label=True)]
        metrics = {'model_loading_s': loading, 'inference_s': elapsed, 'device': 'cuda:0',
                   'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
                   'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
                   'segmentation_batch_size': pipeline.segmentation_batch_size,
                   'embedding_batch_size': pipeline.embedding_batch_size,
                   'dtype': str(next(pipeline._segmentation.model.parameters()).dtype)}
        del output, pipeline
        torch.cuda.empty_cache()
    if config.get('_synthetic'):
        write_json(config['_workspace'] / 'synthetic_bounds.json', {'duration_s': data['media']['duration_s'],
            'turns': turns, 'metrics': metrics})
    turns, clipped = bounded_turns(turns, data['media']['duration_s'])
    metrics['bounded_frame_intervals'] = clipped
    require(all(0 <= turn['start'] < turn['end'] <= data['media']['duration_s']
        and math.isfinite(turn['end']) for turn in turns), 'DIARIZATION_INVALID')
    paths = stage_paths(config)
    result = {'record_id': record_id, 'turns': turns, 'metrics': metrics, 'channel': channel,
              'overlap_policy': 'regular_annotation_not_exclusive'}
    write_json(paths['diarization'] / (record_id + '.private.json'), result)
    data.update(speaker_selection=None, diarization_sha256=binding(result))
    update_record(config, data)
    # Prefer a non-overlapping sample; no identity is inferred.
    speakers = sorted({x['speaker'] for x in turns})
    for speaker in speakers:
        require(re.fullmatch(r'SPEAKER_\d{2}', speaker), 'SPEAKER_ID_INVALID')
        choices = clean_turns(turns, speaker, {'min_seconds': 1, 'max_seconds': 10,
                                              'boundary_padding_seconds': 0})
        if not choices:
            continue
        start, end = max(choices, key=lambda item: item[1] - item[0])
        sample = paths['segments'] / record_id / (speaker + '_' + uuid.uuid4().hex + '.wav')
        audio, rate = reference_audio(data['_source'], config, start=start, end=end, channel=channel)
        save_wav(sample, audio, rate)
        result.setdefault('representatives', {})[speaker] = str(sample.relative_to(config['_workspace']))
    # Selection binds the final diarization including representatives.
    write_json(paths['diarization'] / (record_id + '.private.json'), result)
    data['diarization_sha256'] = binding(result)
    update_record(config, data)
    return {'speakers': speakers, 'turns': len(turns), **metrics}


def diarization(config, data):
    value = read_json(stage_paths(config)['diarization'] / (data['record_id'] + '.private.json'))
    require(binding(value) == data.get('diarization_sha256'), 'DIARIZATION_CHANGED')
    return value


def select(config, record_id, speaker, listened):
    data = record(config, record_id)
    result = diarization(config, data)
    require(listened is True and speaker in {x['speaker'] for x in result['turns']},
            'SPEAKER_LISTENING_CONFIRMATION_REQUIRED')
    data['speaker_selection'] = {'speaker': speaker, 'diarization_sha256': binding(result),
                                 'selection_id': uuid.uuid4().hex}
    update_record(config, data)
    return {'selected': True}


def selected(config, data):
    result = diarization(config, data)
    choice = data.get('speaker_selection')
    require(choice and choice['diarization_sha256'] == binding(result), 'SPEAKER_SELECTION_REQUIRED')
    return result, choice


def turn_filter_statistics(turns, speaker, settings):
    """Count existing clean_turns policy, without changing its decisions.

    Exclusive rejection order matches clean_turns: other-speaker overlap first,
    then unpadded turn duration. Unique padded intervals are counted separately.
    """
    stats = dict.fromkeys(('target_turns', 'overlap_rejected_turns',
                          'duration_rejected_turns', 'nonoverlap_duration_eligible_turns'), 0)
    for turn in turns:
        if turn['speaker'] != speaker:
            continue
        stats['target_turns'] += 1
        start, end = float(turn['start']), float(turn['end'])
        if any(other['speaker'] != speaker and min(end, other['end']) > max(start, other['start'])
               for other in turns):
            stats['overlap_rejected_turns'] += 1
        elif not settings.get('min_seconds', 3) <= end - start <= settings.get('max_seconds', 10):
            stats['duration_rejected_turns'] += 1
        else:
            stats['nonoverlap_duration_eligible_turns'] += 1
    return stats


def extract(config, record_id):
    started = time.perf_counter()
    data = record(config, record_id)
    result, choice = selected(config, data)
    paths = stage_paths(config)
    settings = config.get('quality', {})
    candidates = []
    statistics = turn_filter_statistics(result['turns'], choice['speaker'], settings)
    intervals = clean_turns(result['turns'], choice['speaker'], settings)
    statistics.update(unique_intervals_examined=len(intervals), quality_rejected_intervals=0,
                      quality_rejection_reasons={})
    for start, end in intervals:
        end = min(end, data['media']['duration_s'])
        audio, rate = reference_audio(data['_source'], config, start=start, end=end,
                                     channel=result['channel'], max_rate=96000)
        metrics, rejected = quality(audio, rate, settings)
        if not rejected:
            candidates.append((metrics['ranking_heuristic'], start, end, audio, metrics, rate))
        else:
            statistics['quality_rejected_intervals'] += 1
            for reason in rejected:
                reasons = statistics['quality_rejection_reasons']
                reasons[reason] = reasons.get(reason, 0) + 1
    chosen = sorted(candidates, key=lambda item: (-item[0], item[1]))[:int(config.get('max_candidates', 20))]
    entries = []
    for _, start, end, audio, metrics, rate in chosen:
        candidate_id = uuid.uuid4().hex
        path = paths['segments'] / record_id / (candidate_id + '.wav')
        encoding = save_wav(path, audio, rate)
        entries.append({'candidate_id': candidate_id, 'record_id': record_id,
            'audio': str(path.relative_to(config['_workspace'])), 'audio_sha256': digest(path),
            'start': start, 'end': end, 'quality': metrics,
            'sample_rate': rate, 'encoding': encoding,
            'selection_id': choice['selection_id'], 'source_sha256': data['source_sha256'],
            'quality_settings_sha256': binding(settings)})
    active = paths['metadata'] / (record_id + '.candidates.private.json')
    review = review_path(config, record_id)
    original_asr = paths['transcripts'] / (record_id + '.asr.private.json')
    extraction_report = paths['metadata'] / (record_id + '.extraction.private.json')
    if active.exists() or review.exists() or original_asr.exists():
        archive = inside(paths['metadata'] / 'archive' / uuid.uuid4().hex, config['_workspace'])
        archive.mkdir(parents=True, exist_ok=False)
        for source, name in ((active, 'candidates.private.json'), (review, 'review.private.json'),
                             (original_asr, 'asr.private.json'),
                             (extraction_report, 'extraction.private.json')):
            source = inside(source, config['_workspace'])
            if source.exists():
                target = inside(archive / name, config['_workspace'])
                # Only derived metadata moves; raw recordings and old WAVs stay put.
                source.rename(target)
    write_json(active, entries)
    statistics.update(quality_pass_intervals=len(candidates),
                      ranked_limit_dropped=len(candidates) - len(entries))
    report = {'candidates': len(entries), 'eligible_turns': len(candidates),
              'filter_statistics': statistics, 'extraction_s': time.perf_counter() - started}
    write_json(extraction_report, report)
    return report


def candidates(config, record_id):
    data = record(config, record_id)
    _, choice = selected(config, data)
    return _validated_candidates(config, record_id, data, choice, stage_paths(config))


def _validated_candidates(config, record_id, data, choice, paths):
    """Shared full candidate gate; paths belong to this validation call only."""
    entries = read_json(paths['metadata'] / (record_id + '.candidates.private.json'))
    for item in entries:
        require(item['selection_id'] == choice['selection_id'] and
            item['source_sha256'] == data['source_sha256'] and
            item['quality_settings_sha256'] == binding(config.get('quality', {})), 'CANDIDATES_STALE')
        path = inside(local_path(item['audio'], config['_workspace']), paths['segments'])
        require(digest(path) == item['audio_sha256'], 'CANDIDATE_CHANGED')
        item['_audio'] = path
    return entries


def review_path(config, record_id):
    return stage_paths(config)['transcripts'] / (identifier(record_id) + '.review.private.json')


def transcribe(config, record_id):
    require(not review_path(config, record_id).exists(), 'REVIEW_ALREADY_EXISTS')
    original_asr = stage_paths(config)['transcripts'] / (record_id + '.asr.private.json')
    require(not original_asr.exists(), 'ASR_ALREADY_EXISTS_REEXTRACT_REQUIRED')
    entries = candidates(config, record_id)
    require(entries, 'NO_CANDIDATES')
    folder = verify_model('asr')
    with quiet():
        from faster_whisper import WhisperModel
        started = time.perf_counter()
        model = WhisperModel(str(folder), device='cpu', compute_type='int8',
            cpu_threads=4, num_workers=1, local_files_only=True)
        loading = time.perf_counter() - started
        actual_compute_type = model.model.compute_type
        reviews = []
        started = time.perf_counter()
        for entry in entries:
            utterances, info = model.transcribe(str(entry['_audio']), language='ko', task='transcribe',
                beam_size=5, vad_filter=False, condition_on_previous_text=False)
            utterances = list(utterances)  # Actual inference is lazy.
            reviews.append({'candidate_id': entry['candidate_id'], 'audio_sha256': entry['audio_sha256'],
                'transcript': ''.join(x.text for x in utterances).strip(),
                'asr_transcript': ''.join(x.text for x in utterances).strip(),
                'asr_segments': [{'start': x.start, 'end': x.end, 'avg_logprob': x.avg_logprob,
                    'no_speech_prob': x.no_speech_prob} for x in utterances],
                'listened': False, 'transcript_verified': False, 'single_speaker_verified': False,
                'complete_sentence_verified': False, 'noise_acceptable': False,
                'no_private_information': False, 'exclude': False})
        elapsed = time.perf_counter() - started
        del model
    # Preserve prior manual edits; rerunning ASR writes a NEW review version.
    destination = review_path(config, record_id)
    require(not destination.exists(), 'REVIEW_ALREADY_EXISTS')
    report = {'record_id': record_id, 'candidates': reviews,
        'metrics': {'model_loading_s': loading, 'inference_s': elapsed, 'device': 'cpu',
                    'compute_type': actual_compute_type}}
    write_json(original_asr, report, exclusive=True)
    write_json(destination, report, exclusive=True)
    return {'transcribed': len(reviews), 'model_loading_s': loading, 'inference_s': elapsed,
            'device': 'cpu', 'compute_type': actual_compute_type}


def approval_payload(config, record_id, candidate_id):
    entries = candidates(config, record_id)
    return _reviewed_payload(config, candidate_id, entries,
                             review_path(config, record_id))


def _reviewed_payload(config, candidate_id, entries, review_file):
    """The same human review/transcript/consent gate for fresh and scoped reads."""
    matches = [item for item in entries if item['candidate_id'] == identifier(candidate_id)]
    require(len(matches) == 1, 'CANDIDATE_UNKNOWN')
    candidate = matches[0]
    review = read_json(review_file)
    matches = [item for item in review['candidates'] if item['candidate_id'] == candidate_id]
    require(len(matches) == 1, 'REVIEW_INVALID')
    item = matches[0]
    required = ('listened', 'transcript_verified', 'single_speaker_verified',
                'complete_sentence_verified', 'noise_acceptable', 'no_private_information')
    require(all(item.get(key) is True for key in required) and item.get('exclude') is False,
            'HUMAN_REVIEW_REQUIRED')
    require(item['audio_sha256'] == candidate['audio_sha256'] and
        isinstance(item.get('transcript'), str) and 1 <= len(item['transcript'].strip()) <= 2000,
        'TRANSCRIPT_INVALID')
    consent = config['consent']
    require(all(consent.get(key) is True for key in ('speaker_permission', 'rights_holder_permission',
        'voice_cloning_allowed', 'local_processing_allowed', 'reviewed_by_user')), 'CLONING_CONSENT_REQUIRED')
    payload = {'candidate': {k: v for k, v in candidate.items() if not k.startswith('_')},
        'review': item, 'consent': consent}
    return payload, candidate['_audio']


def approve(config, record_id, candidate_id):
    payload, _ = approval_payload(config, record_id, candidate_id)
    write_json(stage_paths(config)['metadata'] / (identifier(candidate_id) + '.approval.private.json'),
        {'binding': binding(payload), 'approved': True})
    return {'approved': True}


def export(config, record_id, candidate_id):
    payload, audio = approval_payload(config, record_id, candidate_id)
    approval = read_json(stage_paths(config)['metadata'] / (identifier(candidate_id) + '.approval.private.json'))
    require(approval.get('approved') is True and approval.get('binding') == binding(payload), 'APPROVAL_STALE')
    destination = stage_paths(config)['references'] / uuid.uuid4().hex
    destination.mkdir(parents=True, exist_ok=False)
    target = destination / 'reference.wav'
    shutil.copyfile(audio, target)
    require(digest(target) == payload['candidate']['audio_sha256'], 'EXPORT_HASH_MISMATCH')
    template = read_json(PROJECT / 'local_tts' / 'session.example.json')
    template.update(reference_audio_path='./reference.wav',
        reference_transcript=payload['review']['transcript'].strip(),
        language='Korean', output_path='./generated')
    template['consent'] = {key: config['consent'][key] for key in template['consent'] if key != 'publication_allowed'}
    template['consent']['publication_allowed'] = False
    write_json(destination / 'session.private.json', template, exclusive=True)
    write_json(destination / 'provenance.private.json', payload, exclusive=True)
    return {'exported': True, 'reference_id': destination.name}


def representative_intervals(result):
    """Same single-turn policy as the original representative selection; no joining."""
    values = {}
    for speaker in sorted({turn['speaker'] for turn in result['turns']}):
        require(re.fullmatch(r'SPEAKER_\d{2}', speaker), 'SPEAKER_ID_INVALID')
        choices = clean_turns(result['turns'], speaker, {'min_seconds': 1, 'max_seconds': 10,
                                                       'boundary_padding_seconds': 0})
        if choices:
            values[speaker] = max(choices, key=lambda item: item[1] - item[0])
    return values


def preview_path(config, record_id):
    return stage_paths(config)['metadata'] / (identifier(record_id) + '.previews.private.json')


def refresh_previews(config, record_id):
    """Read existing diarization; create NEW WAVs and a separate playback manifest.

    No model load, diarization/record/selection rewrite, old WAV overwrite, or ASR.
    """
    data = record(config, record_id)
    result = diarization(config, data)
    speakers = {}
    for speaker, (start, end) in representative_intervals(result).items():
        audio, rate = reference_audio(data['_source'], config, start=start, end=end, channel=result['channel'])
        path = inside(stage_paths(config)['segments'] / record_id / ('preview_' + uuid.uuid4().hex + '.wav'),
                      config['_workspace'])
        encoding = save_wav(path, audio, rate)
        speakers[speaker] = {'audio': str(path.relative_to(config['_workspace'])), 'start': start, 'end': end,
            'audio_sha256': digest(path), 'encoding': encoding}
    require(speakers, 'NO_REPRESENTATIVE_INTERVALS')
    write_json(preview_path(config, record_id), {'record_id': record_id, 'source_sha256': data['source_sha256'],
        'diarization_sha256': binding(result), 'speakers': speakers})
    return {'previews_refreshed': len(speakers), 'diarization_rerun': False,
            'gain_adjusted_previews': sum(x['encoding']['applied_gain'] < 1 for x in speakers.values())}


def play(config, record_id, candidate_id=None, speaker=None, channel=None, player=None):
    # This machine's same-WAV listening test isolates distortion to FFplay.
    # Choose once, before playback; never silently fall back after a failure.
    if player is None:
        player = 'windows' if sys.platform == 'win32' else 'ffplay'
    require(player in ('ffplay', 'windows'), 'PLAYER_INVALID')
    paths = stage_paths(config)
    if candidate_id:
        matches = [x for x in candidates(config, record_id) if x['candidate_id'] == identifier(candidate_id)]
        require(len(matches) == 1, 'CANDIDATE_UNKNOWN')
        path = matches[0]['_audio']
    elif speaker:
        data = record(config, record_id)
        value = diarization(config, data)
        manifest_path = preview_path(config, record_id)
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            require(manifest.get('source_sha256') == data['source_sha256'] and
                manifest.get('diarization_sha256') == binding(value), 'PREVIEWS_STALE')
            selected_preview = manifest['speakers'].get(speaker)
            require(selected_preview, 'REPRESENTATIVE_UNAVAILABLE')
            path = inside(local_path(selected_preview['audio'], config['_workspace']), paths['segments'])
            require(digest(path) == selected_preview['audio_sha256'], 'PREVIEW_CHANGED')
        else:
            path = inside(local_path(value.get('representatives', {}).get(speaker), config['_workspace']), paths['segments'])
    else:
        require(channel in (0, 1), 'CHANNEL_INVALID')
        record(config, record_id)
        path = inside(paths['segments'] / identifier(record_id) / ('channel_' + str(channel) + '.wav'), paths['segments'])
    if player == 'windows':
        play_windows_wav(path)
    else:
        run_tool(config['ffplay'], ['-nodisp', '-autoexit', '-v', 'quiet', '-protocol_whitelist', 'file', path])
    return {'playback_finished': True, 'player': player}


class SafeParser(argparse.ArgumentParser):
    def error(self, message):
        raise PrepError('ARGUMENT_INVALID')


def main(argv=None):
    try:
        offline()
        parser = SafeParser(description=__doc__)
        parser.add_argument('stage', choices=['inspect', 'diarize', 'select', 'extract', 'asr',
            'review', 'approve', 'reject', 'export', 'play', 'refresh-previews'])
        parser.add_argument('--config', type=Path, required=True)
        parser.add_argument('--synthetic', action='store_true', help='Only generated formant fixtures under outputs/fixtures')
        parser.add_argument('--recording')
        parser.add_argument('--speaker')
        parser.add_argument('--candidate')
        parser.add_argument('--channel', type=int, choices=[0, 1])
        parser.add_argument('--player', choices=['ffplay', 'windows'], default=None,
                            help='Default: windows on Windows, ffplay elsewhere; no automatic fallback')
        parser.add_argument('--listened', action='store_true')
        parser.add_argument('--isolated-channel-confirmed', action='store_true')
        args = parser.parse_args(argv)
        config = configuration(args.config, args.synthetic)
        if args.stage == 'inspect':
            result = inspect_calls(config)
        else:
            rid = identifier(args.recording)
            if args.stage == 'diarize':
                result = diarize(config, rid, args.channel, args.isolated_channel_confirmed)
            elif args.stage == 'select':
                result = select(config, rid, args.speaker, args.listened)
            elif args.stage == 'extract':
                result = extract(config, rid)
            elif args.stage == 'asr':
                result = transcribe(config, rid)
            elif args.stage == 'review':
                entries = candidates(config, rid)
                # Transcripts remain in the private review file, never stdout.
                keys = ('duration_s', 'sample_peak', 'clipping_fraction', 'rms_dbfs',
                        'silence_frame_fraction', 'noise_flatness_heuristic', 'ranking_heuristic')
                result = {'candidates': [{'candidate_id': identifier(x['candidate_id']),
                    **{key: float(x['quality'][key]) for key in keys}} for x in entries],
                          'review_file_ready': review_path(config, rid).is_file()}
            elif args.stage == 'approve':
                result = approve(config, rid, args.candidate)
            elif args.stage == 'reject':
                review = read_json(review_path(config, rid))
                match = [x for x in review['candidates'] if x['candidate_id'] == identifier(args.candidate)]
                require(len(match) == 1, 'CANDIDATE_UNKNOWN')
                match[0]['exclude'] = True
                write_json(review_path(config, rid), review)
                result = {'rejected': True}
            elif args.stage == 'export':
                result = export(config, rid, args.candidate)
            elif args.stage == 'refresh-previews':
                result = refresh_previews(config, rid)
            else:
                result = play(config, rid, args.candidate, args.speaker, args.channel, args.player)
        print(json.dumps(result, allow_nan=False), flush=True)
        return 0
    except PrepError as error:
        print(json.dumps({'error': str(error)}), flush=True)
    except KeyboardInterrupt:
        print('{"error":"INTERRUPTED"}', flush=True)
    except Exception as error:
        code = 'CUDA_OOM' if type(error).__name__ in {'OutOfMemoryError', 'CUDAOutOfMemoryError'} else 'PROCESSING_FAILED'
        print(json.dumps({'error': code}), flush=True)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
