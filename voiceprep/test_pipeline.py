"""No personal input: fabricated audio, transcripts, metadata, sockets denied in child."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import uuid

from voiceprep.common import (ROOT, PROJECT, PrepError, configuration, write_json,
    read_json, digest, binding, local_path, identifier)
from voiceprep.audio import clean_turns, quality, probe, decode, save_wav, bounded_turns
from voiceprep import pipeline as p


class PureTests(unittest.TestCase):
    def test_missing_model_does_not_download(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(p, 'MODELS', Path(folder)):
            with self.assertRaisesRegex(PrepError, 'MODEL_NOT_DOWNLOADED'):
                p.verify_model('diarization')

    def test_unc_config_rejected_before_resolve_or_read(self):
        with patch.object(Path, 'resolve', side_effect=AssertionError('must_not_resolve_network')):
            with self.assertRaises(PrepError):
                configuration('\\\\example.invalid\\share\\config.json')

    def test_nested_reparse_destination_rejected(self):
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as outside:
            link = Path(folder) / 'nested'
            # Simulate lstat evidence: no symlink creation/admin permission required.
            original = os.lstat
            def mocked(path, *args, **kwargs):
                if Path(path) == link:
                    from types import SimpleNamespace
                    return SimpleNamespace(st_mode=0o120777, st_file_attributes=1024)
                return original(path, *args, **kwargs)
            with patch('os.lstat', side_effect=mocked):
                with self.assertRaises(PrepError):
                    local_path(str(link / 'new.wav'), Path.cwd())

    def test_download_bad_argument_does_not_echo(self):
        result = subprocess.run([sys.executable, '-m', 'voiceprep.download', 'private-secret-placeholder'],
            cwd=PROJECT, capture_output=True)
        self.assertNotIn(b'private-secret-placeholder', result.stdout + result.stderr)

    def test_observed_pyannote_frame_tail_bounded_to_real_audio(self):
        turns, clipped = bounded_turns([
            {'start': 31.92471875, 'end': 36.75096875, 'speaker': 'SPEAKER_01'},
            {'start': 36.88596875, 'end': 36.97034375, 'speaker': 'SPEAKER_01'}], 36.67619)
        self.assertEqual(turns, [{'start': 31.92471875, 'end': 36.67619, 'speaker': 'SPEAKER_01'}])
        self.assertEqual(clipped, 2)

    def test_local_paths(self):
        for value in ('https://example.invalid/a.wav', '//server/x', '\\\\server\\x', 'a.wav:ads', ''):
            with self.assertRaises(PrepError):
                local_path(value, Path.cwd())

    def test_id_validation(self):
        self.assertEqual(identifier('a' * 32), 'a' * 32)
        for value in ('../private', None, 'SPEAKER_00', 'a' * 33):
            with self.assertRaises(PrepError):
                identifier(value)

    def test_consent_before_audio_access(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / 'config.private.json'
            write_json(file, {'workspace': 'notthere', 'consent': {}})
            with self.assertRaisesRegex(PrepError, 'ANALYSIS_CONSENT_REQUIRED'):
                configuration(file)

    def test_raw_project_config_rejected(self):
        with self.assertRaisesRegex(PrepError, 'PRIVATE_CONFIG_OUTSIDE_PROJECT_REQUIRED'):
            configuration(ROOT / 'config.example.json')

    def test_overlapping_turn_rejected_not_split(self):
        turns = [{'start': 0, 'end': 6, 'speaker': 'SPEAKER_00'},
                 {'start': 3, 'end': 4, 'speaker': 'SPEAKER_01'},
                 {'start': 7, 'end': 11, 'speaker': 'SPEAKER_00'}]
        self.assertEqual(clean_turns(turns, 'SPEAKER_00', {'boundary_padding_seconds': 0}), [(7, 11)])

    def test_padding_does_not_cross_other_speaker(self):
        turns = [{'start': 0, 'end': 1, 'speaker': 'SPEAKER_01'},
                 {'start': 1, 'end': 5, 'speaker': 'SPEAKER_00'},
                 {'start': 5, 'end': 6, 'speaker': 'SPEAKER_01'}]
        self.assertEqual(clean_turns(turns, 'SPEAKER_00', {'boundary_padding_seconds': 0.2}), [(1, 5)])

    def test_long_turn_not_arbitrarily_sliced(self):
        self.assertEqual(clean_turns([{'start': 0, 'end': 30, 'speaker': 'SPEAKER_00'}],
            'SPEAKER_00', {}), [])

    def test_quality_silence_and_clipping(self):
        import numpy as np
        for audio, reason in ((np.zeros(64000), 'SILENCE'), (np.ones(64000), 'CLIPPING')):
            metrics, reasons = quality(audio, 16000, {})
            self.assertIn(reason, reasons)
            self.assertNotIn('snr', metrics)

    def test_network_denial_in_child(self):
        code = "from voiceprep.common import offline; offline(); import socket; socket.getaddrinfo('example.invalid',443)"
        result = subprocess.run([sys.executable, '-c', code], cwd=PROJECT, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'NETWORK_DISABLED', result.stderr)

    def test_cli_invalid_argument_redacted(self):
        result = subprocess.run([sys.executable, '-m', 'voiceprep.pipeline', '--private-text-should-not-echo'],
                                cwd=PROJECT, capture_output=True)
        self.assertNotIn(b'private-text-should-not-echo', result.stdout + result.stderr)
        self.assertIn(b'ARGUMENT_INVALID', result.stdout)


class ExportTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.workspace = Path(self.temporary.name).resolve()
        self.config = json.loads((ROOT / 'config.example.json').read_text(encoding='utf-8'))
        self.config['_workspace'] = self.workspace
        self.config['consent'] = {key: True for key in ('all_parties_analysis_permission', 'speaker_permission',
            'rights_holder_permission', 'voice_cloning_allowed', 'local_processing_allowed', 'reviewed_by_user')}
        self.config['consent'].update(scope='local_research', evidence_note='fabricated unit-test permission',
                                      publication_allowed=False)
        paths = p.stage_paths(self.config)
        raw = paths['raw'] / 'fabricated.wav'
        save_wav(raw, 0.1 * np.sin(np.arange(64000) * 0.1), 16000)
        self.rid = uuid.uuid4().hex
        self.cid = uuid.uuid4().hex
        self.record = {'record_id': self.rid, 'source': str(raw.relative_to(self.workspace)),
            'source_sha256': digest(raw), 'media': probe(raw, self.config)}
        result = {'turns': [{'start': 0, 'end': 4, 'speaker': 'SPEAKER_00'}], 'channel': None}
        self.record['diarization_sha256'] = binding(result)
        self.record['speaker_selection'] = {'speaker': 'SPEAKER_00', 'diarization_sha256': binding(result),
                                            'selection_id': 'dummy-selection'}
        p.update_record(self.config, self.record)
        write_json(paths['diarization'] / (self.rid + '.private.json'), result)
        audio = paths['segments'] / self.rid / (self.cid + '.wav')
        save_wav(audio, decode(raw, self.config), 16000)
        self.candidate = {'candidate_id': self.cid, 'audio': str(audio.relative_to(self.workspace)),
            'audio_sha256': digest(audio), 'selection_id': 'dummy-selection',
            'source_sha256': digest(raw), 'quality_settings_sha256': binding(self.config.get('quality', {}))}
        write_json(paths['metadata'] / (self.rid + '.candidates.private.json'), [self.candidate])
        self.review = {'record_id': self.rid, 'candidates': [{'candidate_id': self.cid,
            'audio_sha256': digest(audio), 'transcript': '가짜 테스트 문장입니다.', 'exclude': False,
            **dict.fromkeys(('listened', 'transcript_verified', 'single_speaker_verified',
                'complete_sentence_verified', 'noise_acceptable', 'no_private_information'), True)}]}
        write_json(p.review_path(self.config, self.rid), self.review)

    def test_unapproved_export_rejected(self):
        with self.assertRaises(FileNotFoundError):
            p.export(self.config, self.rid, self.cid)

    def test_approved_export_compatible_shape(self):
        p.approve(self.config, self.rid, self.cid)
        result = p.export(self.config, self.rid, self.cid)
        file = p.stage_paths(self.config)['references'] / result['reference_id'] / 'session.private.json'
        saved = read_json(file)
        expected = read_json(PROJECT / 'local_tts' / 'session.example.json')
        self.assertEqual(set(saved), set(expected))
        self.assertEqual(saved['language'], 'Korean')
        self.assertFalse(saved['consent']['publication_allowed'])
        self.assertEqual(saved['reference_transcript'], self.review['candidates'][0]['transcript'])

    def test_transcript_edit_invalidates_approval(self):
        p.approve(self.config, self.rid, self.cid)
        self.review['candidates'][0]['transcript'] = '수정한 가짜 문장입니다.'
        write_json(p.review_path(self.config, self.rid), self.review)
        with self.assertRaisesRegex(PrepError, 'APPROVAL_STALE'):
            p.export(self.config, self.rid, self.cid)

    def test_privacy_rejection(self):
        self.review['candidates'][0]['no_private_information'] = False
        write_json(p.review_path(self.config, self.rid), self.review)
        with self.assertRaisesRegex(PrepError, 'HUMAN_REVIEW_REQUIRED'):
            p.approve(self.config, self.rid, self.cid)

    def test_reject_revokes_export(self):
        p.approve(self.config, self.rid, self.cid)
        self.review['candidates'][0]['exclude'] = True
        write_json(p.review_path(self.config, self.rid), self.review)
        with self.assertRaises(PrepError):
            p.export(self.config, self.rid, self.cid)

    def test_revoked_cloning_consent(self):
        self.config['consent']['voice_cloning_allowed'] = False
        with self.assertRaisesRegex(PrepError, 'CLONING_CONSENT_REQUIRED'):
            p.approve(self.config, self.rid, self.cid)

    def test_changed_selection(self):
        p.select(self.config, self.rid, 'SPEAKER_00', True)
        with self.assertRaisesRegex(PrepError, 'CANDIDATES_STALE'):
            p.approve(self.config, self.rid, self.cid)

    def test_select_requires_listening(self):
        with self.assertRaisesRegex(PrepError, 'SPEAKER_LISTENING_CONFIRMATION_REQUIRED'):
            p.select(self.config, self.rid, 'SPEAKER_00', False)

    def test_raw_mutation_detected(self):
        source = p.record(self.config, self.rid)['_source']
        with source.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(PrepError, 'SOURCE_CHANGED'):
            p.candidates(self.config, self.rid)

    def test_candidate_mutation_detected(self):
        candidate = self.workspace / self.candidate['audio']
        with candidate.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(PrepError, 'CANDIDATE_CHANGED'):
            p.candidates(self.config, self.rid)

    def test_original_hash_unchanged(self):
        p.approve(self.config, self.rid, self.cid)
        p.export(self.config, self.rid, self.cid)
        p.record(self.config, self.rid)  # Verifies same original digest.

    def test_preview_refresh_preserves_diarization_selection_and_old_audio(self):
        before_record = digest(p.record_path(self.config, self.rid))
        diarization_path = p.stage_paths(self.config)['diarization'] / (self.rid + '.private.json')
        before_diarization = digest(diarization_path)
        old_audio = self.workspace / self.candidate['audio']
        old_hash = digest(old_audio)
        with patch.object(p, 'verify_model', side_effect=AssertionError('no_model_loading')):
            result = p.refresh_previews(self.config, self.rid)
        self.assertEqual(result['previews_refreshed'], 1)
        self.assertEqual(digest(p.record_path(self.config, self.rid)), before_record)
        self.assertEqual(digest(diarization_path), before_diarization)
        self.assertEqual(digest(old_audio), old_hash)
        with patch.object(p, 'run_tool') as playback:
            p.play(self.config, self.rid, speaker='SPEAKER_00', player='ffplay')
        played = playback.call_args.args[1][-1]
        self.assertNotEqual(played, old_audio)
        self.assertTrue(played.name.startswith('preview_'))

    def test_stale_repaired_preview_rejected(self):
        p.refresh_previews(self.config, self.rid)
        path = p.preview_path(self.config, self.rid)
        manifest = read_json(path)
        manifest['diarization_sha256'] = 'changed'
        write_json(path, manifest)
        with self.assertRaisesRegex(PrepError, 'PREVIEWS_STALE'):
            p.play(self.config, self.rid, speaker='SPEAKER_00')

    def test_windows_player_routes_same_verified_audio_without_ffplay(self):
        with patch.object(p, 'play_windows_wav') as native, patch.object(p, 'run_tool') as ffplay:
            result = p.play(self.config, self.rid, candidate_id=self.cid, player='windows')
        native.assert_called_once_with(self.workspace / self.candidate['audio'])
        ffplay.assert_not_called()
        self.assertEqual(result, {'playback_finished': True, 'player': 'windows'})

    def test_default_player_on_windows_avoids_ffplay(self):
        from types import SimpleNamespace
        with patch.object(p, 'sys', SimpleNamespace(platform='win32')), patch.object(
                p, 'play_windows_wav') as native, patch.object(p, 'run_tool') as ffplay:
            result = p.play(self.config, self.rid, candidate_id=self.cid)
        native.assert_called_once_with(self.workspace / self.candidate['audio'])
        ffplay.assert_not_called()
        self.assertEqual(result['player'], 'windows')

    def test_default_player_elsewhere_remains_ffplay(self):
        from types import SimpleNamespace
        with patch.object(p, 'sys', SimpleNamespace(platform='linux')), patch.object(
                p, 'play_windows_wav') as native, patch.object(p, 'run_tool') as ffplay:
            result = p.play(self.config, self.rid, candidate_id=self.cid)
        native.assert_not_called()
        self.assertEqual(ffplay.call_args.args[0], self.config['ffplay'])
        self.assertEqual(result['player'], 'ffplay')

    def test_native_failure_does_not_fallback_to_distorted_ffplay(self):
        from types import SimpleNamespace
        with patch.object(p, 'sys', SimpleNamespace(platform='win32')), patch.object(
                p, 'play_windows_wav', side_effect=PrepError('WINDOWS_PLAYBACK_FAILED')), patch.object(
                p, 'run_tool') as ffplay:
            with self.assertRaisesRegex(PrepError, '^WINDOWS_PLAYBACK_FAILED$'):
                p.play(self.config, self.rid, candidate_id=self.cid)
        ffplay.assert_not_called()

    def test_cli_without_player_uses_platform_default(self):
        from types import SimpleNamespace
        with patch.object(p, 'configuration', return_value=self.config), patch.object(
                p, 'offline'), patch.object(p, 'sys', SimpleNamespace(platform='win32')), patch.object(
                p, 'play_windows_wav') as native, patch.object(p, 'run_tool') as ffplay, contextlib.redirect_stdout(io.StringIO()) as output:
            code = p.main(['play', '--config', 'not-read.private.json', '--recording', self.rid,
                           '--candidate', self.cid])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())['player'], 'windows')
        native.assert_called_once()
        ffplay.assert_not_called()

    def test_unknown_player_is_rejected_before_private_read(self):
        with patch.object(p, 'record', side_effect=AssertionError('must_not_read')):
            with self.assertRaisesRegex(PrepError, '^PLAYER_INVALID$'):
                p.play(self.config, self.rid, speaker='SPEAKER_00', player='unknown')

    def test_representative_is_one_turn_not_concatenated(self):
        result = {'turns': [{'start': 0, 'end': 2, 'speaker': 'SPEAKER_00'},
                            {'start': 4, 'end': 8, 'speaker': 'SPEAKER_00'}]}
        self.assertEqual(p.representative_intervals(result)['SPEAKER_00'], (4, 8))

    def test_reextract_archives_review_and_allows_new_asr_review(self):
        p.extract(self.config, self.rid)
        self.assertFalse(p.review_path(self.config, self.rid).exists())
        archives = list((self.workspace / 'metadata' / 'archive').glob('*/review.private.json'))
        self.assertEqual(len(archives), 1)
        self.assertEqual(read_json(archives[0]), self.review)

    def test_extraction_statistics_preserve_filter_and_source(self):
        source = self.workspace / self.record['source']
        before = digest(source)
        report = p.extract(self.config, self.rid)
        stats = report['filter_statistics']
        self.assertEqual(stats['target_turns'], 1)
        self.assertEqual(stats['overlap_rejected_turns'], 0)
        self.assertEqual(stats['duration_rejected_turns'], 0)
        self.assertEqual(stats['unique_intervals_examined'], 1)
        self.assertEqual(stats['quality_pass_intervals'], 1)
        self.assertEqual(stats['quality_rejected_intervals'], 0)
        self.assertEqual(report['candidates'], 1)
        self.assertEqual(digest(source), before)
        stored = read_json(p.stage_paths(self.config)['metadata'] / (self.rid + '.extraction.private.json'))
        self.assertEqual(stored['filter_statistics'], stats)

    def test_filter_statistics_overlap_precedes_duration(self):
        turns = [{'start': 0, 'end': 4, 'speaker': 'SPEAKER_00'},
                 {'start': 2, 'end': 3, 'speaker': 'SPEAKER_01'},
                 {'start': 5, 'end': 6, 'speaker': 'SPEAKER_00'},
                 {'start': 7, 'end': 11, 'speaker': 'SPEAKER_00'},
                 {'start': 12, 'end': 25, 'speaker': 'SPEAKER_00'}]
        stats = p.turn_filter_statistics(turns, 'SPEAKER_00', self.config['quality'])
        self.assertEqual(stats, {'target_turns': 4, 'overlap_rejected_turns': 1,
                                'duration_rejected_turns': 2, 'nonoverlap_duration_eligible_turns': 1})

    def test_quality_rejection_counts_are_multilabel_but_interval_count_is_not(self):
        with patch.object(p, 'quality', return_value=({}, ['SILENCE', 'LOW_LEVEL'])):
            report = p.extract(self.config, self.rid)
        self.assertEqual(report['candidates'], 0)
        stats = report['filter_statistics']
        self.assertEqual(stats['quality_rejected_intervals'], 1)
        self.assertEqual(stats['quality_rejection_reasons'], {'SILENCE': 1, 'LOW_LEVEL': 1})
        self.assertEqual(stats['quality_pass_intervals'], 0)

    def test_quality_passing_limit_is_not_reported_as_filter_failure(self):
        data = p.record(self.config, self.rid)
        result = p.diarization(self.config, data)
        result['turns'] = [{'start': 0, 'end': 3, 'speaker': 'SPEAKER_00'},
                           {'start': 1, 'end': 4, 'speaker': 'SPEAKER_00'}]
        data['diarization_sha256'] = binding(result)
        data['speaker_selection']['diarization_sha256'] = binding(result)
        p.update_record(self.config, data)
        write_json(p.stage_paths(self.config)['diarization'] / (self.rid + '.private.json'), result)
        self.config['max_candidates'] = 1
        report = p.extract(self.config, self.rid)
        self.assertEqual(report['candidates'], 1)
        self.assertEqual(report['filter_statistics']['quality_pass_intervals'], 2)
        self.assertEqual(report['filter_statistics']['ranked_limit_dropped'], 1)
        self.assertEqual(report['filter_statistics']['quality_rejected_intervals'], 0)


if __name__ == '__main__':
    unittest.main()
