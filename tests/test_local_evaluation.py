"""Fabricated metrics only, no inference, media, private config or network."""
from dataclasses import dataclass

import pytest

from evaluation.local_personalized import _summary, run_comparison


class FakeBroker:
    def build_bank(self):
        return {'eligible': 2, 'fixture_only': True}


@dataclass
class FakeAudio:
    value: dict
    def to_dict(self):
        return self.value


class FakeProvider:
    calls = []
    def __init__(self, broker, reference_mode):
        self.mode = reference_mode

    def generate(self, response, mode):
        self.calls.append((self.mode, response.model_dump(), mode))
        return FakeAudio({'model': 'fixture-model', 'voice': 'fixture-speaker', 'latency_ms': 200,
            'path': 'fabricated-not-a-real-WAV', 'local': {'seed': 1,
                'selection': {'reference_id': 'a' if self.mode == 'fixed' else 'b',
                              'baseline_neutral_verified': False, 'fallback': False},
                'metrics': {'generation_options': {'fixture': True}, 'synthesis_s': 0.1,
                            'audio_duration_s': 1, 'rtf': .1, 'cache_hit': self.mode == 'emotion',
                            'synthesis_memory': {'peak_allocated_mib': 1, 'peak_reserved_mib': 2}}}})


def test_same_text_and_conditions_and_private_outputs(tmp_path):
    FakeProvider.calls = []
    report = run_comparison(FakeBroker(), tmp_path, FakeProvider,
                            cases=[('happy', 'Owned fixture dialogue.', .6, 'bright')])
    assert len(FakeProvider.calls) == 2
    assert FakeProvider.calls[0][1:] == FakeProvider.calls[1][1:]
    assert report['status'] == 'completed'
    assert report['summary']['cache_hit_rate'] == .5
    assert report['summary']['baseline_neutral_human_verified'] is False
    assert report['summary']['speaker_similarity'] is None
    assert report['summary']['emotion_alignment'] is None
    assert report['summary']['naturalness'] is None
    assert len(list(tmp_path.rglob('results.private.json'))) == 1
    assert len(list(tmp_path.rglob('results.private.csv'))) == 1


def test_empty_or_missing_measurements_stay_unmeasured():
    assert _summary([])['rtf'] is None
    summary = _summary([{'case_id': 'x', 'condition': 'baseline'},
                        {'case_id': 'x', 'condition': 'proposed'}])
    assert summary['cache_hit_rate'] is None
    assert summary['peak_allocated_mib'] is None
    assert summary['same_reference_pairs'] == 0


def test_model_voice_or_generation_drift_rejected(tmp_path):
    class Changed(FakeProvider):
        def generate(self, response, mode):
            audio = super().generate(response, mode)
            audio.value['model'] += self.mode
            return audio
    with pytest.raises(Exception, match='COMPARISON_SETTINGS_CHANGED'):
        run_comparison(FakeBroker(), tmp_path, Changed,
                       cases=[('neutral', 'Owned fixture.', .3, 'calm')])


def test_same_reference_control_is_explicit(tmp_path):
    class Same(FakeProvider):
        def generate(self, response, mode):
            audio = super().generate(response, mode)
            audio.value['local']['selection']['reference_id'] = 'same'
            return audio
    report = run_comparison(FakeBroker(), tmp_path, Same,
                            cases=[('worried', 'Owned fixture.', .5, 'gentle')])
    assert report['summary']['same_reference_pairs'] == 1
    assert all(row['same_reference_control'] for row in report['rows'])
