from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from evaluation.local_latency import distribution, synthesis_benchmark, app_stats, TARGET, PUBLIC_INPUT


def test_distribution_reports_median_and_extremes():
    assert distribution([]) is None
    assert distribution([1, 9, 2]) == {'count': 3, 'mean': 4, 'median': 2, 'min': 1, 'max': 9}


def test_controlled_benchmark_really_dispatches_six_identical_targets():
    class Broker:
        instances = []

        def __init__(self, *args):
            self.calls, self.closed = [], False
            self.instances.append(self)

        def synthesize(self, response, reference_mode):
            self.calls.append((response, reference_mode))
            return SimpleNamespace(path='private-fixture.wav', local={
                'seed': 20261205, 'revision': 'a' * 40, 'generation_parameters': {'top_k': 50},
                'selection': {'reference_id': 'a' * 32, 'fallback': reference_mode == 'emotion'},
                'metrics': {'synthesis_s': 3, 'rtf': 1.5, 'audio_duration_s': 2,
                            'cache_hit': len(self.calls) > 1, 'model_load_count': 1,
                            'prompt_build_count': 1}})

        def close(self):
            self.closed = True

    with TemporaryDirectory() as temp, patch('core.local_tts.LocalTTSBroker', Broker), patch('builtins.print'):
        report = synthesis_benchmark(Path(temp) / 'unused.json', 'a' * 32, Path(temp))
    broker = Broker.instances[0]
    assert broker.closed
    assert len(broker.calls) == 6
    assert all(response.dialogue == TARGET for response, _ in broker.calls)
    assert [mode for _, mode in broker.calls] == ['fixed', 'emotion'] * 3
    assert report['summary']['warm_pipeline_s']['count'] == 5
    assert report['summary']['warm_cache_hits'] == 5
    assert report['summary']['same_reference_all'] is True
    assert report['scope'].startswith('Controlled provider')
    assert report['summary']['emotion_alignment'] is None


def test_app_summary_never_emits_unrelated_conversations_or_unknown_stages():
    import json
    with TemporaryDirectory() as temp:
        root = Path(temp)
        directory = root / 'metadata' / 'songi_records'
        directory.mkdir(parents=True)
        (directory / 'other.json').write_text(json.dumps({'user_input': 'PRIVATE-SENTINEL'}))
        (directory / 'owned.json').write_text(json.dumps({
            'user_input': PUBLIC_INPUT, 'dialogue': TARGET,
            'server_stages_ms': {'handler_audio_ready_ms': 100, 'PRIVATE-SENTINEL': 123},
            'proposed': {'local': {'metrics': {'cache_hit': True, 'synthesis_s': 1,
                          'PRIVATE-SENTINEL': 12, 'rtf': float('nan')}}}}))
        result = app_stats(root)
    assert len(result['rows']) == 1
    assert result['summary']['exact_target_all'] is True
    assert result['rows'][0]['metrics'] == {'cache_hit': True, 'synthesis_s': 1}
    assert 'PRIVATE-SENTINEL' not in json.dumps(result)
