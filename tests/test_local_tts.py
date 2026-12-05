"""App local-provider contract; fake bridge only, never starts a child."""
from copy import deepcopy
import json
from pathlib import Path
import stat
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from core import local_tts as local
from core.schemas import CharacterResponse
from core.tts import AudioResult, TTSError
from local_tts import integration_worker as worker
from voiceprep.common import PROJECT, PrepError, write_json
from voiceprep import validation_bridge
from voiceprep.test_validation_bridge import MockChild

RID = 'e' * 32
SECRET = 'OWNED-PRIVATE-SENTINEL'


def response():
    return CharacterResponse(dialogue='Owned public target', emotion='happy',
                             intensity=0.6, voice_style='warm')


def anonymous(job):
    return {'reference_id': 'a' * 32, 'reference_mode': job['reference_mode'],
        'requested_emotion': job['emotion'], 'intensity': job['intensity'],
        'fixed': job['reference_mode'] == 'fixed', 'reference_emotion': 'unclassified',
        'emotion_source': 'unclassified', 'fallback': job['reference_mode'] != 'fixed',
        'fallback_reason': 'FIXED_DEFAULT' if job['reference_mode'] == 'fixed'
            else 'REQUESTED_EMOTION_UNAVAILABLE', 'rank_score': 0.1,
        'baseline_neutral_verified': False, 'reference_neutral_verified': False,
        'voice_style_applied': False, 'emotion_control_verified': False, 'calibrated': False}


class FakeBridge:
    def __init__(self, root):
        self.root = root
        self.running = False
        self.commands, self.jobs = [], []
        self.error = None
        self.hold = None
        self.mutate = lambda value: value

    def generate(self, job_id, timeout=900):
        self.commands.append(('generate', job_id, timeout))
        self.running = True
        if self.hold:
            self.hold[0].set()
            assert self.hold[1].wait(5)
        if self.error:
            raise self.error
        job_path, result_path, audio = worker.paths(self.root, job_id)
        job = worker.read_bounded(job_path)  # Fake child, never a private real job.
        self.jobs.append(job)
        if job['action'] == 'bank':
            result = {'summary': {'candidates': 7, 'eligible': 4, 'selected_ready': 1}}
        elif job['action'] == 'preload':
            result = {'selection': anonymous(job), 'metrics': worker.public_metrics({
                'model_load_s': 0.4, 'prompt_build_s': 0.2, 'bank_build_s': 0.1,
                'preload_count': 1, 'runtime': SECRET})}
        else:
            audio.parent.mkdir(parents=True, exist_ok=True)
            audio.write_bytes(b'owned-fabricated-output-not-speech')
            result = {'filename': audio.name, 'selection': anonymous(job),
                'metrics': worker.public_metrics({'cache_hit': False, 'rtf': 0.2,
                    'synthesis_s': 0.1, 'prompt_cache_capacity': 4, 'runtime': SECRET})}
        write_json(result_path, self.mutate(result))

    def clear_cache(self):
        self.commands.append(('clear_cache',))

    def unload(self):
        self.commands.append(('unload',))

    def close(self):
        self.commands.append(('close',))
        self.running = False


@pytest.fixture
def owned(tmp_path):
    bridge = FakeBridge(tmp_path)
    broker = local.LocalTTSBroker(tmp_path / 'owned.unread.config.json', RID, tmp_path,
                                 bridge_factory=lambda *_: bridge)
    yield broker, bridge
    broker.close()


def test_parent_is_lazy_never_reads_configuration_or_sets_offline_hooks(owned):
    broker, bridge = owned
    assert not broker.running
    assert not bridge.commands
    # This fake path does not exist: constructor did not open it.
    assert not broker.config_path.exists()
    with patch.object(worker, 'configuration', side_effect=AssertionError('parent config read')), \
            patch.object(worker, 'offline', side_effect=AssertionError('parent offline hook')), \
            patch('local_tts.persistent.block_network', side_effect=AssertionError('parent network hook')):
        result = broker.synthesize(response())
    assert isinstance(result, AudioResult)
    assert result.simulated is False
    assert broker.running


def test_provider_mapping_and_public_metadata_even_in_mock_app(owned, monkeypatch):
    monkeypatch.setenv('MOCK_MODE', 'true')
    broker, bridge = owned
    provider = local.LocalTTSProvider(broker, reference_mode='emotion')
    baseline = provider.generate(response(), 'baseline')
    proposed = provider.generate(response(), 'proposed')
    assert [job['reference_mode'] for job in bridge.jobs] == ['fixed', 'emotion']
    assert [job['target_text'] for job in bridge.jobs] == [response().dialogue] * 2
    assert [result.mode for result in (baseline, proposed)] == ['baseline', 'proposed']
    assert proposed.provider == provider.provider == 'qwen3-local'
    assert proposed.voice == provider.voice == 'same-approved-speaker'
    assert proposed.model == provider.model == worker.MODEL_ID
    assert not proposed.simulated
    payload = proposed.to_dict()
    assert set(payload['local']) == {'selection', 'metrics', 'seed', 'generation_parameters', 'revision'}
    assert payload['local']['seed'] == 20261205
    assert payload['local']['revision'] == worker.REVISION
    assert payload['local']['generation_parameters'] == worker.GENERATION_OPTIONS
    assert payload['local']['selection']['reference_id'] == 'a' * 32
    assert payload['local']['selection']['fallback'] is True
    assert baseline.local['selection']['fixed'] is True
    assert proposed.metadata is proposed.local
    assert proposed.latency_ms >= 0
    for key in ('reference_transcript', 'approval_binding', SECRET):
        assert key not in json.dumps(payload)


def test_provider_enforces_baseline_fixed_even_with_fake_broker():
    broker = Mock()
    provider = local.LocalTTSProvider(broker, 'emotion')
    target = response()
    provider.generate(target, 'baseline')
    broker.synthesize.assert_called_once_with(target, reference_mode='fixed', tts_mode='baseline')
    broker.reset_mock()
    local.LocalTTSProvider(broker, 'fixed').generate(target)
    broker.synthesize.assert_called_once_with(target, reference_mode='fixed', tts_mode='proposed')


def test_build_bank_and_controls_reuse_one_shared_broker(owned):
    broker, bridge = owned
    assert broker.build_bank() == {'candidates': 7, 'eligible': 4, 'selected_ready': 1}
    assert bridge.jobs[0]['action'] == 'bank'
    assert 'target_text' not in bridge.jobs[0]
    for reference_mode in ('fixed', 'emotion'):
        local.LocalTTSProvider(broker, reference_mode).generate(response())
    broker.clear_cache()
    broker.unload()
    assert bridge.commands[-2:] == [('clear_cache',), ('unload',)]
    assert len(bridge.jobs) == 3
    broker.close()
    broker.close()
    assert bridge.commands.count(('close',)) == 1
    with pytest.raises(TTSError) as caught:
        broker.synthesize(response())
    assert caught.value.code == 'LOCAL_TTS_CLOSED'


def test_preload_is_explicit_selection_only_no_target_or_wav_and_reuses_broker(owned):
    broker, bridge = owned
    assert not bridge.commands
    result = broker.preload(response())
    job = bridge.jobs[0]
    assert job['action'] == 'preload' and job['reference_mode'] == 'fixed'
    assert job['emotion'] == response().emotion.value
    assert 'target_text' not in job
    assert set(result) == {'selection', 'metrics'}
    assert result['metrics']['bank_build_s'] == 0.1
    assert SECRET not in json.dumps(result)
    assert not worker.paths(broker.private_root, job['job_id'])[2].exists()
    broker.synthesize(response())
    assert len(bridge.commands) == 2 and broker.running
    broker.clear_cache()
    broker.unload()
    assert bridge.commands[-2:] == [('clear_cache',), ('unload',)]


def test_preload_errors_are_redacted_no_retry_and_lock_is_released(owned):
    broker, bridge = owned
    bridge.error = PrepError('CONSENT_REQUIRED')
    with pytest.raises(TTSError) as caught:
        broker.preload(response())
    assert caught.value.code == 'CONSENT_REQUIRED' and not broker.busy
    assert len(bridge.commands) == 1
    bridge.error = RuntimeError(SECRET)
    with pytest.raises(TTSError) as caught:
        broker.preload(response())
    assert caught.value.code == 'JOB_FAILED' and SECRET not in str(caught.value)
    bridge.error = None
    bridge.mutate = lambda result: dict(result, filename='arbitrary.wav')
    with pytest.raises(TTSError) as caught:
        broker.preload(response())
    assert caught.value.code == 'OUTPUT_INVALID'


def test_nonblocking_busy_rejects_duplicates_generation_bank_and_controls(owned):
    broker, bridge = owned
    entered, release = threading.Event(), threading.Event()
    bridge.hold = entered, release
    errors = []
    def generate():
        try:
            broker.synthesize(response())
        except Exception as error:
            errors.append(error)
    thread = threading.Thread(target=generate, daemon=True)
    thread.start()
    assert entered.wait(5)
    try:
        assert broker.busy
        for call in (lambda: broker.synthesize(response()), broker.build_bank,
                     lambda: broker.preload(response()),
                     broker.clear_cache, broker.unload, broker.close):
            with pytest.raises(TTSError) as caught:
                call()
            assert caught.value.code == 'LOCAL_TTS_BUSY'
        assert len(bridge.commands) == 1
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert not errors
    assert not broker.busy


@pytest.mark.parametrize('code', ['CONSENT_REQUIRED', 'APPROVAL_STALE', 'CUDA_OOM',
                                  'REFERENCE_CHANGED', 'WORKER_TIMEOUT', 'NETWORK_DISABLED'])
def test_allowlisted_errors_no_raw_details_and_no_retry(owned, code):
    broker, bridge = owned
    bridge.error = PrepError(code)
    with pytest.raises(TTSError) as caught:
        broker.synthesize(response())
    assert caught.value.code == code
    assert SECRET not in str(caught.value)
    assert len(bridge.commands) == 1
    assert not broker.busy


def test_unknown_exception_is_redacted_and_result_metadata_cannot_smuggle_private_fields(owned):
    broker, bridge = owned
    bridge.error = RuntimeError(SECRET)
    with pytest.raises(TTSError) as caught:
        broker.build_bank()
    assert caught.value.code == 'JOB_FAILED'
    assert SECRET not in str(caught.value)
    bridge.error = None
    bridge.mutate = lambda value: dict(value, transcript=SECRET)
    with pytest.raises(TTSError) as caught:
        broker.synthesize(response())
    assert caught.value.code == 'OUTPUT_INVALID'
    bridge.mutate = lambda value: dict(value, filename='../arbitrary.wav')
    with pytest.raises(TTSError) as caught:
        broker.synthesize(response())
    assert caught.value.code == 'OUTPUT_INVALID'


def test_short_private_paths_and_parent_reads_only_sanitized_result(owned):
    broker, bridge = owned
    original = local.read_bounded
    reads = []
    def read(path):
        reads.append(path)
        assert path.name.endswith('.result.json')
        return original(path)
    with patch.object(local, 'read_bounded', side_effect=read):
        audio = broker.synthesize(response())
    job_id = bridge.jobs[0]['job_id']
    assert reads == [broker.private_root / 'metadata' / 'local_jobs' / (job_id + '.result.json')]
    assert Path(audio.path) == broker.private_root / 'processed' / 'local_tts' / (job_id + '.wav')
    assert not Path(audio.path).is_relative_to(PROJECT)
    assert RID not in str(Path(audio.path).relative_to(broker.private_root))


@pytest.mark.parametrize('root', [PROJECT, PROJECT.parent, PROJECT / 'private', '//host/share',
                                 '\\\\host\\share', 'https://host/private', 'file:stream'])
def test_private_root_rejects_project_unc_urls_and_streams(tmp_path, root):
    with pytest.raises(TTSError):
        local.LocalTTSBroker(tmp_path / 'owned.json', RID, root)


def test_private_config_project_and_reparse_paths_are_rejected(tmp_path):
    with pytest.raises(TTSError):
        local.LocalTTSBroker(PROJECT / 'config.private.json', RID, tmp_path)
    # Simulate Windows reparse metadata without creating a junction or symlink.
    with patch('voiceprep.common.os.lstat', return_value=SimpleNamespace(
            st_mode=stat.S_IFDIR, st_file_attributes=1024)):
        with pytest.raises(TTSError):
            local.LocalTTSBroker(tmp_path / 'owned.json', RID, tmp_path)


@pytest.mark.parametrize('timeout', [True, 0, -1, float('nan'), float('inf')])
def test_timeout_validation_starts_no_worker_and_writes_no_spool(tmp_path, timeout):
    factory = Mock(return_value=FakeBridge(tmp_path))
    with pytest.raises(TTSError):
        local.LocalTTSBroker(tmp_path / 'owned.json', RID, tmp_path,
                             bridge_factory=factory, timeout=timeout)
    assert not (tmp_path / 'metadata').exists()


@pytest.mark.parametrize('recording', ['', '../invalid', 'a' * 31, 'A' * 32, None])
def test_recording_is_bound_before_creating_a_bridge(tmp_path, recording):
    factory = Mock()
    with pytest.raises(TTSError) as caught:
        local.LocalTTSBroker(tmp_path / 'owned.json', recording, tmp_path, bridge_factory=factory)
    assert caught.value.code == 'RECORDING_ID_INVALID'
    factory.assert_not_called()


def test_invalid_provider_and_modes_do_not_dispatch(owned):
    broker, bridge = owned
    with pytest.raises(TTSError):
        local.LocalTTSProvider(broker, 'arbitrary')
    with pytest.raises(TTSError):
        local.LocalTTSProvider(broker).generate(response(), 'arbitrary')
    with pytest.raises(TTSError):
        broker.synthesize(response(), reference_mode='arbitrary')
    with pytest.raises(TTSError):
        broker.preload(response(), reference_mode='arbitrary')
    assert not bridge.commands


def test_bridge_hook_preserves_old_default_and_bounded_uuid_protocol(tmp_path):
    assert validation_bridge.PersistentBridge.worker_module == 'local_tts.validation_worker'
    child = MockChild()
    with patch.object(validation_bridge.subprocess, 'Popen', return_value=child) as popen:
        bridge = local._IntegrationBridge(tmp_path / 'owned.json', RID)
        try:
            bridge.generate('a' * 32)
            assert popen.call_args.args[0][3] == 'local_tts.integration_worker'
            assert child.commands == [{'action': 'generate', 'job_id': 'a' * 32}]
            assert all(len(line) <= validation_bridge.MAX_LINE for line in child.stdin.written)
            assert all(limit == validation_bridge.MAX_LINE + 1 for limit in child.stdout.limits)
        finally:
            bridge.close()
