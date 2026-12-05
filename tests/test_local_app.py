"""Owned test-tone fixtures only; no private configs, workers or models."""
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

import app
from core.llm import GeminiLLM, MockLLM
from core.tts import AudioResult, MockTTS, TTSError


@dataclass(frozen=True)
class FixtureAudioResult(AudioResult):
    local: dict = field(default_factory=dict)


@pytest.fixture
def local_app(monkeypatch, tmp_path):
    private = tmp_path / "owned-private"
    calls, brokers, actions = [], [], []
    control = SimpleNamespace(error=None, after_generate=None, output=None)
    tone = MockTTS(private / "processed" / "local_tts")

    class Broker:
        busy = False

        def __init__(self, config_path, recording_id, private_root):
            self.config_path, self.recording_id, self.private_root = config_path, recording_id, private_root
            brokers.append(self)

        def build_bank(self):
            actions.append("bank")

        def preload(self, response, reference_mode="fixed"):
            assert reference_mode == "fixed" and response.emotion.value == "neutral"
            actions.append("preload")
            if control.error:
                raise control.error
            if control.after_generate:
                control.after_generate()
            return {"metrics": {"model_load_s": 0.4, "bank_build_s": 0.2,
                    "prompt_build_s": 0.1, "runtime": "OWNED_PRIVATE_TRANSCRIPT"}}

        def clear_cache(self):
            actions.append("clear_cache")

        def unload(self):
            actions.append("unload")

        def close(self):
            actions.append("close")

    class Provider:
        provider, model, voice = "qwen3-local", "fixture-local-model", "same-approved-speaker"

        def __init__(self, broker, reference_mode="fixed"):
            self.broker, self.reference_mode = broker, reference_mode

        def generate(self, response, mode="proposed"):
            reference = "fixed" if mode == "baseline" else self.reference_mode
            calls.append((mode, reference, response.dialogue, self.model, self.voice))
            if control.error:
                raise control.error
            generated = tone.generate(response, mode)
            result = FixtureAudioResult(str(control.output or generated.path), mode, self.provider,
                self.model, self.voice, generated.latency_ms, None, simulated=False,
                local={"selection": {"reference_id": "b" * 32, "candidate_id": "c" * 32,
                        "reference_mode": reference, "requested_emotion": response.emotion.value,
                        "reference_emotion": "unclassified", "fallback": reference == "emotion",
                        "baseline_neutral_verified": False, "reference_neutral_verified": False,
                        "fallback_reason": "REQUESTED_EMOTION_UNAVAILABLE" if reference == "emotion" else "FIXED_DEFAULT",
                        "reference_path": str(private / "references" / "never-serve.wav"),
                        "reference_transcript": "OWNED_PRIVATE_TRANSCRIPT"},
                       "metrics": {"cache_hit": True, "prompt_build_s": 0.2, "synthesis_s": 0.3,
                                   "private_path": str(private), "raw_error": "OWNED_PRIVATE_TRANSCRIPT"},
                       "seed": 20261205, "revision": "d" * 40,
                       "generation_parameters": {"max_new_tokens": 512, "do_sample": True,
                            "top_k": 50, "top_p": 1.0, "temperature": 0.9, "repetition_penalty": 1.05,
                            "subtalker_dosample": True, "subtalker_top_k": 50, "subtalker_top_p": 1.0,
                            "subtalker_temperature": 0.9, "non_streaming_mode": False}})
            if control.after_generate:
                control.after_generate()
            return result

    monkeypatch.setitem(sys.modules, "core.local_tts", SimpleNamespace(LocalTTSBroker=Broker, LocalTTSProvider=Provider))
    monkeypatch.setattr(app, "LOCAL_TTS_PRIVATE_ROOT", private)
    monkeypatch.setattr(app.gr.utils, "get_upload_folder", lambda: str(private / 'processed' / 'gradio'))
    monkeypatch.setattr(app, "LOCAL_TTS_CONFIG_PATH", private / "metadata" / "config.private.json")
    monkeypatch.setattr(app, "LOCAL_TTS_RECORDING_ID", "a" * 32)
    monkeypatch.setattr(app, "_LOCAL_BROKER", None)
    monkeypatch.setattr(app, "_LOCAL_CONTROL_BUSY", False)
    monkeypatch.setattr(app, "LLM", MockLLM())
    monkeypatch.setattr(app, "RESULTS_DIR", tmp_path / "shared-results")
    state = app.new_session()
    monkeypatch.setattr(app, "TTS", MockTTS(tmp_path / "gemini-tone", voice=state["voice"]))
    fixture = SimpleNamespace(state=state, private=private, calls=calls, brokers=brokers,
                              actions=actions, control=control, provider=Provider)
    yield fixture
    app.forget_session(state)


def turn(fixture, backend="emotion", enabled=True, autoplay=True):
    return list(app.respond_ui("취업에 성공했어!", [], fixture.state, enabled, autoplay, "owned-case", backend))[-1]


def no_gemini(monkeypatch):
    monkeypatch.setattr(app, "voice_provider", lambda *args: pytest.fail("Local called Gemini TTS"))


def test_gemini_default_preserves_old_positional_callers(local_app):
    assert app.new_session()["tts_backend"] == "gemini"
    final = list(app.respond_ui("안녕", [], local_app.state, True, False, "old-positional"))[-1]
    assert final[14]["tts_backend"] == "gemini"
    assert final[14]["proposed"]["provider"] == "mock"
    assert local_app.brokers == []
    assert list(app.RESULTS_DIR.glob("*.json"))


@pytest.mark.parametrize("backend", ["gemini", "fixed", "emotion"])
def test_three_modes_and_explicit_local_even_with_mock_llm(local_app, backend):
    final = turn(local_app, backend)
    record = final[5]["last_turn"]
    assert record["tts_backend"] == backend and final[10]["autoplay"] is True
    if backend == "gemini":
        assert record["proposed"]["simulated"] and not local_app.brokers
    else:
        assert record["tts_provider"] == "qwen3-local" and not record["proposed"]["simulated"]
        assert local_app.calls[0][:2] == ("proposed", backend)
        assert Path(final[10]["value"]).is_relative_to(local_app.private / "processed")


def test_local_is_lazy_until_after_text_and_image_yield(local_app, monkeypatch):
    no_gemini(monkeypatch)
    stream = app.respond_ui("취업에 성공했어!", [], local_app.state, True, True, "staged", "emotion")
    assert not local_app.brokers
    loading = next(stream)
    assert loading[10] is None and loading[12:14] == (None, None)
    text = next(stream)
    assert text[2] == "happy" and text[0][-1]["role"] == "assistant" and text[10] is None
    assert not local_app.brokers and not local_app.calls
    final = next(stream)
    assert local_app.actions == [] and final[10]["autoplay"]
    assert len(list(stream)) == 0


@pytest.mark.parametrize("backend,expected", [("fixed", ["fixed", "fixed"]), ("emotion", ["emotion", "fixed"])])
def test_comparison_uses_frozen_mode_same_text_model_speaker_and_cache(local_app, monkeypatch, backend, expected):
    no_gemini(monkeypatch)
    final = turn(local_app, backend)
    changed = app.choose_tts_backend("gemini", final[5])
    assert changed[0]["tts_backend"] == "gemini" and changed[2:5] == (None, None, None)
    assert changed[6]["interactive"] is False
    paired = list(app.compare_ui(changed[0], "comparison"))[-1]
    assert [call[1] for call in local_app.calls] == expected
    assert local_app.calls[0][2:] == local_app.calls[1][2:]
    assert paired[5]["last_turn"]["tts_backend"] == backend
    assert paired[12] and paired[13]
    list(app.compare_ui(paired[5]))
    assert len(local_app.calls) == 2 and len(local_app.brokers) == 1


def test_disabled_local_has_no_broker_until_explicit_compare(local_app, monkeypatch):
    no_gemini(monkeypatch)
    final = turn(local_app, "fixed", enabled=False)
    assert not local_app.brokers and final[10]["value"] is None
    list(app.compare_ui(final[5]))
    assert [call[:2] for call in local_app.calls] == [("proposed", "fixed"), ("baseline", "fixed")]


def test_local_debug_only_exposes_anonymous_selection_and_numeric_metrics(local_app):
    final = turn(local_app)
    public = json.dumps([final[4], final[14]], ensure_ascii=False)
    assert json.dumps(str(local_app.private))[1:-1] not in public and "OWNED_PRIVATE_TRANSCRIPT" not in public
    assert "reference_path" not in public and "private_path" not in public
    assert final[4]["local"]["metrics"]["cache_hit"] is True
    selection = final[4]["local"]["selection"]
    assert selection["fallback"] is True and selection["reference_id"] == "b" * 32
    assert selection["candidate_id"] == "c" * 32
    assert selection["reference_emotion"] == "unclassified" and selection["baseline_neutral_verified"] is False
    assert final[4]["local"]["seed"] == 20261205 and final[4]["local"]["revision"] == "d" * 40
    assert len(final[4]["local"]["generation_parameters"]) == 11
    assert final[14]["proposed"].get("path") is None
    comparison = list(app.compare_ui(final[5]))[-1]
    assert "OWNED_PRIVATE_TRANSCRIPT" not in json.dumps([comparison[4], comparison[14]])
    assert json.dumps(str(local_app.private))[1:-1] not in json.dumps([comparison[4], comparison[14]])


@pytest.mark.parametrize("invalid_id", ["../private/reference", "OWNED_PRIVATE_IDENTITY", "b" * 31, "b" * 33])
def test_local_selection_sanitizer_only_logs_anonymous_hex_ids(invalid_id):
    local = app._public_local({"selection": {"reference_id": invalid_id, "candidate_id": "c" * 32,
        "speaker_name": "OWNED_PRIVATE_IDENTITY", "transcript": "OWNED_PRIVATE_TRANSCRIPT",
        "approval_binding": {"consent": "PRIVATE_BINDING"}, "reference_emotion": "unclassified",
        "baseline_neutral_verified": False}, "metrics": {"cache_hit": True}})
    assert "reference_id" not in local["selection"] and local["selection"]["candidate_id"] == "c" * 32
    assert local["selection"]["baseline_neutral_verified"] is False
    assert "PRIVATE" not in json.dumps(local)


def test_local_records_are_private_even_when_disabled(local_app):
    final = turn(local_app, enabled=False)
    records = list((local_app.private / "metadata" / "songi_records").glob("*.json"))
    assert len(records) == 1 and not app.RESULTS_DIR.exists()
    record = json.loads(records[0].read_text(encoding="utf-8"))
    assert record["tts_backend"] == "emotion" and record["proposed"] is None
    assert final[4]["research_record"] == records[0].name


@pytest.mark.parametrize("marker", [
    {"tts_backend": "fixed"}, {"tts_backend": "emotion"}, {"tts_provider": "qwen3-local"},
    {"proposed": {"provider": "qwen3-local"}}, {"baseline": {"provider": "qwen3-local"}},
])
def test_persist_classifies_all_local_markers_as_private(local_app, marker):
    record = {"turn_id": "e" * 32, **marker}
    app._persist(record, {})
    assert (local_app.private / "metadata" / "songi_records" / ("e" * 32 + ".json")).is_file()
    assert not app.RESULTS_DIR.exists()


@pytest.mark.parametrize("error", [RuntimeError("OWNED_PRIVATE_TRANSCRIPT /private/path"),
    TTSError("APPROVED_REFERENCE_REQUIRED", "OWNED_PRIVATE_TRANSCRIPT /private/path")])
def test_local_failure_keeps_text_memory_controls_no_gemini_or_private_error(local_app, monkeypatch, error):
    no_gemini(monkeypatch)
    local_app.control.error = error
    final = turn(local_app)
    assert final[0][-1]["role"] == "assistant" and final[2] == "happy"
    assert len(app.MEMORY.get(local_app.state["session_id"])) == 2
    assert final[10]["value"] is None and all(item["interactive"] for item in final[7:10])
    assert "OWNED_PRIVATE_TRANSCRIPT" not in json.dumps([final[4], final[11], final[14]])
    comparison = list(app.compare_ui(final[5]))[-1]
    assert len(local_app.calls) == 2  # Explicit retry only; no Baseline after failure.
    assert comparison[12] is None and not app.RESULTS_DIR.exists()
    records = list((local_app.private / "metadata" / "songi_records").glob("*.json"))
    assert len(records) == 1


def test_failed_local_llm_record_is_private_without_loading_broker(local_app, monkeypatch):
    monkeypatch.setattr(app, "LLM", GeminiLLM("", "test-flash"))
    final = turn(local_app)
    assert final[4]["error"]["code"] == "missing_api_key" and not local_app.brokers
    records = list((local_app.private / "metadata" / "songi_records").glob("*.json"))
    assert len(records) == 1 and not app.RESULTS_DIR.exists()
    assert json.loads(records[0].read_text(encoding="utf-8"))["tts_provider"] == "qwen3-local"


def test_reset_after_text_prevents_local_dispatch(local_app):
    stream = app.respond_ui("안녕", [], local_app.state, True, True, "", "emotion")
    next(stream)
    text = next(stream)
    reset = app.reset_ui(text[5])
    assert reset[10] is None and reset[12:14] == (None, None)
    assert reset[5]["tts_backend"] == "emotion"
    assert list(stream) == [] and not local_app.brokers


def test_late_local_audio_after_reset_cannot_play_or_restore_memory(local_app):
    local_app.control.after_generate = lambda: app.reset_ui(local_app.state)
    steps = list(app.respond_ui("안녕", [], local_app.state, True, True, "", "fixed"))
    assert len(steps) == 2 and steps[-1][10] is None
    assert not app.MEMORY.get(local_app.state["session_id"])
    saved = next((local_app.private / "metadata" / "songi_records").glob("*.json"))
    assert json.loads(saved.read_text(encoding="utf-8"))["cancelled_before_playback"]
    assert not app.RESULTS_DIR.exists()


def test_reset_during_local_comparison_suppresses_late_players(local_app):
    final = turn(local_app)
    local_app.control.after_generate = lambda: app.reset_ui(final[5])
    steps = list(app.compare_ui(final[5]))
    assert len(steps) == 1 and steps[0][10] is None and steps[0][12:14] == (None, None)
    assert not app.MEMORY.get(local_app.state["session_id"])


def test_local_autoplay_off_and_binding_changes_never_switch_to_gemini(local_app, monkeypatch):
    no_gemini(monkeypatch)
    final = turn(local_app, autoplay=False)
    assert final[10]["value"] and final[10]["autoplay"] is False
    monkeypatch.setattr(local_app.provider, "model", "changed-fixture-model")
    comparison = list(app.compare_ui(final[5]))[-1]
    assert len(local_app.calls) == 1 and comparison[12] is None
    assert comparison[14]["baseline"]["error"]["code"] == "local_tts_error"


def test_mode_selection_and_broker_controls_reject_busy_sessions(local_app):
    final = turn(local_app)
    token = app.begin_request(final[5])
    try:
        refused = app.choose_tts_backend("fixed", final[5])
        assert "끝난 뒤" in refused[1] and refused[-1]["value"] == "emotion"
        assert all(item == app.gr.skip() for item in refused[2:7])
        other = app.new_session()
        assert "끝난 뒤" in app.clear_local_cache(other)
        assert "끝난 뒤" in app.unload_local_model(other)
        assert local_app.actions == []
        app.forget_session(other)
    finally:
        app.finish_request(final[5], token)
    assert "비웠습니다" in app.clear_local_cache(final[5])
    assert "해제했습니다" in app.unload_local_model(final[5])
    assert local_app.actions == ["clear_cache", "unload"]


def test_unloaded_controls_stay_lazy_and_errors_are_fixed(local_app, monkeypatch):
    assert "아직" in app.clear_local_cache(local_app.state)
    assert "아직" in app.unload_local_model(local_app.state)
    assert not local_app.brokers
    final = turn(local_app)
    local_app.brokers[0].busy = True
    assert "끝난 뒤" in app.clear_local_cache(final[5])
    local_app.brokers[0].busy = False
    def fail():
        raise RuntimeError("OWNED_PRIVATE_TRANSCRIPT")
    monkeypatch.setattr(local_app.brokers[0], "unload", fail)
    assert "OWNED_PRIVATE_TRANSCRIPT" not in app.unload_local_model(final[5])
    assert app._LOCAL_CONTROL_BUSY is False


def test_sessions_share_only_broker_and_never_the_frozen_turn(local_app):
    first = turn(local_app, "fixed")
    other = app.new_session()
    try:
        second = list(app.respond_ui("안녕", [], other, True, False, "", "emotion"))[-1]
        assert len(local_app.brokers) == 1 and local_app.actions == []
        assert first[5]["last_turn"]["tts_backend"] == "fixed"
        assert second[5]["last_turn"]["tts_backend"] == "emotion"
        assert first[5]["last_turn"]["turn_id"] != second[5]["last_turn"]["turn_id"]
        app.reset_ui(first[5])
        assert len(app.MEMORY.get(other["session_id"])) == 2
    finally:
        app.forget_session(other)


def test_recording_discovery_lists_only_valid_filenames_without_open(local_app, monkeypatch):
    monkeypatch.setattr(app, "LOCAL_TTS_RECORDING_ID", "")
    metadata = local_app.private / "metadata"
    metadata.mkdir(parents=True)
    (metadata / ("b" * 32 + ".candidates.private.json")).write_text("DO NOT READ", encoding="utf-8")
    (metadata / "invalid.candidates.private.json").write_text("DO NOT READ", encoding="utf-8")
    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: pytest.fail("Discovery opened private file"))
    assert app._local_recording_id(local_app.private) == "b" * 32


@pytest.mark.parametrize("count,code", [(0, "local_recording_missing"), (2, "local_recording_ambiguous")])
def test_discovery_does_not_guess_recording(local_app, monkeypatch, count, code):
    monkeypatch.setattr(app, "LOCAL_TTS_RECORDING_ID", "")
    metadata = local_app.private / "metadata"
    metadata.mkdir(parents=True)
    for value in ("c", "d")[:count]:
        (metadata / (value * 32 + ".candidates.private.json")).write_text("DO NOT READ", encoding="utf-8")
    with pytest.raises(TTSError) as error:
        app._local_recording_id(local_app.private)
    assert error.value.code == code
    final = turn(local_app)
    assert final[4]["tts_error"]["code"] == code and not local_app.brokers


def test_explicit_recording_never_discovers_or_accepts_paths(local_app, monkeypatch):
    monkeypatch.setattr(Path, "glob", lambda *args: pytest.fail("Explicit recording used discovery"))
    assert app._local_recording_id(local_app.private) == "a" * 32
    monkeypatch.setattr(app, "LOCAL_TTS_RECORDING_ID", "../never-open")
    with pytest.raises(TTSError) as error:
        app._local_recording_id(local_app.private)
    assert error.value.code == "local_recording_invalid"


def test_reference_audio_is_rejected_instead_of_served(local_app):
    reference = local_app.private / "references" / "owned.wav"
    reference.parent.mkdir(parents=True)
    reference.write_bytes(b"owned fixture, never served")
    local_app.control.output = reference
    final = turn(local_app)
    assert final[10]["value"] is None and final[13] is None
    assert final[4]["tts_error"]["code"] == "local_tts_error"
    assert json.dumps(str(reference))[1:-1] not in json.dumps([final[4], final[14]])


def test_local_storage_inside_project_fails_closed_without_shared_persist(local_app, monkeypatch, tmp_path):
    project = tmp_path / "owned-project"
    monkeypatch.setattr(app, "ROOT_DIR", project)
    monkeypatch.setattr(app, "LOCAL_TTS_PRIVATE_ROOT", project / "private")
    final = turn(local_app)
    assert final[4]["tts_error"]["code"] == "local_private_root"
    assert "record_warning" in final[4] and not app.RESULTS_DIR.exists()
    assert not project.exists()


def test_ui_has_small_mode_choice_and_explicit_private_controls():
    config = app.demo.get_config_file()
    choices = next(component for component in config["components"]
                   if component["type"] == "dropdown" and component["props"].get("label") == "음성 모드")
    assert choices["props"]["value"] == "gemini"
    assert [choice[1] for choice in choices["props"]["choices"]] == ["gemini", "fixed", "emotion"]
    labels = [component["props"].get("value") for component in config["components"] if component["type"] == "button"]
    assert "로컬 캐시 비우기" in labels and "로컬 모델 해제" in labels
    assert "Local preload · 사전 준비" in labels
    button = next(component for component in config["components"]
                  if component["type"] == "button" and component["props"].get("value") == "Local preload · 사전 준비")
    assert any((button["id"], "click") in event["targets"] and event["api_name"] is False
               for event in config["dependencies"])
    assert config["analytics_enabled"] is False


def test_local_audio_passes_launched_gradio_guard_without_broad_allowed_paths(local_app, monkeypatch):
    from gradio import processing_utils
    from gradio.context import LocalContext
    project = local_app.private.parent / 'owned-project'
    system_temp = local_app.private.parent / 'different-system-temp'
    cache = local_app.private / 'processed' / 'gradio'
    monkeypatch.setattr(processing_utils.utils, 'get_upload_folder', lambda: str(cache))
    monkeypatch.setattr(processing_utils.os, 'getcwd', lambda: str(project))
    monkeypatch.setattr(processing_utils.tempfile, 'gettempdir', lambda: str(system_temp))
    token = LocalContext.blocks.set(SimpleNamespace(has_launched=True, allowed_paths=[], blocked_paths=[]))
    try:
        final = turn(local_app)
        path = final[10]['value']
        assert path is not None
        processing_utils._check_allowed(path, check_in_upload_folder=False)
        assert Path(path).is_relative_to(cache)
    finally:
        LocalContext.blocks.reset(token)


def test_explicit_preload_uses_shared_default_reference_without_audio_or_state_changes(local_app):
    original = dict(local_app.state)
    chosen = app.choose_tts_backend("emotion", local_app.state)
    assert len(chosen) == 8 and not local_app.brokers
    status = app.preload_local_model(local_app.state)
    assert "완료" in status and "OWNED_PRIVATE_TRANSCRIPT" not in status
    assert "bank_build_s" in status and "runtime" not in status
    assert local_app.actions == ["preload"] and not local_app.calls
    assert local_app.state == original and not app.MEMORY.get(original["session_id"])
    assert not list(local_app.private.rglob("*.wav"))
    final = turn(local_app)
    assert len(local_app.brokers) == 1 and local_app.actions == ["preload"]
    assert final[14]["tts_backend"] == "emotion"


def test_preload_rejects_active_turn_and_keeps_failure_private(local_app):
    token = app.begin_request(local_app.state)
    try:
        assert "끝난 뒤" in app.preload_local_model(local_app.state)
        assert not local_app.brokers
    finally:
        app.finish_request(local_app.state, token)
    local_app.control.error = RuntimeError("OWNED_PRIVATE_TRANSCRIPT")
    assert "실패" in app.preload_local_model(local_app.state)
    assert app._LOCAL_CONTROL_BUSY is False
    local_app.control.error = None
    local_app.brokers[0].busy = True
    assert "끝난 뒤" in app.preload_local_model(local_app.state)
    assert local_app.actions == ["preload"]


def test_preload_busy_gate_blocks_mode_controls_and_new_turns(local_app):
    def during_preload():
        assert app.begin_request(local_app.state) is None
        assert "끝난 뒤" in app.choose_tts_backend("fixed", local_app.state)[1]
        assert "끝난 뒤" in app.clear_local_cache(local_app.state)
        assert "끝난 뒤" in app.unload_local_model(local_app.state)
    local_app.control.after_generate = during_preload
    assert "완료" in app.preload_local_model(local_app.state)
    assert app._LOCAL_CONTROL_BUSY is False


def test_server_stages_distinguish_text_audio_cache_persistence_and_final_yield(local_app, monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(app.time, "perf_counter", lambda: clock.now)
    original_provider = app.local_provider
    original_generate = local_app.provider.generate
    original_cache = app._cache_local_audio
    original_save = app.save_record
    def provider(*args):
        clock.now += 1
        return original_provider(*args)
    def generate(*args):
        clock.now += 2
        return original_generate(*args)
    def cache(*args):
        clock.now += 3
        return original_cache(*args)
    def save(*args):
        clock.now += 4
        return original_save(*args)
    monkeypatch.setattr(app, "local_provider", provider)
    monkeypatch.setattr(local_app.provider, "generate", generate)
    monkeypatch.setattr(app, "_cache_local_audio", cache)
    monkeypatch.setattr(app, "save_record", save)
    stream = app.respond_ui("안녕", [], local_app.state, True, False, "", "fixed")
    next(stream)
    text = next(stream)
    assert text[4]["server_stages_ms"]["handler_text_image_yield_ms"] == 0
    assert not local_app.brokers
    final = next(stream)
    assert final[14]["proposed"]["server_stages_ms"] == {
        "local_provider_init_ms": 1000, "broker_generate_ms": 2000,
        "gradio_wav_validate_copy_ms": 3000}
    stages = final[4]["server_stages_ms"]
    assert stages == {"handler_text_image_yield_ms": 0, "handler_audio_ready_ms": 6000,
                      "handler_pre_persist_ms": 6000, "record_persist_ms": 4000,
                      "handler_final_yield_ms": 10000}
    assert final[4]["end_to_end_latency_ms"] == 6000
    saved = json.loads(next((local_app.private / "metadata" / "songi_records").glob("*.json")).read_text(encoding="utf-8"))
    # The saved snapshot ends before its own write; live final metrics include it.
    assert saved["server_stages_ms"]["handler_pre_persist_ms"] == 6000
    assert "handler_final_yield_ms" not in saved["server_stages_ms"]
    assert "record_persist_ms" not in saved["server_stages_ms"]
    stream.close()


def test_public_stage_metrics_reject_private_strings_unknown_fields_and_nonfinite_values():
    record = {"tts_backend": "fixed", "server_stages_ms": {"handler_text_image_yield_ms": 0,
              "handler_final_yield_ms": True, "record_persist_ms": -1, "private": "OWNED_PRIVATE_TRANSCRIPT"},
              "proposed": {"server_stages_ms": {
        "local_provider_init_ms": 1, "broker_generate_ms": "OWNED_PRIVATE_TRANSCRIPT",
        "gradio_wav_validate_copy_ms": float("inf"), "private_path": "/private"}}}
    assert app._public_record(record)["proposed"]["server_stages_ms"] == {"local_provider_init_ms": 1}
    assert app._public_record(record)["server_stages_ms"] == {"handler_text_image_yield_ms": 0}


def test_local_public_metrics_include_known_worker_stages_only():
    expected = {key: index for index, key in enumerate(("preload_count", "backend_initialization_s",
        "reference_validation_s", "reference_recheck_s", "prompt_cache_lookup_s", "cache_cleanup_s",
        "memory_snapshot_s", "worker_initialization_s", "bank_build_s", "reference_selection_s",
        "reference_validation_before_s", "reference_validation_after_s", "worker_job_total_s"))}
    public = app._public_local({"metrics": dict(expected, raw="OWNED_PRIVATE_TRANSCRIPT",
        model_load_s=float("nan"), prompt_build_s=-1, synthesis_s="OWNED_PRIVATE_TRANSCRIPT")})
    assert public["metrics"] == expected
