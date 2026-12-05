import json
from pathlib import Path

import pytest

import app
from core.llm import MockLLM
from core.tts import MockTTS, TTSError


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "LLM", MockLLM())
    monkeypatch.setattr(app, "RESULTS_DIR", tmp_path / "results")
    state = app.new_session()
    # Match the selected session voice, not MockTTS's historical Aoede default.
    # Otherwise voice_provider legitimately creates a different provider and
    # bypasses this fixture's spies/failure injections after a user saves Voice.
    monkeypatch.setattr(app, "TTS", MockTTS(tmp_path / "audio", voice=state["voice"]))
    yield state, tmp_path
    app.forget_session(state)


def test_text_image_yield_before_any_audio_and_baseline_is_opt_in(setup, monkeypatch):
    state, directory = setup
    calls = []
    original = app.TTS.generate
    def generate(response, mode):
        calls.append(mode)
        return original(response, mode)
    monkeypatch.setattr(app.TTS, "generate", generate)
    stream = app.respond_ui("취업에 성공했어!", [], state, True, True, "case01")
    next(stream)  # loading
    text_step = next(stream)
    assert text_step[0][-1]["role"] == "assistant" and text_step[2] == "happy"
    assert calls == [] and text_step[10] is None
    final = next(stream)
    assert calls == ["proposed"]
    assert final[10]["autoplay"] is True and Path(final[10]["value"]).is_file()
    assert final[13] == final[10]["value"]
    assert final[14]["baseline"] is None and final[14]["test_case_id"] == "case01"
    with pytest.raises(StopIteration):
        next(stream)
    saved = list((directory / "results").glob("*.json"))
    record = json.loads(saved[0].read_text(encoding="utf-8"))
    assert record["subjective_scores"] is None and record["proposed"]["simulated"]
    assert record["end_to_end_latency_ms"] >= record["llm_latency_ms"]


def test_message_audio_stays_attached_across_two_turns_without_entering_memory(setup, monkeypatch):
    from core.chat_ui import plain_history
    import gradio as gr
    state, directory = setup
    monkeypatch.setattr(app, 'AUDIO_DIR', directory / 'audio')
    first = list(app.conversation_ui('안녕', [], state, True, False))[-1]
    second = list(app.conversation_ui('합격했어!', first[0], first[5], True, False))[-1]
    assert len(plain_history(second[0])) == 4
    assert len([item for item in second[0] if isinstance(item['content'], gr.Audio)]) == 2
    assert [clip['position'] for clip in second[5]['ui_clips']] == [1, 3]
    assert len(app.MEMORY.get(state['session_id'])) == 4
    assert all(isinstance(turn.content, str) for turn in app.MEMORY.get(state['session_id']))


def test_comparison_reuses_proposed_same_text_model_voice_and_is_cached(setup, monkeypatch):
    state, _ = setup
    calls = []
    original = app.TTS.generate
    def generate(response, mode):
        calls.append((response.dialogue, mode, app.TTS.model, app.TTS.voice))
        return original(response, mode)
    monkeypatch.setattr(app.TTS, "generate", generate)
    chat_result = list(app.respond_ui("성공했어!", [], state, True, False))[-1]
    comparison = list(app.compare_ui(chat_result[5], "compare01"))[-1]
    assert [item[1] for item in calls] == ["proposed", "baseline"]
    assert calls[0][0] == calls[1][0] and calls[0][2:] == calls[1][2:]
    assert comparison[12] and comparison[13]
    list(app.compare_ui(comparison[5], "compare01"))
    assert len(calls) == 2


def test_tts_disabled_no_audio_but_explicit_comparison_can_generate_both(setup, monkeypatch):
    state, _ = setup
    calls = []
    original = app.TTS.generate
    def generate(response, mode):
        calls.append(mode)
        return original(response, mode)
    monkeypatch.setattr(app.TTS, "generate", generate)
    final = list(app.respond_ui("안녕", [], state, False, False))[-1]
    assert not calls and final[10]["value"] is None
    list(app.compare_ui(final[5]))
    assert calls == ["proposed", "baseline"]


def test_tts_failure_keeps_text_image_memory_and_controls(setup, monkeypatch):
    state, _ = setup
    def fail(*args):
        raise TTSError("api_429", "무료 Quota 초과", "quota_exceeded")
    monkeypatch.setattr(app.TTS, "generate", fail)
    final = list(app.respond_ui("성공했어!", [], state, True, True))[-1]
    assert final[0][-1]["role"] == "assistant" and final[2] == "happy"
    assert final[10]["value"] is None and "TTS 오류" in final[11]
    assert final[4]["tts_error"]["category"] == "quota_exceeded"
    assert len(app.MEMORY.get(state["session_id"])) == 2
    assert all(item["interactive"] for item in final[7:10])


def test_reset_after_text_suppresses_tts_and_late_playback(setup, monkeypatch):
    state, _ = setup
    stream = app.respond_ui("성공했어!", [], state, True, True)
    next(stream)
    text_step = next(stream)
    reset = app.reset_ui(text_step[5])
    assert reset[10] is None and reset[12:14] == (None, None)
    assert list(stream) == []
    assert not app.MEMORY.get(state["session_id"])


def test_reset_during_audio_suppresses_completed_old_audio(setup, monkeypatch):
    state, _ = setup
    original = app.TTS.generate
    def generate(response, mode):
        result = original(response, mode)
        app.reset_ui(state)
        return result
    monkeypatch.setattr(app.TTS, "generate", generate)
    steps = list(app.respond_ui("성공했어!", [], state, True, True))
    assert len(steps) == 2 and steps[-1][10] is None
    assert not app.MEMORY.get(state["session_id"])


def test_duplicate_submission_does_not_call_llm(setup, monkeypatch):
    state, _ = setup
    first = app.respond_ui("안녕", [], state, True, False)
    next(first)
    assert list(app.respond_ui("안녕", [], state, True, False)) == []
    first.close()


def test_reset_during_llm_prevents_memory_commit(setup, monkeypatch):
    state, _ = setup
    original = app.LLM.generate
    def generate(*args):
        response = original(*args)
        app.reset_ui(state)
        return response
    monkeypatch.setattr(app.LLM, "generate", generate)
    steps = list(app.respond_ui("안녕", [], state, True, False))
    assert len(steps) == 1 and not app.MEMORY.get(state["session_id"])


def test_missing_image_explicit_error_preserves_last_asset(setup, monkeypatch, tmp_path):
    state, _ = setup
    neutral = tmp_path / "neutral.webp"
    neutral.write_bytes(b"test placeholder (not rendered)")
    monkeypatch.setattr(app, "ASSET_DIR", tmp_path)
    result = app.respond("성공했어!", [], state)
    assert "오류" in result[7] and "이미지" in result[7]
    assert result[1] == str(neutral) and not result[0]


def test_autoplay_off_and_initial_audio_clear(setup):
    state, _ = setup
    steps = list(app.respond_ui("안녕", [], state, True, False))
    assert steps[0][10] is None and steps[-1][10]["autoplay"] is False


def test_comparison_stops_after_first_quota_failure(setup, monkeypatch):
    state, _ = setup
    final = list(app.respond_ui("안녕", [], state, False, False))[-1]
    calls = []
    def fail(response, mode):
        calls.append(mode)
        raise TTSError("api_429", "Quota", "quota_exceeded")
    monkeypatch.setattr(app.TTS, "generate", fail)
    comparison = list(app.compare_ui(final[5]))[-1]
    assert calls == ["proposed"] and "비교 오류" in comparison[6]


def test_requested_research_memory_sequence_in_mock(setup):
    state, _ = setup
    history = []
    for text in ["나는 요즘 음성 AI를 연구하고 있어.", "그런데 실험 결과가 생각보다 잘 안 나와.", "내가 어떤 분야를 연구한다고 했지?"]:
        result = app.respond(text, history, state)
        history, state = result[0], result[5]
    assert "음성 AI" in history[-1]["content"]


def test_live_error_is_recorded_without_a_mock_dialogue(setup, monkeypatch):
    from core.llm import GeminiLLM
    state, directory = setup
    monkeypatch.setattr(app, "LLM", GeminiLLM("", "test-flash"))
    final = list(app.respond_ui("안녕", [], state, True, False, "failed-case"))[-1]
    records = list((directory / "results").glob("*.json"))
    assert len(records) == 1 and final[0] == []
    record = json.loads(records[0].read_text(encoding="utf-8"))
    assert record["test_case_id"] == "failed-case" and record["structured_output"] is None
    assert record["proposed"] is None and record["error"]["code"] == "missing_api_key"
