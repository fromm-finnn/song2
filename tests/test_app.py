from pathlib import Path

import pytest

import app
from core.llm import GeminiLLM, MockLLM
from core.schemas import CharacterResponse, Emotion


@pytest.fixture
def session(monkeypatch, tmp_path):
    from core.tts import MockTTS
    monkeypatch.setattr(app, "LLM", MockLLM())
    monkeypatch.setattr(app, "TTS", MockTTS(tmp_path / "audio"))
    monkeypatch.setattr(app, "RESULTS_DIR", tmp_path / "results")
    state = app.new_session()
    yield state
    app.forget_session(state)


@pytest.mark.parametrize("text,emotion", [
    ("오늘 산책하고 왔어.", "neutral"), ("준비하던 회사에 합격했어!", "happy"),
    ("오늘 너무 힘들었어.", "worried"), ("송이는 정말 예쁘고 다정해.", "shy"),
    ("갑자기 공연 티켓에 당첨됐어!", "surprised"), ("미안, 너와 한 약속을 어겼어.", "angry"),
    ("회사 일 때문에 짜증나.", "worried"),
])
def test_scenarios_validate_and_select_exact_image(session, text, emotion):
    chat, asset, label, intensity, debug, state, entry, status = app.respond(text, [], session)
    assert label == emotion
    assert Path(asset).is_file() and Path(asset).name == emotion + ".webp"
    assert CharacterResponse.model_validate(debug["structured_output"]).emotion.value == emotion
    assert chat[-1]["content"] == debug["structured_output"]["dialogue"]
    assert 0 <= intensity <= 1 and debug["llm_latency_ms"] >= 0
    assert len(app.MEMORY.get(state["session_id"])) == 2
    assert entry == "" and status == "응답 완료"


def test_session_isolation_name_interest_and_reset(session):
    other = app.new_session()
    assert session["session_id"] != other["session_id"]
    chat, *_, state, _, _ = app.respond("내 이름은 민수야. 나는 웹툰을 좋아해.", [], session)
    result = app.respond("내 이름 기억해?", chat, state)
    assert "민수" in result[0][-1]["content"]
    interest = app.respond("내가 뭘 좋아한다고 했지?", result[0], state)
    assert "웹툰" in interest[0][-1]["content"]
    isolated = app.respond("내 이름 기억해?", [], other)
    assert "민수" not in isolated[0][-1]["content"]
    reset = app.reset(state)
    assert not app.MEMORY.get(state["session_id"])
    assert reset[0] == [] and reset[5]["session_id"] != state["session_id"]
    assert "민수" not in app.respond("내 이름 기억해?", [], reset[5])[0][-1]["content"]
    app.forget_session(other)


def test_live_failure_preserves_previous_image_history_and_input(session, monkeypatch):
    first = app.respond("합격했어!", [], session)
    monkeypatch.setattr(app, "LLM", GeminiLLM("", "test-flash"))
    failed = app.respond("안녕", first[0], first[5])
    assert failed[0] == first[0] and failed[1:4] == first[1:4]
    assert len(app.MEMORY.get(session["session_id"])) == 2
    assert failed[6] == "안녕" and "오류" in failed[7]
    assert failed[4]["mode"] == "live" and failed[4]["structured_output"] is None
    assert failed[4]["error"]["code"] == "missing_api_key"


@pytest.mark.parametrize("text", ["   ", "x" * 4001, "bad\x00message"])
def test_bad_input_makes_no_provider_call(session, monkeypatch, text):
    def forbidden(*args):
        pytest.fail("Invalid input called provider")
    monkeypatch.setattr(app.LLM, "generate", forbidden)
    result = app.respond(text, [], session)
    assert result[0] == [] and "오류" in result[7]
    assert not app.MEMORY.get(session["session_id"])


def test_ui_yields_loading_then_reenables_controls(session):
    steps = list(app.respond_ui("안녕", [], session))
    assert steps[0][6] == "응답 생성 중…"
    assert all(control["interactive"] is False for control in steps[0][7:9])
    assert steps[0][9]["interactive"] is True  # Reset can cancel during generation.
    assert all(control["interactive"] is True for control in steps[-1][7:10])
    assert steps[-1][6] == "응답 완료"


def test_ui_recovers_controls_after_live_error(session, monkeypatch):
    monkeypatch.setattr(app, "LLM", GeminiLLM("", "test-flash"))
    steps = list(app.respond_ui("안녕", [], session))
    assert steps[-1][4]["error"]["code"] == "missing_api_key"
    assert all(control["interactive"] is True for control in steps[-1][7:10])


def test_conversation_wrapper_keeps_text_memory_and_reset(session, monkeypatch):
    from core.chat_ui import plain_history
    monkeypatch.setattr(app, 'LLM', MockLLM())
    first = list(app.conversation_ui('내 이름은 민수야.', [], session, False))[-1]
    second = list(app.conversation_ui('내 이름 기억해?', first[0], first[5], False))[-1]
    assert '민수' in plain_history(second[0])[-1]['content']
    assert len(app.MEMORY.get(session['session_id'])) == 4
    cleared = app.reset_ui(second[5])
    assert cleared[0] == [] and not cleared[5].get('ui_clips')
    assert not app.MEMORY.get(session['session_id'])


def test_conversation_wrapper_never_echoes_client_file_media(session, monkeypatch):
    monkeypatch.setattr(app, 'LLM', MockLLM())
    history = [{'role': 'assistant', 'content': {'path': 'C:/private/not-audio.wav'}}]
    steps = list(app.conversation_ui('안녕', history, session, False))
    assert all(isinstance(row['content'], str) for step in steps if isinstance(step[0], list) for row in step[0])


def test_sliding_window_passes_roles_and_loses_old_information(monkeypatch):
    from core.memory import SlidingWindowMemory
    memory = SlidingWindowMemory(4)
    monkeypatch.setattr(app, "MEMORY", memory)
    monkeypatch.setattr(app, "LLM", MockLLM())
    state = app.new_session()
    history = []
    for text in ["내 이름은 민수야.", "안녕", "산책했어"]:
        result = app.respond(text, history, state)
        history, state = result[0], result[5]
    assert [turn.role for turn in memory.get(state["session_id"])] == ["user", "assistant"] * 2
    result = app.respond("내 이름 기억해?", history, state)
    assert "민수" not in result[0][-1]["content"]
    assert result[4]["context_messages"] == 4
