from core.llm import MockLLM
from core.memory import SlidingWindowMemory
from core.schemas import Emotion


def test_mock_emotion_and_schema():
    result = MockLLM().generate("오늘 성공했어!", [], "persona")
    assert result.emotion is Emotion.happy
    assert 0 <= result.intensity <= 1


def test_memory_is_session_scoped_and_sliding():
    memory = SlidingWindowMemory(max_turns=2)
    memory.add("a", "user", "one")
    memory.add("a", "assistant", "two")
    memory.add("a", "user", "three")
    memory.add("b", "user", "other")
    assert [turn.content for turn in memory.get("a")] == ["two", "three"]
    assert [turn.content for turn in memory.get("b")] == ["other"]

