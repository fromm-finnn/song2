import json

import httpx
import pytest
from google.genai import types

from core.llm import GeminiLLM, LLMError, build_persona, genai
from core.schemas import CharacterResponse, ChatTurn, Emotion


VALID = {"dialogue": "잘됐다, 민수! 준비하던 발표도 잘 끝났다니 나도 기뻐.",
         "emotion": "happy", "intensity": 0.85, "voice_style": "bright, cheerful"}


def install_transport(monkeypatch, payload=None, status=200, finish="STOP", failure=None):
    """Exercise the real SDK request/response serialization, with no network."""
    original_client = genai.Client
    requests, options = [], []

    def handler(request):
        requests.append(request)
        if failure:
            raise failure
        if status != 200:
            return httpx.Response(status, json={"error": {"code": status, "message": "SECRET-provider-message", "status": "RESOURCE_EXHAUSTED"}})
        text = json.dumps(VALID if payload is None else payload, ensure_ascii=False)
        return httpx.Response(200, json={"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": finish}]})

    def factory(**kwargs):
        http_options = kwargs["http_options"]
        options.append(http_options)
        http_options.client_args = {"transport": httpx.MockTransport(handler), "trust_env": False}
        return original_client(**kwargs)

    monkeypatch.setattr(genai, "Client", factory)
    return requests, options


def test_real_sdk_serialization_persona_roles_schema_and_one_attempt(monkeypatch):
    requests, options = install_transport(monkeypatch)
    llm = GeminiLLM("offline-test-key", "configured-flash", timeout_seconds=12)
    persona = build_persona({"name": "송이", "age": 26}, "자연스러운 반말, 1~3문장")
    history = [ChatTurn(role="user", content="내 이름은 민수야."), ChatTurn(role="assistant", content="반가워, 민수!")]
    result = llm.generate("발표 끝났어!", history, persona)
    assert result.emotion == Emotion.happy
    assert len(requests) == 1
    assert "configured-flash:generateContent" in str(requests[0].url)
    body = json.loads(requests[0].content)
    assert [content["role"] for content in body["contents"]] == ["user", "model", "user"]
    assert body["contents"][0]["parts"][0]["text"] == "내 이름은 민수야."
    assert "송이" in body["systemInstruction"]["parts"][0]["text"]
    config = body["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"] == CharacterResponse.model_json_schema()
    assert options[0].retry_options.attempts == 1
    assert options[0].timeout == 12000


def test_explicit_low_thinking_serializes_without_an_extra_request(monkeypatch):
    requests, _ = install_transport(monkeypatch)
    GeminiLLM("offline", "test-flash", thinking_level="low").generate("안녕", [], "persona")
    assert len(requests) == 1
    assert json.loads(requests[0].content)["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "LOW"}
    assert json.loads(requests[0].content)["generationConfig"]["responseJsonSchema"] == CharacterResponse.model_json_schema()
    assert json.loads(requests[0].content)["contents"][-1]["parts"][0]["text"] == "안녕"


@pytest.mark.parametrize("model,expected_temperature", [
    ("gemini-3.5-flash-lite", None), ("gemini-3.8-flash", None),
    ("models/gemini-3.8-flash", None), ("gemini-4-hydrogen", None),
    ("gemini-2.5-flash", 0.7),
])
def test_sampling_parameters_match_model_family(monkeypatch, model, expected_temperature):
    requests, _ = install_transport(monkeypatch)
    GeminiLLM("offline", model, temperature=0.7).generate("안녕", [], "persona")
    config = json.loads(requests[0].content)["generationConfig"]
    assert "candidateCount" not in config  # Provider default is one; not supported on Gemini 3/4.
    assert config.get("temperature") == expected_temperature
    assert len(requests) == 1


@pytest.mark.parametrize("patch", [
    {"emotion": "sad"}, {"intensity": 1.5}, {"intensity": "0.5"},
    {"dialogue": "  "}, {"voice_style": ""}, {"unexpected": "field"},
])
def test_invalid_model_json_is_rejected_not_faked(monkeypatch, patch):
    requests, _ = install_transport(monkeypatch, {**VALID, **patch})
    with pytest.raises(LLMError) as caught:
        GeminiLLM("offline", "test-flash").generate("안녕", [], "persona")
    assert caught.value.code == "invalid_output"
    assert len(requests) == 1


@pytest.mark.parametrize("status", [400, 401, 403, 404, 429, 503])
def test_sdk_errors_are_sanitized_and_not_retried(monkeypatch, status):
    requests, _ = install_transport(monkeypatch, status=status)
    with pytest.raises(LLMError) as caught:
        GeminiLLM("offline-key-SECRET", "test-flash").generate("안녕", [], "persona")
    assert caught.value.code == f"api_{status}"
    assert "SECRET" not in str(caught.value)
    assert len(requests) == 1


@pytest.mark.parametrize("failure,code", [(httpx.ReadTimeout("SECRET"), "timeout"), (httpx.ConnectError("SECRET"), "connection")])
def test_transport_errors_are_not_retried(monkeypatch, failure, code):
    requests, _ = install_transport(monkeypatch, failure=failure)
    with pytest.raises(LLMError) as caught:
        GeminiLLM("offline", "test-flash").generate("안녕", [], "persona")
    assert caught.value.code == code
    assert "SECRET" not in str(caught.value)
    assert len(requests) == 1


def test_missing_key_never_creates_a_client(monkeypatch):
    def forbidden(**kwargs):
        pytest.fail("Missing-key request should not create client")
    monkeypatch.setattr(genai, "Client", forbidden)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiLLM("", "test-flash").generate("안녕", [], "persona")


@pytest.mark.parametrize("finish,code", [("MAX_TOKENS", "truncated"), ("SAFETY", "blocked")])
def test_incomplete_or_blocked_output_is_not_saved(monkeypatch, finish, code):
    install_transport(monkeypatch, finish=finish)
    with pytest.raises(LLMError) as caught:
        GeminiLLM("offline", "test-flash").generate("안녕", [], "persona")
    assert caught.value.code == code


@pytest.mark.parametrize("response,code", [
    (types.GenerateContentResponse(), "empty_response"),
    (types.GenerateContentResponse(prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason="SAFETY")), "blocked"),
    (types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(parts=[types.Part(text="not json")]), finish_reason="STOP")]), "invalid_output"),
])
def test_empty_blocked_and_malformed_responses(monkeypatch, response, code):
    from unittest.mock import MagicMock
    client = MagicMock()
    client.__enter__.return_value = client
    client.models.generate_content.return_value = response
    monkeypatch.setattr(genai, "Client", lambda **kwargs: client)
    with pytest.raises(LLMError) as caught:
        GeminiLLM("offline", "test-flash").generate("안녕", [], "persona")
    assert caught.value.code == code
    client.models.generate_content.assert_called_once()
