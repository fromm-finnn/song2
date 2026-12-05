import base64
import io
import json
import wave

import httpx
import pytest

from core.llm import api_error
from core.schemas import CharacterResponse
from core.tts import GeminiTTS, MockTTS, TTSError, build_tts_request, validate_wav


def response(emotion="happy", intensity=0.8):
    return CharacterResponse(dialogue="정말 잘됐다! 나도 기뻐.", emotion=emotion,
                             intensity=intensity, voice_style="warm, cheerful")


def wav_bytes():
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "uncompressed"))
        wav.writeframes(b"\x00\x00" * 2400)
    return stream.getvalue()


def payload(data=None):
    return {"status": "completed", "steps": [{"type": "model_output", "content": [
        {"type": "audio", "mime_type": "audio/wav", "data": base64.b64encode(wav_bytes() if data is None else data).decode()}
    ]}]}


def test_conditions_change_only_metadata_not_dialogue_model_voice():
    baseline = build_tts_request(response(), "same-model", "Aoede", "baseline")
    proposed = build_tts_request(response(), "same-model", "Aoede", "proposed")
    content = proposed["input"][0]["content"][0]
    annotations = content.pop("annotations")
    assert proposed == baseline
    assert content["text"] == response().dialogue
    assert "0.80" in annotations[0]["style"] and "warm, cheerful" in annotations[0]["style"]
    assert annotations[0]["type"] == "speech_metadata"


def test_real_rest_shape_and_wav_persistence(tmp_path):
    seen = []
    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=payload())
    tts = GeminiTTS("offline-key", "test-tts", "Aoede", tmp_path, transport=httpx.MockTransport(handler))
    result = tts.generate(response())
    assert len(seen) == 1 and seen[0].url.path == "/v1beta/interactions"
    assert seen[0].headers["x-goog-api-key"] == "offline-key"
    request = json.loads(seen[0].content)
    assert request["generation_config"]["speech_config"] == [{"voice": "Aoede"}]
    assert request["store"] is False and request["stream"] is False
    from pathlib import Path
    assert Path(result.path).read_bytes() == wav_bytes()
    assert result.latency_ms >= 0 and result.mode == "proposed" and not result.simulated


@pytest.mark.parametrize("code,body,category", [
    (401, {}, "authentication"), (403, {}, "permission"),
    (403, {"error": {"message": "billing disabled SECRET"}}, "billing_required"),
    (404, {}, "model_access"),
    (429, {"error": {"message": "rate limit per minute SECRET"}}, "rate_limit"),
    (429, {"error": {"message": "daily quota exceeded SECRET"}}, "quota_exceeded"),
    (504, {}, "timeout"),
])
def test_errors_separate_auth_rate_quota_and_never_retry(tmp_path, code, body, category):
    seen = []
    def handler(request):
        seen.append(request)
        return httpx.Response(code, json=body)
    tts = GeminiTTS("SECRET", "test", "Aoede", tmp_path, transport=httpx.MockTransport(handler))
    with pytest.raises(TTSError) as error:
        tts.generate(response())
    assert error.value.category == category
    assert "SECRET" not in str(error.value) and len(seen) == 1
    assert not list(tmp_path.glob("*.wav"))


@pytest.mark.parametrize("data", [b"not-a-wav", b"RIFF", wav_bytes()[:-10]])
def test_bad_audio_is_rejected(tmp_path, data):
    tts = GeminiTTS("offline", "test", "Aoede", tmp_path,
                    transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload(data))))
    with pytest.raises(TTSError, match="WAV"):
        tts.generate(response())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("body,code", [
    ({"status": "in_progress"}, "incomplete_audio"),
    ({"status": "completed", "steps": []}, "empty_audio"),
    ({"steps": [{"type": "model_output", "content": [{"type": "audio", "data": "%%%"}]}]}, "invalid_audio"),
])
def test_incomplete_empty_invalid_base64(tmp_path, body, code):
    tts = GeminiTTS("offline", "test", "Aoede", tmp_path,
                    transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body)))
    with pytest.raises(TTSError) as error:
        tts.generate(response())
    assert error.value.code == code


def test_timeout_one_attempt_and_no_key_no_attempt(tmp_path):
    seen = []
    def timeout(request):
        seen.append(request)
        raise httpx.ReadTimeout("SECRET")
    transport = httpx.MockTransport(timeout)
    with pytest.raises(TTSError) as error:
        GeminiTTS("offline", "test", "Aoede", tmp_path, transport=transport).generate(response())
    assert error.value.code == "timeout" and len(seen) == 1
    with pytest.raises(TTSError) as error:
        GeminiTTS("", "test", "Aoede", tmp_path, transport=transport).generate(response())
    assert error.value.code == "missing_api_key" and len(seen) == 1


def test_mock_audio_is_explicitly_marked_as_a_tone(tmp_path):
    result = MockTTS(tmp_path).generate(response(), "baseline")
    assert result.simulated and result.provider == "mock" and result.style is None
    from pathlib import Path
    validate_wav(Path(result.path).read_bytes())


def test_quota_error_details_are_not_returned():
    error = api_error(429, {"error": {"message": "SECRET quota exceeded", "details": [{"quotaId": "PerDay"}]}})
    assert error.category == "quota_exceeded" and "SECRET" not in str(error)
