"""Small replaceable TTS interface. Gemini 3.8 official REST, no SDK upgrade.

Reference: https://aistudio.google.com/docs/speech-generation
speech_metadata keeps directing instructions out of the verbatim transcript.
"""
import base64
import binascii
import io
import math
import struct
import time
import uuid
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Protocol

import httpx

from .llm import LLMError, api_error
from .schemas import CharacterResponse

TTSMode = Literal["baseline", "proposed"]
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/interactions"
STYLE_GUIDES = {
    "neutral": "relaxed, comfortable conversational delivery",
    "happy": "bright, lively, warm cheerful intonation",
    "shy": "gentle and bashful, slightly hesitant but still intelligible",
    "angry": "firm, restrained tension, never shouting or aggressive",
    "worried": "calm, caring, concerned and reassuring",
    "surprised": "genuine surprise with a small natural change in pace",
}


class TTSError(LLMError):
    pass


@dataclass(frozen=True)
class AudioResult:
    path: str
    mode: TTSMode
    provider: str
    model: str
    voice: str
    latency_ms: float
    style: str | None
    simulated: bool = False

    def to_dict(self):
        return asdict(self)


class TTSProvider(Protocol):
    model: str
    voice: str
    provider: str

    def generate(self, response: CharacterResponse, mode: TTSMode = "proposed") -> AudioResult: ...


def speech_style(response: CharacterResponse) -> str:
    return ("Natural colloquial Korean, spoken one-to-one by a warm 26-year-old adult woman to a close friend. "
            "Conversational phrasing and varied sentence endings, comfortable pace and small natural pauses. "
            "Not an announcer, customer-service assistant, formal narration or exaggerated anime performance. "
            "Do not add words, fillers, laughter or stage directions absent from the verbatim transcript. "
            f"{STYLE_GUIDES[response.emotion.value]}. "
            f"Emotion intensity {response.intensity:.2f} of 1.00; scale expressiveness accordingly. "
            f"Delivery: {response.voice_style}. Preserve the selected voice identity and timbre. "
            "Subtle, believable expression, not exaggerated acting.")


def build_tts_request(response: CharacterResponse, model: str, voice: str, mode: TTSMode):
    if mode not in {"baseline", "proposed"}:
        raise ValueError("TTS mode must be baseline or proposed")
    # The identical dialogue/voice/model is used for both conditions.
    content = {"type": "text", "text": response.dialogue}
    if mode == "proposed":
        content["annotations"] = [{"type": "speech_metadata", "style": speech_style(response)}]
    return {"model": model, "input": [{"type": "user_input", "content": [content]}],
            "response_format": {"type": "audio", "mime_type": "audio/wav"},
            "generation_config": {"speech_config": [{"voice": voice}]}, "stream": False,
            "store": False}


def validate_wav(data: bytes):
    if len(data) > 30 * 1024 * 1024:
        raise TTSError("audio_too_large", "생성 음성이 크기 제한을 초과했어.")
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            if wav.getnchannels() not in {1, 2} or wav.getsampwidth() != 2 or wav.getnframes() <= 0:
                raise ValueError("Unsupported PCM")
            frames = wav.readframes(wav.getnframes())
            if len(frames) != wav.getnframes() * wav.getnchannels() * wav.getsampwidth():
                raise ValueError("Truncated WAV")
    except (wave.Error, EOFError, ValueError):
        raise TTSError("invalid_audio", "TTS가 유효한 PCM WAV 음성을 반환하지 않았어.") from None


class GeminiTTS:
    provider = "gemini-rest"

    def __init__(self, api_key: str, model: str, voice: str, output_dir: Path,
                 timeout_seconds: float = 45, transport=None):
        self._api_key = api_key
        self.model, self.voice, self.output_dir = model, voice, Path(output_dir)
        self.timeout_seconds, self.transport = timeout_seconds, transport

    def generate(self, response: CharacterResponse, mode: TTSMode = "proposed") -> AudioResult:
        if not self._api_key:
            raise TTSError("missing_api_key", "TTS에 사용할 GEMINI_API_KEY가 없어. .env 설정 후 재시작해줘.")
        body = build_tts_request(response, self.model, self.voice, mode)
        start = time.perf_counter()
        try:
            # HTTPTransport retries default to zero. No polling, fallback or repair calls.
            with httpx.Client(timeout=self.timeout_seconds, transport=self.transport) as client:
                result = client.post(ENDPOINT, headers={"x-goog-api-key": self._api_key}, json=body)
            if result.status_code >= 400:
                try:
                    details = result.json()
                except ValueError:
                    details = {}
                error = api_error(result.status_code, details)
                raise TTSError(error.code, str(error), error.category)
            payload = result.json()
            if payload.get("status") not in {None, "completed"}:
                raise TTSError("incomplete_audio", "TTS가 완료된 음성을 반환하지 않았어. 자동 후속 호출은 하지 않았어.")
            blocks = [block for step in payload.get("steps", []) if step.get("type") == "model_output"
                      for block in step.get("content", []) if block.get("type") == "audio"]
            # Unary 3.8 responses contain one complete WAV, not raw PCM chunks.
            if len(blocks) != 1 or not blocks[0].get("data"):
                raise TTSError("empty_audio", "TTS 응답에 완성된 음성이 없어. 텍스트와 이미지는 유지했어.")
            data = base64.b64decode(blocks[0]["data"], validate=True)
            validate_wav(data)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            path = self.output_dir / f"{uuid.uuid4().hex}_{mode}.wav"
            path.write_bytes(data)
            return AudioResult(str(path), mode, self.provider, self.model, self.voice,
                               round((time.perf_counter() - start) * 1000, 2),
                               speech_style(response) if mode == "proposed" else None)
        except TTSError:
            raise
        except (httpx.TimeoutException, TimeoutError):
            raise TTSError("timeout", "TTS 응답 시간이 초과됐어. 텍스트와 이미지는 유지했어.") from None
        except httpx.RequestError:
            raise TTSError("connection", "TTS에 연결할 수 없어. 네트워크를 확인해줘.") from None
        except (ValueError, TypeError, binascii.Error):
            raise TTSError("invalid_audio", "TTS 음성 응답의 형식이 올바르지 않아.") from None
        except OSError:
            raise TTSError("audio_save_error", "생성 음성을 저장하지 못했어. 저장 경로와 권한을 확인해줘.") from None
        except Exception:
            raise TTSError("tts_error", "음성 생성에 실패했어. 텍스트와 이미지는 유지했어.") from None


class MockTTS:
    """A short test tone, NOT synthesized speech and NOT a voice experiment."""
    provider, model = "mock", "mock-test-tone"

    def __init__(self, output_dir: Path, voice: str = "Aoede"):
        self.output_dir, self.voice = Path(output_dir), voice

    def generate(self, response: CharacterResponse, mode: TTSMode = "proposed") -> AudioResult:
        build_tts_request(response, self.model, self.voice, mode)
        start = time.perf_counter()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"{uuid.uuid4().hex}_{mode}_mock.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            frames = [int(1500 * math.sin(2 * math.pi * 440 * i / 24000) * min(1, i / 500, (12000 - i) / 500)) for i in range(12000)]
            wav.writeframes(struct.pack("<" + "h" * len(frames), *frames))
        return AudioResult(str(path), mode, self.provider, self.model, self.voice,
                           round((time.perf_counter() - start) * 1000, 2),
                           speech_style(response) if mode == "proposed" else None, simulated=True)
