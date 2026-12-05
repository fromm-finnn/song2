from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Emotion(str, Enum):
    neutral = "neutral"
    happy = "happy"
    shy = "shy"
    angry = "angry"
    worried = "worried"
    surprised = "surprised"


class CharacterResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    dialogue: str = Field(min_length=1, max_length=2000, description="송이의 자연스러운 한국어 반말 대사. 인사는 짧게, 이야기나 감정은 필요만큼 충분히. 행동 지문이나 마크다운 없이 발화할 말만.")
    emotion: Emotion = Field(description="사용자 감정 분류가 아니라 맥락과 성격에 따른 송이 자신의 표현 감정")
    intensity: float = Field(ge=0.0, le=1.0, allow_inf_nan=False, strict=True)
    voice_style: str = Field(min_length=1, max_length=300, description="대사와 감정에 어울리는 짧은 영어 발화 스타일")


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class DebugInfo(BaseModel):
    llm_latency_ms: float = 0.0
    tts_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    mode: str = "mock"

