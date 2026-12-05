import json
import re
from typing import Sequence

import httpx
from google import genai
from google.genai import errors, types
from pydantic import ValidationError

from .schemas import CharacterResponse, ChatTurn, Emotion


class LLMError(RuntimeError):
    """Safe user-facing message; no raw SDK exceptions or keys."""

    def __init__(self, code: str, message: str, category: str | None = None):
        self.code = code
        self.category = category or code
        super().__init__(message)


def api_error(status: int, details=None) -> LLMError:
    """Inspect provider details privately; return only fixed, redacted messages."""
    details_text = json.dumps(details or {}, ensure_ascii=True).lower()
    category = "provider_error"
    if status == 429:
        daily = any(token in details_text for token in ("perday", "per_day", "daily", "limit: 0", '"quotavalue": "0"'))
        quota = daily or ("quota" in details_text and not any(token in details_text for token in ("perminute", "per_minute", "rate")))
        category = "quota_exceeded" if quota else "rate_limit"
        message = ("무료 할당량이 없거나 일일 Quota를 초과했어. AI Studio 사용량을 확인해줘. 유료로 전환하거나 자동 재시도하지 않았어."
                   if quota else "요청 빈도 제한(Rate Limit)에 도달했어. 잠시 후 직접 다시 보내줘.")
    elif status in {401, 403} or "api_key_invalid" in details_text:
        category = "authentication" if status == 401 or "api_key_invalid" in details_text else "permission"
        message = "API Key 인증 또는 권한을 확인해줘. Key 자체는 화면이나 로그에 출력하지 않았어."
        if "billing" in details_text:
            category, message = "billing_required", "이 모델에는 결제 설정이 필요해. 승인 없이 결제나 유료 호출을 진행하지 않았어."
    elif status == 404:
        category, message = "model_access", "설정한 모델에 접근할 수 없어. 모델명과 계정의 이용 가능 모델을 확인해줘."
    elif status in {408, 504}:
        category, message = "timeout", "Gemini 서버 응답 시간이 초과됐어. 자동 재시도는 하지 않았어."
    elif status == 400:
        category, message = "request_format", "요청 형식 또는 모델 설정을 확인해줘."
    else:
        message = "Gemini 서버에서 오류가 발생했어. 자동 재시도는 하지 않았어."
    return LLMError(f"api_{status}", message, category)


def build_persona(profile: dict, system_prompt: str) -> str:
    persona = {key: value for key, value in profile.items() if key != "voice"}
    return system_prompt.strip() + "\n\n캐릭터 프로필:\n" + json.dumps(persona, ensure_ascii=False)


class GeminiLLM:
    mode = "live"

    def __init__(self, api_key: str, model: str, timeout_seconds: float = 30,
                 temperature: float = 1.0, max_output_tokens: int = 2048, thinking_level: str | None = None):
        self._api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.thinking_level = thinking_level

    def generate(self, user_text: str, history: Sequence[ChatTurn], persona: str) -> CharacterResponse:
        if not self._api_key:
            raise LLMError("missing_api_key", "Live Mode에 GEMINI_API_KEY가 없어. 프로젝트 .env를 설정한 뒤 앱을 재시작해줘.")
        contents = [types.Content(role="model" if turn.role == "assistant" else "user",
                                  parts=[types.Part(text=turn.content)]) for turn in history]
        contents.append(types.Content(role="user", parts=[types.Part(text=user_text)]))
        try:
            # Exactly one attempt per submitted message; no hidden paid retries.
            with genai.Client(api_key=self._api_key, vertexai=False, http_options=types.HttpOptions(
                timeout=int(self.timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
                # SDK 2.8 serializes ThinkingConfig's nested field as snake_case.
                # Use its supported extra_body merge for the explicit REST field.
                extra_body={"generationConfig": {"thinkingConfig": {"thinkingLevel": self.thinking_level.upper()}}} if self.thinking_level else None,
            )) as client:
                response = client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=persona,
                        response_mime_type="application/json",
                        response_json_schema=CharacterResponse.model_json_schema(),
                        # Gemini 3 uses default sampling; 3.6+ ignores this field.
                        # Omit it for Gemini 3/4, preserving older model settings.
                        temperature=None if self.model.rsplit("/", 1)[-1].startswith(("gemini-3", "gemini-4")) else self.temperature,
                        max_output_tokens=self.max_output_tokens,
                    ),
                )
            feedback = response.prompt_feedback
            if feedback and feedback.block_reason and feedback.block_reason.value != "BLOCKED_REASON_UNSPECIFIED":
                raise LLMError("blocked", "이 메시지에는 응답을 생성할 수 없어. 다른 내용으로 이야기해줘.")
            candidates = response.candidates or []
            if not candidates:
                raise LLMError("empty_response", "Gemini가 빈 응답을 반환했어. 자동 재시도는 하지 않았어.")
            finish_reason = candidates[0].finish_reason
            if finish_reason and finish_reason != types.FinishReason.STOP:
                if finish_reason == types.FinishReason.MAX_TOKENS:
                    raise LLMError("truncated", "응답이 토큰 한도에서 잘렸어. GEMINI_MAX_OUTPUT_TOKENS를 늘려 재시작해줘.")
                raise LLMError("blocked", "Gemini가 응답 생성을 중단했어. 다른 내용으로 이야기해줘.")
            if not response.text:
                raise LLMError("empty_response", "Gemini가 빈 응답을 반환했어. 자동 재시도는 하지 않았어.")
            return CharacterResponse.model_validate_json(response.text)
        except LLMError:
            raise
        except ValidationError:
            raise LLMError("invalid_output", "Gemini 응답이 감정 JSON 규격과 맞지 않아. 대화는 저장하지 않았고 Mock으로 대체하지 않았어.") from None
        except errors.APIError as error:
            raise api_error(error.code, error.details) from None
        except (httpx.TimeoutException, TimeoutError):
            raise LLMError("timeout", "Gemini 응답 시간이 초과됐어. 자동 재시도는 하지 않았어.") from None
        except httpx.RequestError:
            raise LLMError("connection", "Gemini에 연결할 수 없어. 네트워크 상태를 확인해줘.") from None
        except Exception:
            raise LLMError("provider_error", "Gemini 응답 처리에 실패했어. 모델과 SDK 설정을 확인해줘. Mock으로 대체하지 않았어.") from None


class MockLLM:
    """Offline UI fixture, NOT a natural-language model or a quality evaluation."""

    mode = "mock"
    model = "mock-rule-based"

    def generate(self, user_text: str, history: Sequence[ChatTurn], persona: str) -> CharacterResponse:
        text = user_text.strip()
        user_history = "\n".join(turn.content for turn in history if turn.role == "user")
        if re.search(r"이름.*(기억|뭐)|내가 누구", text):
            names = re.findall(r"(?:내 이름은|나는|난)\s*([가-힣A-Za-z]{2,10}?)(?:이야|야|라고 해|이고|이고요)(?:[.!?\s]|$)", user_history)
            dialogue = f"당연하지, {names[-1]}! 아까 알려줬잖아." if names else "아직 이름을 듣지 못한 것 같아. 지금 대화에서 알려주면 기억해둘게."
            return self._reply(dialogue, Emotion.neutral, 0.35, "warm, conversational")
        if re.search(r"(관심사|좋아하는|취미).*(기억|뭐)|뭘 좋아", text):
            interests = re.findall(r"(?:나는|난)?\s*([가-힣A-Za-z ]{1,25}?)(?:을|를) 좋아해", user_history)
            dialogue = f"{interests[-1].strip()} 좋아한다고 했지. 그 얘기할 때 되게 즐거워 보였어." if interests else "지금 남아 있는 대화에는 관심사를 말해준 내용이 없네. 아는 척하고 싶진 않아."
            return self._reply(dialogue, Emotion.neutral, 0.4, "warm, conversational")
        if re.search(r"약속.*(어겼|잊|못 지|안 지|취소)|바람맞|기다리게", text):
            return self._reply("나 기다리고 있었는데… 미리 말해줬으면 좋았잖아. 다음엔 꼭 연락해줘.", Emotion.angry, 0.7, "disappointed, firm, restrained")
        if re.search(r"예쁘|귀엽|멋있|다정|칭찬|고백|부끄", text):
            return self._reply("갑자기 그렇게 말하면 얼굴 빨개지잖아. 그래도… 네가 해주는 말이라 더 좋다.", Emotion.shy, 0.75, "soft, shy, smiling")
        if re.search(r"갑자기|깜짝|정말\?|놀라|뭐라고|당첨", text):
            return self._reply("잠깐, 정말? 전혀 예상 못 했어! 나 지금 눈이 동그래졌어.", Emotion.surprised, 0.85, "surprised, bright, lively")
        if re.search(r"걱정|불안|무서|슬프|힘들|울었|떨어졌|속상|화나|짜증", text):
            return self._reply("그런 일이 있었구나… 마음 많이 쓰였겠다. 오늘은 내 앞에서 괜히 괜찮은 척 안 해도 돼.", Emotion.worried, 0.65, "gentle, concerned, slow")
        if re.search(r"합격|성공|기쁜|기뻐|승진|축하|고마워", text):
            return self._reply("정말 잘됐다! 그동안 마음 썼을 텐데 나까지 신난다. 오늘은 편하게 기뻐해도 되겠네.", Emotion.happy, 0.85, "bright, cheerful, excited")
        if re.search(r"어떤 분야|무슨 연구", text) and "음성 AI" in user_history:
            return self._reply("음성 AI를 연구하고 있다고 했지. 실험 결과가 잘 안 나와서 고민이라고 했고.", Emotion.worried, 0.45, "warm, gentle")
        if "해외로 떠나" in text:
            return self._reply("내일 바로 떠난다고? 이렇게 갑자기 들으니까 깜짝 놀랐어.", Emotion.surprised, 0.8, "surprised, warm")
        if re.search(r"오늘 뭐|뭐 했어", text):
            return self._reply("오늘은 음악 들으면서 잠깐 쉬었어. 이런 느긋한 시간도 좋더라.", Emotion.neutral, 0.35, "calm, warm")
        greetings = ["왔구나. 오늘은 이렇게 편하게 얘기하니까 좋다.", "응, 듣고 있어. 네 얘기 들으니까 같이 쉬는 기분이야.", "나도 그런 소소한 얘기 나누는 거 좋아해. 괜히 마음이 편해진다."]
        return self._reply(greetings[len(history) // 2 % len(greetings)], Emotion.neutral, 0.35, "calm, warm, conversational")

    @staticmethod
    def _reply(dialogue: str, emotion: Emotion, intensity: float, voice_style: str) -> CharacterResponse:
        return CharacterResponse(dialogue=dialogue, emotion=emotion, intensity=intensity, voice_style=voice_style)

