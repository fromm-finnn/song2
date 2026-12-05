from pathlib import Path

from .schemas import CharacterResponse, Emotion


def validate_input(message: str, max_chars: int = 4000) -> str:
    message = message.strip()
    if not message:
        raise ValueError("메시지를 입력해줘.")
    if len(message) > max_chars:
        raise ValueError(f"메시지는 {max_chars}자 이내로 입력해줘.")
    if any(ord(char) < 32 and char not in "\n\r\t" for char in message):
        raise ValueError("메시지에 지원하지 않는 제어 문자가 있어.")
    return message


def image_for_emotion(asset_dir: Path, emotion: Emotion) -> Path:
    # Enum prevents arbitrary paths; missing files are explicit errors, not silent mismatches.
    image = asset_dir / f"{emotion.value}.webp"
    if not image.is_file():
        raise FileNotFoundError("감정 이미지가 없어. 프로젝트 에셋을 확인해줘.")
    return image


def safe_response(response: CharacterResponse) -> CharacterResponse:
    """Validate again at the boundary, including objects made via model_copy."""
    return CharacterResponse.model_validate(response.model_dump())

