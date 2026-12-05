"""Opt-in voice auditions with a content-addressed cache and atomic profile save."""
import hashlib
import json
import os
import tempfile
from pathlib import Path
from threading import RLock

from .schemas import CharacterResponse
from .tts import TTSError, speech_style, validate_wav

VOICE_CANDIDATES = {
    'Callirrhoe': 'Easy-going · 편안한 대화 후보',
    'Despina': 'Smooth · 매끄러운 발화 후보',
    'Achernar': 'Soft · 부드러운 발화 후보',
    'Leda': 'Youthful · 밝고 젊은 느낌의 후보',
}
PREVIEW_TEXT = '오늘은 음악 들으면서 동네를 좀 걸었어. 네가 좋아할 것 같은 작은 카페도 찾았는데, 다음에 같이 가면 좋겠다.'
_PROFILE_LOCK = RLock()


class VoicePreviewBank:
    def __init__(self, directory: Path, provider_factory, model: str, provider_name: str):
        self.directory = Path(directory)
        self.provider_factory = provider_factory
        self.model, self.provider_name = model, provider_name
        self._lock = RLock()

    def preview(self, text: str, voice: str, allow_live=False):
        if voice not in VOICE_CANDIDATES:
            raise ValueError('Unknown audition voice')
        if not text.strip() or len(text) > 500 or any(ord(c) < 32 and c not in '\n\t' for c in text):
            raise ValueError('Preview text must be 1–500 characters without control characters')
        response = CharacterResponse(dialogue=text.strip(), emotion='neutral', intensity=0.35,
                                     voice_style='warm, relaxed, friendly everyday conversation')
        identity = {'dialogue': response.dialogue, 'voice': voice, 'model': self.model,
                    'provider': self.provider_name, 'style': speech_style(response)}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
        manifest = self.directory / f'{key}.json'
        with self._lock:
            if manifest.is_file():
                try:
                    cached = json.loads(manifest.read_text(encoding='utf-8'))
                    path = Path(cached['audio']['path']).resolve()
                    if cached['identity'] == identity and path.is_relative_to(self.directory.resolve()):
                        validate_wav(path.read_bytes())
                        return {**cached, 'cache_hit': True, 'api_calls_this_action': 0}
                except (OSError, KeyError, ValueError, TTSError):
                    pass
            if self.provider_name != 'mock' and not allow_live:
                raise TTSError('preview_consent', '실제 TTS 요청 승인 체크 후 생성해줘. 캐시가 없으면 Voice당 1회 호출해.')
            provider = self.provider_factory(voice, self.directory / voice)
            audio = provider.generate(response, 'proposed')
            if audio.model != self.model or audio.voice != voice or audio.provider != self.provider_name:
                raise ValueError('Audition provider identity changed')
            result = {'identity': identity, 'audio': audio.to_dict(), 'cache_hit': False,
                      'api_calls_this_action': 0 if audio.simulated else 1,
                      'note': 'Voice audition only, not a Baseline/Proposed experiment or quality score'}
            self.directory.mkdir(parents=True, exist_ok=True)
            # Cache is reconstructible. Audio remains available if metadata cannot be saved.
            try:
                with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.directory, delete=False) as file:
                    json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
                    temporary = file.name
                os.replace(temporary, manifest)
            except OSError:
                result['cache_warning'] = '미리듣기 캐시를 저장하지 못했어. 다음 생성은 다시 호출될 수 있어.'
            return result


def save_profile_voice(path: Path, voice: str):
    if voice not in VOICE_CANDIDATES:
        raise ValueError('Unknown audition voice')
    with _PROFILE_LOCK:
        profile = json.loads(path.read_text(encoding='utf-8'))
        profile.setdefault('voice', {})['voice_name'] = voice
        profile['voice']['selection_note'] = '사용자가 Voice Preview에서 선택; 객관적 음질 평가는 미실시'
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as file:
            json.dump(profile, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write('\n')
            temporary = file.name
        os.replace(temporary, path)
        return profile
