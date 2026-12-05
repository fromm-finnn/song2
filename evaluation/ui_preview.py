"""Owned public UI fixtures only. Never use for Live validation or voice quality."""
import os
os.environ['MOCK_MODE'] = 'true'
os.environ['GEMINI_API_KEY'] = ''
os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
os.environ['PORT'] = '7870'

import app
from core.chat_ui import remember_clip, render_history
from core.llm import MockLLM, LLMError
from core.schemas import CharacterResponse
from core.tts import MockTTS, TTSError


class FixtureLLM(MockLLM):
    def generate(self, text, *args):
        if text == 'LLM 오류 테스트':
            raise LLMError('rate_limit', '공개 UI 테스트 오류입니다. 자동 재시도하지 않습니다.')
        if text == '음성 오류 테스트':
            return CharacterResponse(dialogue=text, emotion='neutral', intensity=0,voice_style='calm')
        return super().generate(text, *args)


class FixtureTTS(MockTTS):
    def generate(self, response, mode='proposed'):
        import time
        time.sleep(.6)  # Owned test delay to observe text-before-audio, not a performance result.
        if '음성 오류 테스트' in response.dialogue:
            raise TTSError('tts_error', '공개 UI 테스트 음성 오류입니다.')
        output = super().generate(response, mode)
        # A 4-second non-speech test tone makes real duration/progress testable.
        # This fixture is never used by the production app or quality evaluation.
        import wave
        with wave.open(output.path, 'rb') as stream:
            params, frames = stream.getparams(), stream.readframes(stream.getnframes())
        with wave.open(output.path, 'wb') as stream:
            stream.setparams(params)
            stream.writeframes(frames * 8)
        return output


class NoPrivateWorker:
    busy = False
    def close(self): pass
    def clear_cache(self): pass
    def unload(self): pass
    def preload(self, *args, **kwargs):
        return {'metrics': {'model_load_s': 0, 'prompt_build_s': 0, 'cache_hit': True}}


app.LLM = FixtureLLM()
app.TTS = FixtureTTS(app.AUDIO_DIR)
app.voice_provider = lambda voice, output_dir=None: FixtureTTS(output_dir or app.AUDIO_DIR, voice)
app._LOCAL_BROKER = NoPrivateWorker()  # Prevent any preview request from touching private references.


def fixture():
    state = app.new_session()
    history = [
        {'role': 'user', 'content': '오늘 하루 종일 연구하느라 조금 지쳤어.'},
        {'role': 'assistant', 'content': '하루 종일 붙잡고 있었으면 머리가 꽉 찼겠다. 나도 작업이 안 풀릴 땐 잠깐 걷고 와. 오늘은 여기까지 해도 충분히 잘한 거야.'},
        {'role': 'user', 'content': '좋아. 음악 들으면서 조금 걸어야겠다. 송이는 어떤 노래 좋아해?'},
        {'role': 'assistant', 'content': '난 저녁에 걸을 땐 잔잔한 인디 음악이 좋더라. 이어폰 끼고 천천히 걷다 보면 복잡했던 생각도 조금씩 정리돼. 오늘은 네가 좋아하는 곡으로 시작하자.'},
    ]
    for index in (1,3):
        response = CharacterResponse(dialogue=history[index]['content'], emotion='happy',
                                     intensity=.5, voice_style='warm')
        audio = app.TTS.generate(response)
        remember_clip(state, history[:index+1], {'turn_id': f'{index:032x}',
                      'proposed': {'path': audio.path}}, app._ui_audio_roots())
        app.MEMORY.add_exchange(state['session_id'], history[index-1]['content'],history[index]['content'])
    return render_history(history,state,app._ui_audio_roots()), state, str(app.ASSET_DIR/'happy.webp')


with app.demo:
    app.demo.load(fixture, None, [app.chatbot, app.session, app.image], api_name=False)

if __name__ == '__main__':
    app.demo.queue().launch(server_name='127.0.0.1',server_port=7870,share=False,show_error=False)
