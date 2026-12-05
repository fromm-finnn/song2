"""Presentation-only fixtures; no private references or real provider calls."""
from pathlib import Path

import gradio as gr

from core.chat_ui import plain_history, remember_clip, render_history
from core.tts import MockTTS
from core.schemas import CharacterResponse


def test_browser_media_payload_is_not_echoed():
    history = [{'role': 'user', 'content': '안녕'},
               {'role': 'assistant', 'content': '반가워'},
               {'role': 'assistant', 'content': ('C:/private/never-serve.wav',)},
               {'role': 'assistant', 'content': {'path': 'C:/private/never-serve.wav'}}]
    assert plain_history(history) == history[:2]


def test_registered_audio_stays_with_its_text_and_does_not_autoplay(tmp_path):
    tone = MockTTS(tmp_path)
    result = tone.generate(CharacterResponse(dialogue='공개 테스트', emotion='happy', intensity=.5,
                                            voice_style='bright'))
    history = [{'role': 'user', 'content': '안녕'}, {'role': 'assistant', 'content': '반가워'}]
    state = {}
    remember_clip(state, history, {'turn_id': 'a' * 32, 'proposed': {'path': result.path}}, [tmp_path])
    output = render_history(history, state, [tmp_path])
    assert len(output) == 3
    assert output[1] == history[1]
    assert isinstance(output[2]['content'], gr.Audio)
    assert output[2]['content'].autoplay is False
    assert plain_history(output) == history
    assert render_history(history, {}, [tmp_path]) == history


def test_unsafe_paths_empty_and_failed_turns_cannot_become_message_audio(tmp_path):
    history = [{'role': 'assistant', 'content': '공개 테스트'}]
    for value in ('https://example.com/a.wav', str(Path(__file__)), str(tmp_path / 'missing.wav')):
        state = {}
        remember_clip(state, history, {'turn_id': 'a' * 32, 'proposed': {'path': value}}, [tmp_path])
        assert state.get('ui_clips', []) == []
        assert render_history(history, state, [tmp_path]) == history


def test_clip_history_is_bounded_and_registration_idempotent(tmp_path):
    audio = MockTTS(tmp_path).generate(CharacterResponse(dialogue='테스트', emotion='neutral',
                                      intensity=0, voice_style='calm'))
    state, history = {}, []
    for index in range(25):
        history.append({'role': 'assistant', 'content': str(index)})
        record = {'turn_id': f'{index:032x}', 'proposed': {'path': audio.path}}
        remember_clip(state, history, record, [tmp_path])
        remember_clip(state, history, record, [tmp_path])
    assert len(state['ui_clips']) == 20
    assert state['ui_clips'][-1]['position'] == 24
