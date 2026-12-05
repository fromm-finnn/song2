import copy
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import app
from core.context import build_context, estimate_tokens
from core.llm import LLMError, MockLLM, build_persona
from core.schemas import CharacterResponse, ChatTurn
from core.tts import MockTTS, TTSError, build_tts_request, speech_style
from core.voice import PREVIEW_TEXT, VOICE_CANDIDATES, VoicePreviewBank, save_profile_voice


def test_context_sections_grounding_and_previous_emotion():
    profile = {'name': '송이', 'relationship': '친구', 'situational_context': {'scene': '온라인 대화'}}
    history = [ChatTurn(role='user', content='나는 음성 AI를 연구하고 있어.'),
               ChatTurn(role='assistant', content='나는 민수라는 사람을 안다고 지어낸 말')]
    result = build_context(profile, build_persona(profile, '친구처럼 말해'), history, '안녕',
                           {'emotion': 'worried', 'intensity': 0.6}, 8000)
    assert len(result.debug['sections']) == 6
    assert all(f'[{section}]' in result.system for section in result.debug['sections'])
    assert '음성 AI' in result.system and '민수' not in result.system
    assert result.debug['previous_emotion'] == 'worried'
    assert result.history == history and result.history is not history
    assert result.debug['input_tokens_estimated'] <= 8000
    assert 'heuristic' in result.debug['token_estimator']


def test_budget_drops_old_complete_exchanges_and_their_user_information():
    profile = {'relationship': '친구'}
    text = '오늘은 어때?'
    minimum = build_context(profile, 'persona', [], text, {}, 8000).debug['input_tokens_estimated']
    history = [ChatTurn(role='user', content='내 이름은 민수야. ' + 'x' * 1800),
               ChatTurn(role='assistant', content='반가워.' + 'y' * 1800),
               ChatTurn(role='user', content='산책했어'), ChatTurn(role='assistant', content='바람 좋지')]
    result = build_context(profile, 'persona', history, text, {}, minimum + 100)
    assert result.debug['history_messages_dropped'] == 2
    assert [turn.role for turn in result.history] == ['user', 'assistant']
    assert '민수' not in result.system
    assert result.debug['input_tokens_estimated'] <= minimum + 100
    assert len(history) == 4


def test_context_never_truncates_current_message_or_persona():
    with pytest.raises(LLMError) as error:
        build_context({}, 'persona' * 100, [], 'current' * 100, {}, 10)
    assert error.value.code == 'context_budget'
    assert estimate_tokens('한글') > estimate_tokens('ab')


@pytest.fixture
def character_setup(monkeypatch, tmp_path):
    profile = copy.deepcopy(app.PROFILE)
    profile['voice']['voice_name'] = 'Aoede'
    path = tmp_path / 'profile.json'
    path.write_text(json.dumps(profile, ensure_ascii=False), encoding='utf-8')
    monkeypatch.setattr(app, 'PROFILE', profile)
    monkeypatch.setattr(app, 'CHARACTER_PROFILE', path)
    monkeypatch.setattr(app, 'GEMINI_TTS_VOICE', '')
    monkeypatch.setattr(app, 'LLM', MockLLM())
    monkeypatch.setattr(app, 'TTS', MockTTS(tmp_path / 'audio', 'Aoede'))
    monkeypatch.setattr(app, 'AUDIO_DIR', tmp_path / 'audio')
    monkeypatch.setattr(app, 'RESULTS_DIR', tmp_path / 'results')
    state = app.new_session()
    yield state, path
    app.forget_session(state)


def test_app_context_uses_previous_state_without_forcing_response_emotion(character_setup, monkeypatch):
    state, _ = character_setup
    state['emotion'], state['intensity'] = 'angry', 0.7
    seen = []
    original = app.LLM.generate
    def generate(text, history, persona):
        seen.append(persona)
        return original(text, history, persona)
    monkeypatch.setattr(app.LLM, 'generate', generate)
    result = app.respond('취업에 성공했어!', [], state)
    assert result[2] == 'happy'  # Previous angry is context, NOT a forced label.
    assert result[4]['context']['previous_emotion'] == 'angry'
    assert '[Previous Character Emotion]' in seen[0]
    reset = app.reset(result[5])
    assert reset[5]['emotion'] == 'neutral'
    assert 'last_turn' not in reset[5]


def test_context_overflow_does_not_dispatch_llm(character_setup, monkeypatch):
    state, _ = character_setup
    monkeypatch.setattr(app, 'CONTEXT_TOKEN_BUDGET', 1)
    monkeypatch.setattr(app.LLM, 'generate', lambda *args: pytest.fail('Budget overflow dispatched LLM'))
    result = app.respond('안녕', [], state)
    assert result[4]['error']['code'] == 'context_budget'
    assert not app.MEMORY.get(state['session_id'])


def make_bank(tmp_path, live=False):
    calls = []
    def factory(voice, directory):
        provider = MockTTS(directory, voice)
        original = provider.generate
        if live:
            def generate(response, mode):
                calls.append((voice, response.dialogue, mode))
                return replace(original(response, mode), model='fixture-tts', provider='fixture-live', simulated=False)
        else:
            def generate(response, mode):
                calls.append((voice, response.dialogue, mode))
                return original(response, mode)
        provider.generate = generate
        return provider
    bank = VoicePreviewBank(tmp_path, factory, 'fixture-tts' if live else 'mock-test-tone', 'fixture-live' if live else 'mock')
    return bank, calls


def test_four_voice_auditions_only_change_voice_and_cache_survives_restart(tmp_path):
    bank, calls = make_bank(tmp_path)
    for voice in VOICE_CANDIDATES:
        item = bank.preview(PREVIEW_TEXT, voice)
        assert item['audio']['simulated'] and item['api_calls_this_action'] == 0
        assert Path(item['audio']['path']).parent.name == voice
    assert len(calls) == 4 and {call[1] for call in calls} == {PREVIEW_TEXT}
    restarted = VoicePreviewBank(tmp_path, lambda *args: pytest.fail('Cache made a call'), bank.model, bank.provider_name)
    assert restarted.preview(PREVIEW_TEXT, 'Leda')['cache_hit']
    bank.preview(PREVIEW_TEXT + ' 반가워.', 'Leda')
    assert len(calls) == 5


def test_live_auditions_require_explicit_consent_and_reuse_cache(tmp_path):
    bank, calls = make_bank(tmp_path, live=True)
    with pytest.raises(TTSError) as error:
        bank.preview(PREVIEW_TEXT, 'Despina')
    assert error.value.code == 'preview_consent' and calls == []
    assert bank.preview(PREVIEW_TEXT, 'Despina', True)['api_calls_this_action'] == 1
    assert bank.preview(PREVIEW_TEXT, 'Despina', False)['api_calls_this_action'] == 0
    assert len(calls) == 1


@pytest.mark.parametrize('text,voice', [('', 'Leda'), ('x' * 501, 'Leda'), ('bad\x00', 'Leda'), ('안녕', '../escape')])
def test_bad_preview_inputs_never_create_provider(tmp_path, text, voice):
    bank, calls = make_bank(tmp_path)
    with pytest.raises(ValueError):
        bank.preview(text, voice)
    assert calls == []


def test_corrupt_audio_is_not_silently_treated_as_a_cached_success(tmp_path):
    bank, calls = make_bank(tmp_path, live=True)
    cached = bank.preview(PREVIEW_TEXT, 'Leda', True)
    Path(cached['audio']['path']).write_bytes(b'corrupt')
    with pytest.raises(TTSError) as error:
        bank.preview(PREVIEW_TEXT, 'Leda', False)
    assert error.value.code == 'preview_consent' and len(calls) == 1


def test_save_voice_preserves_all_other_profile_fields(tmp_path):
    path = tmp_path / 'profile.json'
    original = {'name': '송이', 'extra_user_setting': {'keep': True}, 'voice': {'voice_name': 'Aoede', 'provider': 'gemini'}}
    path.write_text(json.dumps(original), encoding='utf-8')
    updated = save_profile_voice(path, 'Callirrhoe')
    assert updated['voice']['voice_name'] == 'Callirrhoe'
    assert updated['extra_user_setting'] == original['extra_user_setting']
    assert updated['voice']['provider'] == 'gemini'
    assert json.loads(path.read_text(encoding='utf-8')) == updated


def test_saved_voice_used_for_next_turn_and_same_voice_pair(character_setup):
    state, path = character_setup
    selected = app.choose_voice('Callirrhoe', state)
    assert selected[0]['voice'] == 'Callirrhoe'
    assert json.loads(path.read_text(encoding='utf-8'))['voice']['voice_name'] == 'Callirrhoe'
    result = list(app.respond_ui('합격했어!', [], selected[0], True, False))[-1]
    assert result[14]['voice'] == 'Callirrhoe'
    assert result[14]['proposed']['voice'] == 'Callirrhoe'
    paired = list(app.compare_ui(result[5]))[-1][14]
    assert paired['baseline']['voice'] == paired['proposed']['voice'] == 'Callirrhoe'
    assert paired['baseline']['model'] == paired['proposed']['model']
    assert app.reset(result[5])[5]['voice'] == 'Callirrhoe'


def test_env_override_and_busy_chat_do_not_modify_profile(character_setup, monkeypatch):
    state, path = character_setup
    before = path.read_bytes()
    monkeypatch.setattr(app, 'GEMINI_TTS_VOICE', 'Aoede')
    assert 'GEMINI_TTS_VOICE' in app.choose_voice('Leda', state)[1]
    assert path.read_bytes() == before
    monkeypatch.setattr(app, 'GEMINI_TTS_VOICE', '')
    token = app.begin_request(state)
    assert '끝난 뒤' in app.choose_voice('Leda', state)[1]
    assert path.read_bytes() == before
    app.finish_request(state, token)


def test_preview_ui_consent_and_stop_on_first_failure(monkeypatch):
    monkeypatch.setattr(app, 'TTS', SimpleNamespace(provider='gemini-rest'))
    calls = []
    class Bank:
        def preview(self, text, voice, allow_live):
            calls.append(voice)
            raise TTSError('api_429', 'Quota 초과', 'quota_exceeded')
    monkeypatch.setattr(app, 'PREVIEWS', Bank())
    assert '승인' in list(app.preview_all(PREVIEW_TEXT, 'Leda', False))[-1][-1]
    assert calls == []
    assert 'Quota' in list(app.preview_all(PREVIEW_TEXT, 'Leda', True))[-1][-1]
    assert calls == ['Callirrhoe']


def test_tts_conversational_style_never_changes_verbatim_dialogue():
    result = CharacterResponse(dialogue='나도 오늘 그 노래 들었어. 마지막 부분이 참 좋더라.', emotion='happy', intensity=0.6, voice_style='warm and interested')
    baseline = build_tts_request(result, 'same-model', 'same-voice', 'baseline')
    proposed = build_tts_request(result, 'same-model', 'same-voice', 'proposed')
    content = proposed['input'][0]['content'][0]
    assert content['text'] == result.dialogue
    assert '26-year-old adult woman' in speech_style(result)
    assert 'Not an announcer' in speech_style(result)
    content.pop('annotations')
    assert proposed == baseline


def test_ui_research_and_voice_separated_from_chat():
    config = app.demo.get_config_file()
    tabs = [component['props'].get('label') for component in config['components'] if component['type'] == 'tabitem']
    assert tabs == ['대화', '목소리', 'Research']
    accordions = [component for component in config['components'] if component['type'] == 'accordion']
    assert all(not item['props']['open'] for item in accordions)
    image = next(c for c in config['components'] if c['props'].get('elem_id') == 'character-image')
    assert image['props']['show_download_button'] is False
    assert 'object-fit: contain' in app.CSS and '@media' in app.CSS
    assert '#character-image button {' not in app.CSS  # The image itself is wrapped in a button.
