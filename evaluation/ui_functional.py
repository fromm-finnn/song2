"""Browser regression against owned public Mock fixtures; never a quality claim."""
import json
import time
from evaluation.ui_browser import Browser, PUBLIC, GEOMETRY


def run():
    b=Browser()
    checks={}
    def check(name,condition):
        if not condition: raise AssertionError(name)
        checks[name]=True
    def count(selector): return b.evaluate(f'document.querySelectorAll({json.dumps(selector)}).length')
    def tab(name):
        b.evaluate(f'[...document.querySelectorAll("#main-tabs [role=tab]")].find(e=>e.textContent.trim()==={json.dumps(name)}).click()')
    try:
        b.size(1440,900)
        b.wait("document.querySelectorAll('#chat-history audio').length===2 && !!window.__song2",40)
        n=count('#chat-history .user-row')
        check('empty_composer_no_scrollbar',b.evaluate("(()=>{const t=document.querySelector('#message-input textarea');return t.scrollHeight<=t.clientHeight+1})()"))
        b.click('#send-button'); time.sleep(.3)
        check('blank_blocked',count('#chat-history .user-row')==n)
        b.type('줄바꿈'); b.enter(True); time.sleep(.2)
        check('shift_enter_newline',b.evaluate(r"document.querySelector('#message-input textarea').value.includes('\n')"))
        b.evaluate("(()=>{const t=document.querySelector('#message-input textarea');t.value='';t.dispatchEvent(new Event('input',{bubbles:true}));})()")
        # Actual native media progress, replay and cross-player exclusivity.
        b.evaluate("document.querySelectorAll('#chat-history audio')[0].play()")
        b.wait("document.querySelectorAll('#chat-history audio')[0].currentTime>.05")
        b.evaluate("document.querySelectorAll('#chat-history audio')[1].play()")
        b.wait("document.querySelectorAll('#chat-history audio')[0].paused && !document.querySelectorAll('#chat-history audio')[1].paused")
        check('historical_replay_exclusive',True)
        b.wait("document.querySelector('#chat-history .bot-row .message-voice-state')?.textContent.includes('일시정지')")
        check('historical_playback_state_matches_message',True)
        b.click('#mute-button')
        b.wait("[...document.querySelectorAll('audio')].every(a=>a.paused)")
        b.wait("document.querySelector('#mute-button').textContent.includes('음소거')")
        check('mute_stops_playback',True)
        time.sleep(.3)
        b.click('#mute-button')
        b.wait("!document.querySelector('#mute-button').textContent.includes('음소거')")
        check('mute_reenabled',True)
        for text,emotion in [('오늘 산책했어.','neutral'),('합격했어!','happy'),
                             ('너 정말 예쁘고 다정해.','shy'),('너와 약속을 어겼어.','angry'),
                             ('요즘 너무 힘들어.','worried'),('갑자기 공연 티켓에 당첨됐어!','surprised')]:
            before=count('#chat-history .bot-row'); audio=count('#chat-history audio')
            b.type(text); b.enter()
            check('input_dispatched_'+emotion,True)
            b.wait(f"document.querySelectorAll('#chat-history .bot-row').length>{before}")
            check('text_before_audio_'+emotion,count('#chat-history audio')==audio)
            check('busy_controls_'+emotion,b.evaluate("document.querySelector('#send-button').disabled"))
            b.wait(f"document.querySelectorAll('#chat-history audio').length>{audio}")
            b.wait("!document.querySelector('#send-button').disabled")
            time.sleep(.2)  # Wait for queue completion after the final output patch.
            check('image_'+emotion,b.evaluate(f"decodeURI(document.querySelector('#character-image img').src).includes('{emotion}.webp')"))
        check('message_audio_retained',count('#chat-history audio')==8)
        check('no_duplicate_messages',count('#chat-history .user-row')==8)
        # Browser autoplay (not a synthetic play() call); real media element state.
        b.wait("window.__song2.mediaState().playbacks>=8")
        check('autoplay_started',True)
        before=count('#chat-history .bot-row')
        b.type('음성 오류 테스트'); b.enter()
        b.wait("document.querySelector('#voice-status').textContent.includes('오류')")
        b.wait("!document.querySelector('#send-button').disabled")
        check('tts_error_keeps_text',count('#chat-history .bot-row')==before+1)
        b.type('LLM 오류 테스트'); b.enter()
        b.wait("document.querySelector('#conversation-status').textContent.includes('오류')")
        b.wait("!document.querySelector('#send-button').disabled")
        check('llm_error_explicit',count('#chat-history .bot-row')==before+1)
        # No current-source media URL or response text is recorded by this runner.
        b.size(390,844);time.sleep(.4)
        b.evaluate("document.querySelector('#chat-history [role=log]').scrollTop=0")
        b.wait("!document.querySelector('#jump-latest').hidden")
        check('older_history_not_forced_down',b.evaluate("document.querySelector('#chat-history [role=log]').scrollTop===0"))
        b.click('#jump-latest'); time.sleep(.6)
        check('jump_latest',b.evaluate("document.querySelector('#chat-history [role=log]').scrollTop>0"))
        b.dialog=False;b.click('#clear-button');time.sleep(.2)
        check('reset_cancelled',count('#chat-history .bot-row')==before+1)
        b.dialog=True;b.click('#clear-button')
        b.wait("document.querySelectorAll('#chat-history .bot-row').length===0")
        check('reset_clears_audio',count('#chat-history audio')==0)
        check('reset_confirmed',b.events.count('DIALOG_OPEN')==2)
        b.click('#settings-button')
        check('settings_voice',b.evaluate("document.querySelector('#voice-panel').getBoundingClientRect().height>0"))
        tab('Research')
        check('research_tools',b.evaluate("document.querySelectorAll('.research-links a').length===2"))
        tab('대화');b.size(390,600);time.sleep(.5)
        g=b.evaluate(GEOMETRY)
        check('short_viewport_composer',g['composer']['bottom']<=600 and g['docWidth']==390)
        PUBLIC.mkdir(parents=True,exist_ok=True)
        (PUBLIC/'functional.json').write_text(json.dumps({'mode':'public_mock_fixture','checks':checks},indent=2),encoding='utf-8')
        print(json.dumps({'mode':'public_mock_fixture','passed':len(checks),'checks':checks}),flush=True)
    except Exception as exc:
        print(json.dumps({'passed':len(checks),'last_check':list(checks)[-1:] ,'failure':str(exc) if isinstance(exc,AssertionError) else type(exc).__name__,
           'ui':b.evaluate("({muted:document.querySelector('#mute-button')?.textContent.includes('음소거'),sendDisabled:document.querySelector('#send-button')?.disabled,scroll:[...document.querySelectorAll('#chat-history div')].filter(e=>e.scrollHeight>e.clientHeight+30).map(e=>({cls:e.className,role:e.getAttribute('role'),top:e.scrollTop,h:e.clientHeight,sh:e.scrollHeight}))})")}),flush=True)
        raise SystemExit(1)
    finally:b.close()


if __name__=='__main__':run()
