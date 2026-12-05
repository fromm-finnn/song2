"""Bounded operator validation. 1 public LLM input + 1 Local synthesis, no screenshots.

Never visits review/reference pages or prints text, media URLs, private JSON or
raw exceptions. Requires explicit --run; default merely reports the call budget.
"""
import json
import sys
import time
from evaluation.ui_browser import Browser


def run(unload=False,preload_only=False):
    b=Browser(7860);metrics={}
    def tab(name):
        b.evaluate(f'[...document.querySelectorAll("#main-tabs [role=tab]")].find(e=>e.textContent.trim()==={json.dumps(name)}).click()')
    def button(label):
        b.wait(f'[...document.querySelectorAll("button")].some(e=>e.textContent.includes({json.dumps(label)}))')
        b.evaluate(f'[...document.querySelectorAll("button")].find(e=>e.textContent.includes({json.dumps(label)})).click()')
    try:
        b.size(1440,900)
        b.wait("!!document.querySelector('#main-tabs')",30)
        metrics['stage']='loaded'
        tab('Research')
        metrics['stage']='research'
        button('로컬 음성 관리')
        metrics['stage']='controls'
        if unload:
            button('로컬 모델 해제')
            b.wait("document.body.textContent.includes('모델을 해제했습니다')")
            print('{"status":"OWNED_APP_GPU_UNLOADED","calls":0}',flush=True)
            return
        b.wait("document.title.includes('SONG2') && !!window.__song2")
        if not b.evaluate("document.querySelector('.connection-badge').textContent.includes('LIVE')"):
            raise RuntimeError('LIVE_MODE_REQUIRED')
        button('Local preload')
        b.wait("document.querySelector('#research-panel').textContent.includes('로컬 사전 준비 완료')",180)
        metrics['preload_no_synthesis']=True
        if preload_only:
            print('{"status":"FINAL_UI_PRELOAD_OK","synthesis_calls":0}',flush=True)
            return
        tab('목소리')
        b.wait("!!document.querySelector('#voice-settings input:not([type=checkbox])')")
        # Only this owned fresh session changes provider, not app defaults/config.
        b.click('#voice-settings input:not([type=checkbox])')
        metrics['stage']='provider-menu'
        b.wait("[...document.querySelectorAll('[role=option]')].some(e=>e.textContent.toLowerCase().includes('emotion'))")
        b.click('[role=option][data-index="2"]')
        metrics['stage']='local-selected'
        time.sleep(.4)
        tab('대화')
        metrics['image_before_ready']=b.evaluate("!!document.querySelector('#character-image img').naturalWidth")
        b.type('오늘 연구를 마무리했어. 송이야, 짧게 한마디만 해 줘.')
        started=time.perf_counter();b.enter()
        b.wait("document.querySelectorAll('#chat-history .bot-row').length===1",90)
        metrics['browser_text_observed_s']=round(time.perf_counter()-started,3)
        metrics['text_before_audio']=b.evaluate("document.querySelectorAll('#chat-history audio').length===0")
        b.wait("document.querySelectorAll('#chat-history audio').length===1",180)
        metrics['browser_audio_observed_s']=round(time.perf_counter()-started,3)
        b.wait("window.__song2.mediaState().playbacks>=1",20)
        metrics['autoplay']=True
        b.evaluate("document.querySelector('#chat-history audio').play()")
        b.wait("window.__song2.mediaState().activeTime>.05")
        metrics['replay_exclusive']=b.evaluate("window.__song2.mediaState().playing===1")
        metrics['image_loaded']=b.evaluate("!!document.querySelector('#character-image img').naturalWidth")
        metrics['calls']={'gemini_llm':1,'qwen_local':1,'gemini_tts':0}
        # Numeric-only owned run report; derived voice remains private.
        from pathlib import Path
        output=Path(__file__).resolve().parent.parent/'outputs/browser-tests/live-ui.json'
        output.write_text(json.dumps(metrics,indent=2),encoding='utf-8')
        print(json.dumps(metrics),flush=True)
    except Exception as exc:
        print(json.dumps({'status':'LIVE_UI_CHECK_FAILED','stage_metrics':metrics,
                          'error_type':type(exc).__name__}),flush=True)
        raise SystemExit(1)
    finally:b.close()


if __name__=='__main__':
    if '--run' in sys.argv:run()
    elif '--unload-only' in sys.argv:run(True)
    elif '--preload-only' in sys.argv:run(preload_only=True)
    else:print('{"dispatch":false,"planned_calls":{"gemini_llm":1,"qwen_local":1,"gemini_tts":0}}')
