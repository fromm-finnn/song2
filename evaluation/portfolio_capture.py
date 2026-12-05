"""Public screenshot capture from owned fabricated UI fixtures ONLY.

Never navigates to actual 7862/7863. No speech/model/API generation. Production
app code/UI is unchanged. Test tones and authored example text are labeled.
"""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from evaluation.ui_browser import Browser, ROOT

OUT=ROOT/'portfolio_release/screenshots'
CAPTURES={}


def fixture(kind):
    if kind=='review':
        from voiceprep.test_review import make_fixture,RID
        from voiceprep import common,review
        with tempfile.TemporaryDirectory(prefix='song2-public-',dir=ROOT/'outputs/browser-tests') as temp:
            root=Path(temp);config,*_=make_fixture(root)
            common.ROOT=root;common.PROJECT=root/'project'
            controller=review.Controller(config,RID,synthetic=True)
            with review.ReviewServer(controller,0) as server:
                print(server.server_port,flush=True);server.serve_forever(.1)
    elif kind=='comparison':
        from voiceprep import review,validation
        from voiceprep.test_validation_ui import FakeService,CID
        validation.install_messages();service=FakeService()
        service.snapshot['references'][0]['transcript']='공개 UI 예시입니다. 실제 음성 전사가 아닙니다.'
        service.mutate({'action':'generate','candidate_ids':[CID],'target_slot':0})
        # Never show fabricated timing/VRAM numbers as if they were experiments.
        for item in service.snapshot['jobs'][0]['items']:
            item['metrics']={key:None for key in item['metrics']}
        with review.ReviewServer(service,0,page_html=validation.HTML) as server:
            print(server.server_port,flush=True);server.serve_forever(.1)


def capture():
    OUT.mkdir(parents=True,exist_ok=True)
    b=Browser();children=[];owned_origins={'http://127.0.0.1:7870'}
    def shot(name,caption,full=False):
        origin=b.evaluate('location.origin')
        if origin not in owned_origins or origin.endswith((':7860',':7862',':7863')):
            raise RuntimeError('OWNED_PUBLIC_FIXTURE_ONLY')
        if not name.replace('-','').isalnum():raise ValueError('CAPTURE_NAME_INVALID')
        options={'format':'png','captureBeyondViewport':full}
        if full:
            bounds=b.call('Page.getLayoutMetrics')['cssContentSize']
            options['clip']={'x':0,'y':0,'width':1920,'height':min(bounds['height'],6000),'scale':1}
        data=b.call('Page.captureScreenshot',options)['data']
        (OUT/(name+'.png')).write_bytes(base64.b64decode(data))
        CAPTURES[name]={'file':'screenshots/'+name+'.png','caption':caption,
                        'data_origin':'authored_mock_fixture_not_private_data',
                        'speech_audio_included':False,'art_rights_confirmation_required':True}
    def tab(name):
        b.evaluate(f'[...document.querySelectorAll("#main-tabs [role=tab]")].find(e=>e.textContent.trim()==={json.dumps(name)}).click()')
        time.sleep(.4)
    try:
        b.size(1920,1080)
        b.wait("document.querySelectorAll('#chat-history audio').length===2 && !!window.__song2",45)
        shot('conversation','Authored conversational example; Mock test tones, not Live dialogue or speech.')
        b.click('#chat-history audio')  # Trusted gesture unlocks native playback.
        b.evaluate("document.querySelector('#chat-history audio').play()")
        b.wait("document.querySelector('#chat-history audio').currentTime>.1")
        shot('message-audio','Real native playback/progress of a non-speech test tone; not a voice-quality sample.')
        tab('목소리');shot('voice','Voice settings, Mock fixture; no Gemini or Local voice generation.')
        tab('Research');shot('research','Research UI, initial empty Mock debug state; no private metrics or paths.')
        tab('대화');b.dialog=True;b.click('#clear-button')
        b.wait("document.querySelectorAll('#chat-history .bot-row').length===0")
        shot('landing','Empty SONG2 conversation; Mock fixture with original character artwork.')
        for emotion,text in [('neutral','오늘 산책했어.'),('happy','합격했어!'),
            ('shy','너 정말 예쁘고 다정해.'),('angry','너와 약속을 어겼어.'),
            ('worried','요즘 너무 힘들어.'),('surprised','갑자기 공연 티켓에 당첨됐어!')]:
            before=b.evaluate("document.querySelectorAll('#chat-history audio').length")
            b.type(text);b.enter()
            b.wait(f"document.querySelectorAll('#chat-history audio').length>{before}")
            b.wait("!document.querySelector('#send-button').disabled")
            b.wait(f"decodeURI(document.querySelector('#character-image img').src).includes('{emotion}.webp')")
            b.evaluate("document.querySelector('#chat-history [role=log]').scrollTop=1e8")
            time.sleep(.3)
            shot('emotion-'+emotion,'Deterministic Mock '+emotion+' image switch; NOT a Live emotion-quality evaluation.')
        b.size(390,844);time.sleep(.5)
        shot('mobile','390×844 desktop-browser emulation; authored Mock conversation, not phone-keyboard certification.')
        for kind in ('review','comparison'):
            child=subprocess.Popen([sys.executable,'-u','-m','evaluation.portfolio_capture','--fixture',kind],
                 cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
            children.append(child)
            import queue,threading
            ready=queue.Queue();threading.Thread(target=lambda:ready.put(child.stdout.readline()),daemon=True).start()
            port=int(ready.get(timeout=15).strip())
            if port in (7860,7862,7863,7870,9227) or not 1024<=port<=65535:raise ValueError('FIXTURE_PORT_REQUIRED')
            origin='http://127.0.0.1:'+str(port);owned_origins.add(origin)
            b.size(1920,1080);b.call('Page.navigate',{'url':origin+'/'})
            b.wait('document.readyState==="complete"')
            b.wait("!!document.querySelector('audio')",20)
            b.evaluate("document.querySelectorAll('audio').forEach(a=>{a.preload='metadata';a.load();})")
            b.wait("[...document.querySelectorAll('audio')].every(a=>Number.isFinite(a.duration))")
            b.evaluate("(()=>{const n=document.createElement('p');n.textContent='SONG2 · PUBLIC SYNTHETIC UI EXAMPLE — test tones, fabricated text/IDs, no private speech or measured performance';n.style.cssText='padding:12px;border:1px solid #7695A7;background:white;color:#30343C;font:14px system-ui';document.body.prepend(n);})()")
            shot('reference-'+kind,'Existing '+kind+' UI on an owned ephemeral fixture. Fabricated examples/test tones only; no real approval/rating or measured latency.',full=True)
        (OUT.parent/'screenshots.json').write_text(json.dumps(CAPTURES,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'status':'PUBLIC_CAPTURES_COMPLETE','screenshots':len(CAPTURES),'api_calls':0}),flush=True)
    finally:
        b.close()
        for child in children:
            child.terminate();child.wait(timeout=10)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--fixture',choices=['review','comparison'])
    args=parser.parse_args()
    try:fixture(args.fixture) if args.fixture else capture()
    except Exception as exc:
        print(json.dumps({'status':'PUBLIC_CAPTURE_FAILED','error_type':type(exc).__name__}),flush=True)
        raise SystemExit(1)
