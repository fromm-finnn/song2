"""Owned headless Edge validation using the already installed websockets package.

Only connects to the explicit localhost test browser, never the user's profile.
No private reference pages, transcripts, media URLs or raw exceptions are printed.
"""
import base64
import json
from pathlib import Path
import time
import urllib.request

from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parent.parent
ENDPOINT = 'http://127.0.0.1:9227'
PUBLIC = ROOT / 'demo' / 'phase51'


def http(path):
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(ENDPOINT+path,timeout=10) as r:
        return json.loads(r.read(1024*1024))


class Browser:
    def __init__(self, port=7870):
        if port not in (7870,7860):
            raise ValueError('OWNED_TARGET_REQUIRED')
        self.counter=0
        self.dialog=None
        self.events=[]
        self.ws=connect(http('/json/version')['webSocketDebuggerUrl'],max_size=32*1024*1024,proxy=None)
        self.target=self.call('Target.createTarget',{'url':f'http://127.0.0.1:{port}/'})['targetId']
        self.ws.close()
        self.ws=connect(next(x['webSocketDebuggerUrl'] for x in http('/json/list')
                            if x.get('id')==self.target),max_size=32*1024*1024,proxy=None)
        self.call('Runtime.enable')
        self.call('Page.enable')

    def call(self, method, params=None):
        self.counter+=1
        request_id=self.counter
        self.ws.send(json.dumps({'id':request_id,'method':method,'params':params or {}}))
        while True:
            result=json.loads(self.ws.recv(timeout=45))
            if result.get('id')==request_id:
                if 'error' in result:
                    raise RuntimeError('BROWSER_COMMAND_FAILED')
                return result.get('result',{})
            if result.get('method')=='Page.javascriptDialogOpening':
                # Tests must explicitly accept/dismiss dialogs via call().
                self.events.append('DIALOG_OPEN')
                if self.dialog is not None:
                    self.counter+=1
                    self.ws.send(json.dumps({'id':self.counter,'method':'Page.handleJavaScriptDialog',
                                             'params':{'accept':self.dialog}}))

    def evaluate(self, expression):
        result=self.call('Runtime.evaluate',{'expression':expression,'returnByValue':True,'awaitPromise':True})
        if result.get('exceptionDetails'):
            raise RuntimeError('BROWSER_EVALUATION_FAILED')
        return result.get('result',{}).get('value')

    def wait(self, expression, timeout=30):
        started=time.perf_counter()
        while time.perf_counter()-started<timeout:
            if self.evaluate(expression): return
            time.sleep(.1)
        raise TimeoutError('BROWSER_CONDITION_TIMEOUT')

    def size(self,width,height):
        self.call('Emulation.setDeviceMetricsOverride',{'width':width,'height':height,
                  'deviceScaleFactor':1,'mobile':False})
        self.wait(f'innerWidth==={width} && innerHeight==={height}')

    def screenshot(self,name):
        # Allowlisted names; PUBLIC captures must be from fixture7870 only.
        if not self.evaluate("location.port==='7870'"):
            raise RuntimeError('PUBLIC_FIXTURE_SCREENSHOT_REQUIRED')
        if name not in ('desktop','laptop','tablet','mobile','voice','research','keyboard'):
            raise ValueError('SCREENSHOT_NAME_INVALID')
        PUBLIC.mkdir(parents=True,exist_ok=True)
        data=self.call('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False})['data']
        (PUBLIC/(name+'.png')).write_bytes(base64.b64decode(data))

    def close(self):
        self.call('Page.close')
        self.ws.close()

    def click(self, selector):
        point=self.evaluate(f'''(() => {{const e=document.querySelector({json.dumps(selector)});
           e.scrollIntoView({{block:'nearest'}});const r=e.getBoundingClientRect();
           return {{x:r.x+r.width/2,y:r.y+r.height/2}};}})()''')
        self.call('Input.dispatchMouseEvent',{'type':'mousePressed',**point,'button':'left','clickCount':1})
        self.call('Input.dispatchMouseEvent',{'type':'mouseReleased',**point,'button':'left','clickCount':1})

    def enter(self, shift=False):
        for kind in ('keyDown','keyUp'):
            self.call('Input.dispatchKeyEvent',{'type':kind,'key':'Enter','code':'Enter',
                      'windowsVirtualKeyCode':13,'modifiers':8 if shift else 0})
            if kind=='keyDown':
                self.call('Input.dispatchKeyEvent',{'type':'char','key':'Enter','code':'Enter',
                    'windowsVirtualKeyCode':13,'text':'\r','modifiers':8 if shift else 0})

    def type(self,text):
        self.click('#message-input textarea')
        self.call('Input.insertText',{'text':text})


GEOMETRY = r'''(() => {
 const rect=s=>{const e=document.querySelector(s); if(!e)return null;const r=e.getBoundingClientRect();
   return {x:r.x,y:r.y,w:r.width,h:r.height,right:r.right,bottom:r.bottom};};
 const t=document.querySelector('#message-input textarea');
 return {viewport:{w:innerWidth,h:innerHeight},docWidth:document.documentElement.scrollWidth,
   docHeight:document.documentElement.scrollHeight,background:getComputedStyle(document.body).backgroundColor,
   stage:rect('#character-stage'),image:rect('#character-image'),chat:rect('#dialogue-surface'),
   history:rect('#chat-history'),composer:rect('#message-row'),send:rect('#send-button'),
   imageReady:!!document.querySelector('#character-image img')?.naturalWidth,
   nativeAudio:document.querySelectorAll('#chat-history audio').length,
   bubbles:[...document.querySelectorAll('#chat-history .role > .message')].map(e=>({
    w:e.getBoundingClientRect().width,color:getComputedStyle(e).backgroundColor})),
   sendLabel:document.querySelector('#send-button')?.getAttribute('aria-label'),
   placeholder:t?.placeholder};
})()'''


def capture():
    browser=Browser()
    try:
        browser.wait("document.querySelectorAll('#chat-history .bot-row').length>=2 && !!window.__song2",45)
        results={}
        for name,w,h in [('desktop',1920,1080),('laptop',1440,900),('tablet',768,1024),('mobile',390,844)]:
            browser.size(w,h)
            time.sleep(.7)
            browser.evaluate("document.querySelector('#chat-history [role=log]')?.scrollTo(0,0)")
            results[name]=browser.evaluate(GEOMETRY)
            browser.screenshot(name)
        browser.size(1440,900)
        browser.evaluate("[...document.querySelectorAll('#main-tabs [role=tab]')].find(e=>e.textContent.trim()==='목소리').click()")
        time.sleep(.4)
        browser.screenshot('voice')
        browser.evaluate("[...document.querySelectorAll('#main-tabs [role=tab]')].find(e=>e.textContent.trim()==='Research').click()")
        time.sleep(.4)
        browser.screenshot('research')
        (PUBLIC/'layout.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        print(json.dumps(results),flush=True)
    finally:
        browser.close()


def inspect_ui(shell_only=False):
    browser=Browser()
    try:
        browser.size(390,844) if shell_only else browser.size(1440,900)
        browser.wait("document.querySelectorAll('#chat-history audio').length===2",30)
        result=browser.evaluate(r'''(() => {
          const info=e=>({tag:e.tagName,id:e.id,cls:e.className,
            w:e.getBoundingClientRect().width,h:e.getBoundingClientRect().height,
            display:getComputedStyle(e).display,minH:getComputedStyle(e).minHeight,
            maxH:getComputedStyle(e).maxHeight,font:getComputedStyle(e).fontFamily});
          const chain=e=>{let a=[];for(let i=0;e&&i<9;i++,e=e.parentElement)a.push(info(e));return a;};
          return {layout:chain(document.querySelector('#chat-layout')),
            outer:chain(document.querySelector('.app')),
            shell:info(document.querySelector('.app')),
            paddings:[...document.querySelectorAll('.app,#service-header-wrap,#service-header-wrap>div,#main-tabs,#chat-tab,#chat-tab>.column')].map(e=>({id:e.id,cls:e.className,pad:getComputedStyle(e).padding,gap:getComputedStyle(e).gap})),
            tabs:[...document.querySelector('#main-tabs').children].map(info),
            scroll:[...document.querySelectorAll('#chat-history div')].filter(e=>e.scrollHeight>e.clientHeight+20).map(e=>({cls:e.className,h:e.clientHeight,sh:e.scrollHeight})),
            messages:[...document.querySelectorAll('#chat-history .message-content')].map(chain),
            image:chain(document.querySelector('#character-image img')),
            audio:chain(document.querySelector('#chat-history audio'))};
        })()''')
        print(json.dumps({k:result[k] for k in ('outer','paddings','scroll')} if shell_only else result),flush=True)
    finally: browser.close()


def voice_probe():
    b=Browser()
    try:
        b.wait('!!window.__song2')
        b.evaluate("[...document.querySelectorAll('#main-tabs [role=tab]')].find(e=>e.textContent.trim()==='목소리').click()")
        b.wait("!!document.querySelector('#voice-settings input')")
        print(json.dumps(b.evaluate("document.querySelector('#voice-settings input').parentElement.parentElement.outerHTML")),flush=True)
        b.click('#voice-settings input:not([type=checkbox])')
        time.sleep(.3)
        print(json.dumps(b.evaluate("[...document.querySelectorAll('[role=listbox],ul.options')].map(e=>e.outerHTML)")),flush=True)
    finally:b.close()


if __name__=='__main__':
    try:
        import sys
        if '--voice-probe' in sys.argv:voice_probe()
        elif '--inspect' in sys.argv or '--shell' in sys.argv:inspect_ui('--shell' in sys.argv)
        else:capture()
    except Exception:
        print('{"status":"BROWSER_CAPTURE_FAILED"}',flush=True)
        raise SystemExit(1)
