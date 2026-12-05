() => {
  // No media URLs, chat text, transcripts, or state are persisted outside this page.
  window.__song2?.dispose();
  const controller = new AbortController(), signal = controller.signal;
  const originalPlay = HTMLMediaElement.prototype.play;
  const source = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, 'src');
  const watched = new WeakSet(), images = new WeakSet(), media = new Set();
  let active = null, frame = null, playbacks = 0, autoplayDenied = 0;
  const $ = selector => document.querySelector(selector);
  const enabled = () => $('#tts-enabled input')?.checked ?? !$('#mute-button')?.textContent.includes('음소거');
  const pauseAll = except => {
    for (const item of media) if (item !== except && !item.paused) item.pause();
  };
  const status = (text,owner=active) => {
    const bubble=owner?.closest?.('#chat-history .bot-row .role > .bot');
    const latest=[...document.querySelectorAll('#chat-history .bot-row .role > .bot')].at(-1);
    if(bubble&&bubble!==latest) {
      let note=bubble.querySelector('.message-voice-state');
      if(!note){note=document.createElement('div');note.className='message-voice-state';bubble.append(note);}
      if(note.textContent!==text)note.textContent=text;
      return;
    }
    // Preview/Research media has native controls but must not relabel a chat.
    let host=owner;
    while(host&&!host.closest?.('#chat-history,#latest-audio-group')) host=host.getRootNode?.().host;
    if(owner&&!host)return;
    const node = $('#voice-status p');
    if (node && !/오류|실패/.test(node.textContent)) node.textContent = text;
  };
  const watch = element => {
    if (watched.has(element)) return;
    watched.add(element); media.add(element);
    element.addEventListener('playing', () => {
      if (!enabled()) {element.pause(); return;}
      pauseAll(element); active = element;
      playbacks++;
      status('재생 중',element);
    }, {signal});
    element.addEventListener('pause', () => {
      if ((active === element || element.closest('#chat-history')) && !element.ended)
        status('일시정지 · 다시 듣기',element);
    }, {signal});
    element.addEventListener('ended', () => {
      if (active === element || element.closest('#chat-history')) status('재생 완료 · 다시 듣기',element);
    }, {signal});
    element.addEventListener('error', () => {
      if (element.currentSrc) status('재생하지 못했어요. 다시 재생해 주세요.',element);
    }, {signal});
  };
  HTMLMediaElement.prototype.play = function(...args) {
    watch(this); pauseAll(this);
    const result = originalPlay.apply(this, args);
    result?.catch(() => {autoplayDenied++;status('재생 버튼을 눌러 목소리를 들어보세요.',this);});
    return result;
  };
  if (source?.set) Object.defineProperty(HTMLMediaElement.prototype,'src',{
    ...source,set(value){watch(this); return source.set.call(this,value);}
  });
  const scan = root => {
    for (const item of root.querySelectorAll('audio,video')) watch(item);
    for (const item of root.querySelectorAll('*')) if (item.shadowRoot) scan(item.shadowRoot);
  };
  const viewport = () => {
    const height = window.visualViewport?.height || window.innerHeight;
    document.documentElement.style.setProperty('--song2-viewport-height',height+'px');
    // Gradio scopes stylesheet selectors below this root, so root media rules
    // do not override its initial padding. Update only this stable app root.
    $('.gradio-container')?.style.setProperty('padding',
      innerWidth<=480?'0 12px 8px':innerWidth<=800?'0 20px 16px':'0 32px 24px','important');
    schedule();
  };
  const update = () => {
    frame = null;
    const input = $('#message-input textarea'), send = $('#send-button');
    if (input && send) {
      if(!input.value&&input.style.height!=='44px') input.style.height='44px';
      send.setAttribute('aria-label','메시지 보내기');
      send.classList.toggle('song2-empty',!input.value.trim());
      send.setAttribute('aria-disabled',String(!input.value.trim() || send.disabled));
    }
    const mute = $('#mute-button');
    if (mute) {
      mute.setAttribute('aria-label',enabled()?'음성 끄기':'음성 켜기');
      mute.setAttribute('aria-pressed',String(!enabled()));
      mute.classList.toggle('is-muted',!enabled());
    }
    const current = $('#conversation-status')?.textContent || '';
    const typing = $('#typing-indicator');
    if (typing) typing.hidden = !current.includes('응답 생성 중');
    const scroller = $('#chat-history [role=log]');
    const jump = $('#jump-latest');
    if (jump && scroller) jump.hidden = scroller.scrollHeight-scroller.clientHeight-scroller.scrollTop<80;
    // Embedded Audio component props are not all retained by Chatbot 5.50;
    // the actual native audio element is the stable readiness signal.
    const shell = $('#latest-audio-group');
    if (shell) shell.classList.toggle('has-message-audio',!!$('#chat-history audio'));
    const latest = [...document.querySelectorAll('#chat-history .bot-row .role > .bot')].at(-1);
    const voice = $('#voice-status p')?.textContent || '';
    const pending = current.includes('응답 생성 중');
    if (latest && !pending && voice && !voice.includes('음성 대기')) {
      let note = latest.querySelector('.message-voice-state');
      if (!note) {note=document.createElement('div');note.className='message-voice-state';latest.append(note);}
      if(note.textContent!==voice) note.textContent=voice;
    }
    shell?.classList.toggle('voice-attached',!!latest?.querySelector('.message-voice-state'));
    scan(document);
    const portrait=$('#character-image img');
    if(portrait&&!images.has(portrait)) {
      images.add(portrait);
      portrait.addEventListener('load',()=>{
        if(!matchMedia('(prefers-reduced-motion:reduce)').matches)
          portrait.animate([{opacity:.35},{opacity:1}],{duration:200});
      },{signal});
    }
    // Disconnected old players must not keep a session alive or keep playing.
    for (const item of media) if (!item.isConnected && item !== active) media.delete(item);
  };
  const schedule = () => { if(frame===null) frame=requestAnimationFrame(update); };
  const observer = new MutationObserver(schedule);
  observer.observe(document.body,{childList:true,subtree:true});
  document.addEventListener('input',event=>{
    if (event.target.matches('#message-input textarea')) {
      event.target.style.height='auto';
      event.target.style.height=Math.min(120,event.target.scrollHeight)+'px';
      schedule();
    }
    if (event.target.closest('#tts-enabled') && !enabled()) pauseAll();
  },{signal});
  document.addEventListener('keydown',event=>{
    if (event.key==='Enter'&&!event.shiftKey&&event.target.matches('#message-input textarea')) {
      if(!event.target.value.trim()||event.target.disabled) {
        event.preventDefault();event.stopImmediatePropagation();
      } else pauseAll();
    }
  },{capture:true,signal});
  document.addEventListener('click',event=>{
    const clear=event.target.closest('#clear-button');
    if(clear) {
      if(!window.confirm('새 대화를 시작할까요? 대화 내용과 음성 재생 기록이 초기화됩니다.')) {
        event.preventDefault();event.stopImmediatePropagation();return;
      }
      pauseAll();active=null;
    }
    if(event.target.closest('#send-button')) {
      const input=$('#message-input textarea');
      if(!input?.value.trim()||input.disabled) {event.preventDefault();event.stopImmediatePropagation();return;}
      pauseAll();
    }
    if(event.target.closest('#mute-button')&&enabled()) pauseAll();
    if(event.target.closest('#settings-button')) {
      [...document.querySelectorAll('#main-tabs [role=tab]')].find(tab=>tab.textContent.trim()==='목소리')?.click();
    }
    if(event.target.closest('#jump-latest')) {
      const log=$('#chat-history [role=log]');
      log?.scrollTo({top:log.scrollHeight,behavior:matchMedia('(prefers-reduced-motion:reduce)').matches?'auto':'smooth'});
    }
  },{capture:true,signal});
  document.addEventListener('scroll',schedule,{capture:true,passive:true,signal});
  window.addEventListener('resize',viewport,{passive:true,signal});
  window.visualViewport?.addEventListener('resize',viewport,{passive:true,signal});
  viewport();update();
  window.__song2={mediaState(){return {playbacks,autoplayDenied,
    playing:[...media].filter(item=>!item.paused&&!item.ended).length,
    activeTime:active?.currentTime||0};},dispose(){
    pauseAll();controller.abort();observer.disconnect();
    if(frame!==null)cancelAnimationFrame(frame);
    HTMLMediaElement.prototype.play=originalPlay;
    if(source)Object.defineProperty(HTMLMediaElement.prototype,'src',source);
    media.clear();
  }};
}
