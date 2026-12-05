/* Run in an OWNED public-test SONGI session only. No text/audio/URLs are stored.
 * Browser playing is a media-pipeline event, not a hardware acoustic measurement.
 * Paint timings use double requestAnimationFrame after DOM/image readiness.
 */
(() => {
  window.__songiProbe?.dispose();
  const originalPlay = HTMLMediaElement.prototype.play;
  const originalBufferStart = AudioBufferSourceNode.prototype.start;
  const sourceDescriptor = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, 'src');
  const watched = new WeakSet();
  const probe = {runs: [], current: null, sequence: 0};
  const elapsed = () => performance.now() - probe.current.start;
  const bots = () => document.querySelectorAll('#chat-history .bot-row').length;
  const markPaint = key => {
    const run = probe.current;
    if (!run || run[key] != null || run[key + '_pending']) return;
    run[key + '_pending'] = true;
    requestAnimationFrame(() => requestAnimationFrame(() => {
      if (probe.current === run) run[key] = performance.now() - run.start;
    }));
  };
  probe.begin = () => {
    probe.current = {index: probe.sequence++, start: performance.now(), initialBots: bots(),
      text_paint_ms: null, image_paint_ms: null, audio_play_attempt_ms: null,
      audio_playing_ms: null, audio_ended_ms: null, browser_complete_ms: null,
      playback_error: false};
    probe.runs.push(probe.current);
  };
  const enter = event => {
    if (event.key === 'Enter' && !event.shiftKey && event.target.closest('#message-input')
        && event.target.value?.trim()) probe.begin();
  };
  const click = event => { if (event.target.closest('#send-button')) probe.begin(); };
  document.addEventListener('keydown', enter, true);
  document.addEventListener('click', click, true);
  const watchMedia = media => {
    if (watched.has(media)) return;
    watched.add(media);
    media.addEventListener('playing', () => {
      const run = probe.current;
      if (!run || run.text_paint_ms == null || run.audio_playing_ms != null || !(media.duration > .1)) return;
      run.audio_playing_ms = performance.now() - run.start;
      run.playback_observation = 'HTMLMediaElement.playing before source assignment';
      run.unmuted = !media.muted && media.volume > 0;
      run.audio_duration_s = media.duration;
    });
  };
  if (sourceDescriptor?.set) Object.defineProperty(HTMLMediaElement.prototype, 'src', {
    ...sourceDescriptor, set(value) {watchMedia(this); return sourceDescriptor.set.call(this, value);}
  });
  HTMLMediaElement.prototype.play = function (...args) {
    const run = probe.current;
    if (run && run.text_paint_ms != null && run.audio_play_attempt_ms == null) {
      run.audio_play_attempt_ms = elapsed();
      this.addEventListener('playing', () => {
        run.audio_playing_ms = performance.now() - run.start;
        run.playback_observation = 'HTMLMediaElement.playing';
        run.unmuted = !this.muted && this.volume > 0;
        run.audio_duration_s = Number.isFinite(this.duration) ? this.duration : null;
      }, {once: true});
      const advancing = () => {
        if (this.currentTime > 0 && !this.paused && run.audio_playing_ms == null) {
          run.audio_playing_ms = performance.now() - run.start;
          run.playback_observation = 'first advancing media timeupdate';
          run.unmuted = !this.muted && this.volume > 0;
          run.audio_duration_s = Number.isFinite(this.duration) ? this.duration : null;
          this.removeEventListener('timeupdate', advancing);
        }
      };
      this.addEventListener('timeupdate', advancing);
      this.addEventListener('ended', () => {run.audio_ended_ms = performance.now() - run.start;}, {once:true});
      this.addEventListener('error', () => {run.playback_error = true;}, {once: true});
    }
    return originalPlay.apply(this, args);
  };
  AudioBufferSourceNode.prototype.start = function (...args) {
    const run = probe.current;
    if (run && run.text_paint_ms != null && this.context instanceof AudioContext
        && this.context.state === 'running' && this.buffer?.duration > .1) {
      run.web_audio_start_ms = elapsed();
      run.web_audio_duration_s = this.buffer.duration;
      run.web_audio_context_running = true;
    }
    return originalBufferStart.apply(this, args);
  };
  const timer = setInterval(() => {
    const run = probe.current;
    if (!run) return;
    if (bots() > run.initialBots) markPaint('text_paint_ms');
    const image = document.querySelector('#character-image img');
    if (run.text_paint_ms != null && run.image_paint_ms == null
        && image?.complete && image.naturalWidth > 0) {
      markPaint('image_paint_ms');
      run.image_emotion = image.src.match(/(neutral|happy|shy|angry|worried|surprised)\.webp/)?.[1] || null;
    }
    const status = document.querySelector('#conversation-status')?.textContent || '';
    if (run.text_paint_ms != null && run.browser_complete_ms == null
        && /^응답 완료/.test(status.trim())) run.browser_complete_ms = elapsed();
  }, 25);
  probe.report = () => probe.runs.map(({start, initialBots, ...run}) =>
    Object.fromEntries(Object.entries(run).filter(([key]) => !key.endsWith('_pending'))));
  probe.dispose = () => {
    clearInterval(timer);
    document.removeEventListener('keydown', enter, true);
    document.removeEventListener('click', click, true);
    HTMLMediaElement.prototype.play = originalPlay;
    AudioBufferSourceNode.prototype.start = originalBufferStart;
    if (sourceDescriptor) Object.defineProperty(HTMLMediaElement.prototype, 'src', sourceDescriptor);
  };
  window.__songiProbe = probe;
  return {status: 'BROWSER_PROBE_READY'};
})();
