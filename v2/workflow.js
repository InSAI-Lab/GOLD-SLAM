(() => {
  'use strict';
  const flow = document.getElementById('workflow');
  if (!flow || !('IntersectionObserver' in window)) return;
  const video = flow.querySelector('video');
  const connection = navigator.connection;
  // A fresh browser can report a conservative default even when this document arrived over a fast link.
  const navigation = performance.getEntriesByType('navigation')[0];
  const fastTransfer = navigation?.transferSize > 0 && navigation.encodedBodySize >= 16000 &&
    navigation.encodedBodySize * .008 / Math.max(1, navigation.responseEnd - navigation.responseStart) >= 8;
  const limited = connection?.saveData || ['slow-2g','2g','3g'].includes(connection?.effectiveType) ||
    (!fastTransfer && connection?.downlink > 0 && connection.downlink <= 3);
  if (limited && !matchMedia('(max-width:760px)').matches) {
    video.src = video.querySelector('source[media]').src;
  }
  const steps = flow.querySelector('.flow-steps');
  const controls = flow.querySelector('.flow-controls');
  const play = controls.querySelector('.flow-play');
  const seek = controls.querySelector('.flow-seek');
  const clock = controls.querySelector('.flow-clock');
  const stamp = flow.querySelector('.flow-stamp');
  const buttons = [...steps.querySelectorAll('button')];
  const starts = buttons.map(b => Number(b.dataset.start));
  const panels = [...flow.querySelectorAll('.flow-readout article')];
  const cues = panels.map((panel, stage) => {
    const lines = [panel.querySelector('h4'), ...panel.querySelectorAll('[data-at]')];
    const stageLength = (starts[stage + 1] ?? Number(seek.max)) - starts[stage];
    const times = lines.map((line, i) => i ? Math.max(.28, Number(line.dataset.at)) : 0);
    return lines.map((line, i) => {
      // Keep the complete, accessible copy in place so wrapping never shifts the panel.
      const copy = document.createElement('span');
      copy.className = 'flow-copy';
      copy.append(...line.childNodes);
      const ink = copy.cloneNode(true);
      ink.className = 'flow-typed';
      ink.setAttribute('aria-hidden', 'true');
      const walker = document.createTreeWalker(ink, NodeFilter.SHOW_TEXT);
      const parts = [];
      let length = 0, node;
      while ((node = walker.nextNode())) {
        parts.push({node, text:node.data, start:length});
        length += node.data.length;
        node.data = '';
      }
      line.append(copy, ink);
      const duration = Math.min(length / 78, (times[i + 1] ?? stageLength - .8) - times[i]);
      return {line, parts, length, start:times[i], duration, count:-1};
    });
  });
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let lastMotionPreference = reduced.matches;
  const format = t => Math.floor(t/60) + ':' + String(Math.floor(t%60)).padStart(2,'0');
  let total = Number(seek.max), visible = false, started = false;
  let wanted = !reduced.matches && !navigator.connection?.saveData;
  let seekingTo = null, frameHandle = null, lastStamp = -1, active = -1;
  let readingStage = -1, lastSeekTick = -1, usingVideoClock = false;
  let needsHeadStart = true, startTimer = 0, waitedForMetadata = false;

  function paint(time) {
    const t = Math.max(0, Math.min(total, time));
    let stage = 0;
    while (stage+1 < starts.length && t >= starts[stage+1]) stage++;
    const changedStage = active !== stage;
    if (changedStage) {
      active = stage;
      panels.forEach((panel,i) => {
        panel.classList.toggle('active', i === stage);
        panel.setAttribute('aria-hidden', String(i !== stage));
        if (i === stage) buttons[i].setAttribute('aria-current','step');
        else buttons[i].removeAttribute('aria-current');
      });
    }
    const end = starts[stage+1] ?? total;
    // The stamp and the check appear on the same decoded frame and rewind together.
    const finished = t >= end - .80;
    const stampFor = finished ? stage : -1;
    if (changedStage || stampFor !== lastStamp) {
      for (let i=0; i<buttons.length; i++) {
        const done = i < stage || (i === stage && finished);
        if (buttons[i].classList.contains('done') !== done) {
          buttons[i].classList.toggle('done',done);
          buttons[i].setAttribute('aria-label',buttons[i].textContent.trim() + (done ? ', complete' : ''));
        }
      }
    }
    const elapsed = t - starts[stage];
    const showFullText = reduced.matches || readingStage === stage || (!started && !wanted);
    let typing = false;
    for (const cue of cues[stage]) {
      const fraction = showFullText ? 1 : Math.max(0, Math.min(1, (elapsed - cue.start) / cue.duration));
      if (fraction > 0 && fraction < 1) typing = true;
      const count = Math.floor(fraction * cue.length);
      if (count === cue.count) continue;
      for (const part of cue.parts) {
        const n = Math.max(0, Math.min(part.text.length, count - part.start));
        if (n !== part.node.length) part.node.data = part.text.slice(0, n);
      }
      cue.line.classList.toggle('shown', count > 0);
      cue.count = count;
    }
    if (stampFor !== lastStamp) {
      lastStamp = stampFor;
      stamp.hidden = !finished;
      if (finished) {
        stamp.className = 'flow-stamp ' + panels[stage].className.split(' ')[0];
        stamp.textContent = buttons[stage].dataset.stamp;
      }
    }
    const tick = Math.round(t * 12);
    if (tick !== lastSeekTick) { seek.value = String(t); lastSeekTick = tick; }
    const display = format(t)+' / '+format(total);
    if (clock.textContent !== display) {
      clock.textContent = display;
      seek.setAttribute('aria-valuetext',format(t)+' of '+format(total));
    }
    return typing;
  }
  function draw() {
    if (lastMotionPreference !== reduced.matches) {
      lastMotionPreference = reduced.matches;
      if (lastMotionPreference) { wanted = false; video.pause(); }
    }
    return paint(seekingTo ?? video.currentTime);
  }
  function stopClock() {
    if (frameHandle !== null) {
      if (usingVideoClock) video.cancelVideoFrameCallback(frameHandle);
      else cancelAnimationFrame(frameHandle);
    }
    frameHandle = null;
  }
  function watchClock() {
    if (reduced.matches || frameHandle !== null || video.paused || !visible || document.hidden) return;
    const typing = draw();
    // Only individual glyphs need display-rate updates. Follow decoded video frames otherwise.
    usingVideoClock = !typing && typeof video.requestVideoFrameCallback === 'function';
    const next = () => {
      frameHandle = null;
      watchClock();
    };
    frameHandle = usingVideoClock ? video.requestVideoFrameCallback(next) : requestAnimationFrame(next);
  }
  function playbackLabel() {
    const running = !video.paused && !video.ended;
    const action = running ? 'Pause sensor replay' : video.ended ? 'Replay from the beginning' : 'Play sensor replay';
    play.setAttribute('aria-label',action);
    play.title = action;
    play.firstElementChild.textContent = running ? 'Ⅱ' : '▶';
  }
  function reconcile() {
    if (!wanted || !started || !visible || document.hidden) {
      clearTimeout(startTimer);
      startTimer = 0;
      video.pause();
    } else if (video.paused && !video.ended) {
      if (needsHeadStart) {
        video.preload = 'auto';
        const headStart = limited ? 2.8 : 1.5;
        let ahead = 0;
        for (let i=0; i<video.buffered.length; i++) {
          if (video.buffered.start(i) <= video.currentTime + .05 && video.buffered.end(i) >= video.currentTime) {
            ahead = video.buffered.end(i) - video.currentTime;
            break;
          }
        }
        if (ahead < Math.min(headStart, total-video.currentTime-.05)) {
          // Some mobile browsers postpone buffering until play() has been called.
          if (!startTimer) startTimer = setTimeout(() => {
            startTimer = 0;
            const fetchingMetadata = !video.readyState && video.networkState === video.NETWORK_LOADING;
            if (!waitedForMetadata && fetchingMetadata) waitedForMetadata = true;
            else needsHeadStart = false;
            reconcile();
          }, 2800);
          return;
        }
      }
      needsHeadStart = false;
      clearTimeout(startTimer);
      video.play().catch(error => {
        if (error.name !== 'AbortError') { wanted = false; playbackLabel(); }
      });
    }
  }
  function jump(value) {
    const target = Math.max(0,Math.min(total,value));
    if (video.readyState >= 1) {
      seekingTo = null;
      video.currentTime = target;
    } else {
      seekingTo = target;
      if (video.preload !== 'auto') video.preload = 'auto';
    }
    paint(target);
  }
  function replay() {
    needsHeadStart = false;
    readingStage = -1;
    jump(0);
    started = true;
    wanted = true;
    reconcile();
  }
  function enter() {
    if (!started && !reduced.matches && !navigator.connection?.saveData) {
      started = true;
      reconcile();
    }
  }
  play.addEventListener('click',() => {
    if (video.ended) { replay(); return; }
    readingStage = -1;
    needsHeadStart = false;
    wanted = video.paused;
    started = true;
    reconcile();
  });
  controls.querySelector('.flow-replay').addEventListener('click',replay);
  buttons.forEach((button,i) => button.addEventListener('click', () => {
    started = true;
    // A reader choosing a chapter while paused can read it immediately.
    readingStage = wanted ? -1 : i;
    jump(starts[i]);
    reconcile();
  }));
  seek.addEventListener('input',() => { started = true; readingStage = -1; jump(Number(seek.value)); });
  video.addEventListener('loadedmetadata',() => {
    if (Number.isFinite(video.duration)) { total = video.duration; seek.max = String(total); }
    if (seekingTo !== null) { const target=seekingTo; seekingTo=null; video.currentTime=target; }
    draw();
  });
  video.addEventListener('playing',() => { playbackLabel(); watchClock(); });
  video.addEventListener('progress', () => { if (needsHeadStart && started) reconcile(); });
  video.addEventListener('canplay', () => { if (needsHeadStart && started) reconcile(); });
  video.addEventListener('waiting', stopClock);
  video.addEventListener('seeking', stopClock);
  video.addEventListener('play',playbackLabel);
  video.addEventListener('pause',() => { stopClock(); playbackLabel(); draw(); });
  video.addEventListener('timeupdate',() => { if (frameHandle === null) draw(); });
  video.addEventListener('seeked',() => { draw(); watchClock(); });
  video.addEventListener('ended',() => { wanted=false; stopClock(); playbackLabel(); paint(total); });
  video.addEventListener('error',() => {
    stopClock();
    wanted = false;
    flow.classList.remove('enhanced');
    panels.forEach(p => p.removeAttribute('aria-hidden'));
    stamp.hidden = steps.hidden = controls.hidden = true;
    video.controls = true;
  });
  flow.classList.add('enhanced');
  video.controls = false;
  steps.hidden = controls.hidden = false;
  paint(0); playbackLabel();
  let near = false;
  function warm() {
    if (!near || document.hidden || !wanted) return;
    video.preload = 'auto';
    approach.disconnect();
    document.removeEventListener('visibilitychange', warm);
  }
  const approach = new IntersectionObserver(([entry]) => {
    near = entry.isIntersecting;
    warm();
  }, {rootMargin:matchMedia('(max-width:760px)').matches ? '1200px 0px 1850px' : '1200px 0px'});
  approach.observe(video);
  document.addEventListener('visibilitychange', warm);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    reconcile();
  }).observe(flow);
  new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting && entry.intersectionRatio >= .24) enter();
  }, {threshold:[0,.24]}).observe(video);
  flow.addEventListener('pointerenter',enter);
  document.addEventListener('visibilitychange',reconcile);
  reduced.addEventListener('change', draw);
})();
