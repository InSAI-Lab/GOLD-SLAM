(() => {
  const holder = document.querySelector('.showcase');
  if (!holder) return;
  const canvas = document.getElementById('scene-image');
  const video = document.getElementById('scene-video');
  const poster = document.getElementById('scene-poster');
  const context = canvas?.getContext('2d', {alpha:false});
  const positions = new Map();
  let WebpPlayer;
  let player = null;
  let playbackFailed = false;
  const tabs = document.getElementById('scene-tabs');
  const panel = document.getElementById('scene-panel');
  const toggle = document.getElementById('animation-toggle');
  const speed = document.getElementById('scene-speed');
  const status = document.getElementById('showcase-status');
  const layout = matchMedia('(max-width: 760px)');
  const film = document.getElementById('project-film');
  const mobile = matchMedia('(max-width: 640px)');
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  let scenes = [], selected = null, paused = reducedMotion.matches, visible = false;
  let nearby = false;

  function updateButton() {
    const resume = paused && positions.has(selected?.id);
    let action = paused ? (resume ? 'Resume' : 'Play') : 'Pause';
    if (playbackFailed || !selected) action = 'Retry';
    toggle.querySelector('.toggle-label').textContent = action;
    toggle.querySelector('.pause-symbol').textContent = action === 'Pause' ? 'Ⅱ' : '▶';
    toggle.setAttribute('aria-label', action + ' animation');
  }

  function updatePlayback() {
    if (!selected) return;
    const playing = !paused && !playbackFailed && visible && !document.hidden && (!film || film.paused || film.ended);
    if (playing) player?.start();
    else player?.pause();
    holder.dataset.state = playbackFailed ? 'error' : playing ? 'playing' : 'paused';
    updateButton();
  }

  function failed() {
    playbackFailed = true;
    player?.close();
    player = null;
    updatePlayback();
    status.classList.remove('sr-only');
    status.textContent = 'The animation could not be loaded. Select Retry.';
  }

  function nativePlayer(scene, small, saved) {
    const events = new AbortController();
    let hasMetadata = false;
    video.addEventListener('loadedmetadata', () => {
      hasMetadata = true;
      if (saved > 0) video.currentTime = Math.min(saved, video.duration);
    }, {signal:events.signal});
    video.addEventListener('error', () => { if (video.error) failed(); }, {signal:events.signal});
    video.poster = small ? scene.mobile_poster : scene.poster;
    video.preload = nearby && !document.hidden && !navigator.connection?.saveData && (!paused || saved > 0) ? 'auto' : 'none';
    video.src = small ? scene.mobile_video : scene.video;
    function pause() {
      video.pause();
      if (hasMetadata && video.currentTime > 0) positions.set(scene.id, video.currentTime);
    }
    return {
      start() {
        if (!video.paused) return;
        video.play().catch(error => {
          if (events.signal.aborted || error.name === 'AbortError') return;
          if (error.name === 'NotAllowedError') { paused = true; updatePlayback(); }
          else failed();
        });
      },
      pause,
      close() { events.abort(); pause(); }
    };
  }

  function loadScene() {
    player?.close();
    playbackFailed = false;
    const scene = selected;
    const small = mobile.matches;
    const saved = positions.get(scene.id);
    if (video) {
      player = nativePlayer(scene, small, saved);
      updatePlayback();
      return;
    }
    const next = saved == null ? 0 : (saved + 1) % scene.frames;
    player = new WebpPlayer(scene, small, next, (image, frame) => {
      if (canvas.width !== image.width || canvas.height !== image.height) {
        canvas.width = image.width;
        canvas.height = image.height;
      }
      context.drawImage(image, 0, 0);
      canvas.dataset.frame = String(frame);
      canvas.dataset.scene = scene.id;
      canvas.hidden = false;
      poster.hidden = true;
      positions.set(scene.id, frame);
    }, failed);
    poster.src = small ? scene.mobile_poster : scene.poster;
    poster.alt = canvas.getAttribute('aria-label');
    if (canvas.dataset.scene !== scene.id) {
      poster.hidden = false;
      canvas.hidden = true;
      delete canvas.dataset.frame;
    }
    if (paused && saved != null && canvas.hidden) player.restore(saved);
    updatePlayback();
  }

  function choose(scene, focus = false) {
    const changed = selected?.id !== scene.id;
    selected = scene;
    for (const button of tabs.children) {
      const active = button.dataset.scene === scene.id;
      button.setAttribute('aria-selected', String(active));
      button.tabIndex = active ? 0 : -1;
      if (active && focus) button.focus({preventScroll:true});
    }
    document.getElementById('scene-label').textContent = scene.label;
    if (speed) {
      speed.hidden = !Number.isFinite(scene.speed) || scene.speed <= 0;
      speed.textContent = speed.hidden ? '' : `${scene.speed}× speed`;
    }
    panel.setAttribute('aria-labelledby', 'scene-tab-' + scene.id);
    (video || canvas).setAttribute('aria-label', scene.label + ' Gaussian reconstruction with a synchronized front-view inset and per-frame PSNR');
    status.classList.add('sr-only');
    status.textContent = speed && !speed.hidden ? `${scene.label}, ${speed.textContent}` : scene.label;
    if (changed || !player) loadScene();
  }

  toggle.addEventListener('click', () => {
    if (!selected) { loadCatalogue(); return; }
    if (playbackFailed) {
      paused = false;
      status.classList.add('sr-only');
      loadScene();
      return;
    }
    paused = !paused;
    updatePlayback();
  });
  mobile.addEventListener('change', () => { if (selected) loadScene(); });
  reducedMotion.addEventListener('change', () => { paused = reducedMotion.matches; updatePlayback(); });
  document.addEventListener('visibilitychange', updatePlayback);
  for (const event of ['play','pause','ended']) film?.addEventListener(event, updatePlayback);
  function updateOrientation() {
    tabs.setAttribute('aria-orientation', layout.matches ? 'horizontal' : 'vertical');
  }
  updateOrientation();
  layout.addEventListener('change', updateOrientation);
  new IntersectionObserver(entries => {
    visible = entries[0].isIntersecting; updatePlayback();
  }, {threshold:0.02}).observe(panel);
  if (video) {
    new IntersectionObserver(([entry]) => {
      nearby = entry.isIntersecting;
      if (nearby) {
        if (!player && selected && !playbackFailed) loadScene();
        if (!paused && !document.hidden && !navigator.connection?.saveData) video.preload = 'auto';
      } else if (player && video.networkState === video.NETWORK_LOADING) {
        // Pausing alone still downloads the rest of this reconstruction behind the next video.
        const ranges = video.buffered;
        if (ranges.length === 1 && ranges.start(0) < .05 && ranges.end(0) >= video.duration - .1) return;
        player.close();
        player = null;
        video.preload = 'none';
        video.removeAttribute('src');
        video.load();
      }
    }, {rootMargin:'380px 0px 650px'}).observe(panel);
  }
  window.addEventListener('pagehide', () => player?.pause());
  window.addEventListener('pageshow', updatePlayback);

  async function readCatalogue(cache) {
    // Older catalogues describe complete 10 fps images and have no frame indices.
    const format = video ? 'native-h264-v1' : 'indexed-webp-v1';
    const response = await fetch('showcase.json?format=' + format, {cache});
    if (!response.ok) throw new Error('Reconstruction catalogue unavailable');
    const {scenes: entries} = await response.json();
    const fields = ['id', 'label', 'poster', 'mobile_poster', 'thumbnail',
      ...(video ? ['video','mobile_video'] : ['image','mobile_image','frame_index'])];
    if (!Array.isArray(entries) || !entries.length) return null;
    const valid = entries.every(entry => entry && fields.every(key => typeof entry[key] === 'string' && entry[key].trim()) &&
      Number.isInteger(entry.frames) && entry.frames > 0 && Number.isInteger(entry.fps) && entry.fps > 0);
    return valid ? entries : null;
  }

  function renderTabs() {
    for (const scene of scenes) {
      const button = document.createElement('button');
      button.type = 'button'; button.className = 'scene-tab'; button.dataset.scene = scene.id;
      button.id = 'scene-tab-' + scene.id; button.setAttribute('role','tab');
      button.setAttribute('aria-controls','scene-panel'); button.setAttribute('aria-selected','false'); button.tabIndex=-1;
      const thumb = document.createElement('img');
      thumb.src = scene.thumbnail; thumb.alt = ''; thumb.width=240; thumb.height=120; thumb.loading='lazy';
      const [dataset, sequence] = scene.label.split(' · ');
      const copy = document.createElement('span'); copy.className = 'tab-copy';
      const source = document.createElement('span'); source.className = 'tab-dataset'; source.textContent = dataset;
      const name = document.createElement('span'); name.className = 'tab-name'; name.textContent = sequence;
      copy.append(source, name); button.append(thumb, copy);
      button.addEventListener('click', () => choose(scene));
      if (video) {
        let preview;
        const preparePoster = () => {
          if (preview || navigator.connection?.saveData) return;
          preview = new Image();
          preview.fetchPriority = 'low';
          preview.src = mobile.matches ? scene.mobile_poster : scene.poster;
        };
        button.addEventListener('pointerenter', preparePoster);
        button.addEventListener('focus', preparePoster);
      }
      button.addEventListener('keydown', event => {
        const i = scenes.indexOf(scene);
        const next = {ArrowRight:(i+1)%scenes.length,ArrowLeft:(i-1+scenes.length)%scenes.length,ArrowDown:(i+1)%scenes.length,ArrowUp:(i-1+scenes.length)%scenes.length,Home:0,End:scenes.length-1}[event.key];
        if (next !== undefined) { event.preventDefault(); choose(scenes[next],true); }
      });
      tabs.append(button);
    }
  }

  async function loadCatalogue() {
    toggle.disabled = true;
    try {
      const [catalogue, decoder] = await Promise.all([
        readCatalogue('no-cache'),
        canvas ? import('./webp-player.js') : null
      ]);
      WebpPlayer = decoder?.WebpPlayer;
      scenes = catalogue || await readCatalogue('reload');
      if (!scenes) throw new Error('Incompatible reconstruction catalogue');
      renderTabs();
      const requested = new URLSearchParams(location.search).get('scene');
      choose(scenes.find(scene => scene.id === requested) || scenes[0]);
    } catch (error) {
      status.classList.remove('sr-only');
      status.textContent = 'The scene list could not be loaded. Select Retry.';
      holder.dataset.state = 'error';
      updateButton();
      console.error(error);
    } finally {
      toggle.disabled = false;
    }
  }

  loadCatalogue();
})();
