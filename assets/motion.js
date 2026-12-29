const motionPreference = matchMedia('(prefers-reduced-motion: reduce)');

function watchEntrances() {
  const elements = [...document.querySelectorAll('[data-reveal]')];
  if (!elements.length || !('IntersectionObserver' in window)) return;
  let enter, away, lead;

  function configure() {
    const nextLead = Math.min(96, Math.round(document.documentElement.clientHeight * .08));
    if (enter && nextLead === lead && !motionPreference.matches) return;
    enter?.disconnect();
    away?.disconnect();
    enter = away = null;
    if (motionPreference.matches) {
      for (const el of elements) delete el.dataset.revealState;
      return;
    }
    lead = nextLead;
    // Start just before the edge so tall figures are visible as they enter.
    enter = new IntersectionObserver(entries => {
      for (const {target, isIntersecting} of entries) {
        if (isIntersecting && target.dataset.revealState === 'waiting') {
          target.dataset.revealState = target.matches(':focus-within') ? 'shown' : 'entering';
        }
      }
    }, {rootMargin:lead + 'px 0px'});
    // Re-arm only once the entire element is comfortably offscreen.
    away = new IntersectionObserver(entries => {
      for (const {target, isIntersecting} of entries) {
        if (!isIntersecting && !target.matches(':focus-within')) target.dataset.revealState = 'waiting';
      }
    }, {rootMargin:'160px 0px'});
    for (const el of elements) {
      if (!el.dataset.revealState) el.dataset.revealState = 'waiting';
      enter.observe(el);
      away.observe(el);
    }
  }

  document.addEventListener('animationend', event => {
    if (event.animationName === 'section-enter' && event.target.dataset.revealState === 'entering') {
      event.target.dataset.revealState = 'shown';
    }
  });
  document.addEventListener('focusin', event => {
    const el = event.target.closest('[data-reveal]');
    if (el) el.dataset.revealState = 'shown';
  });
  configure();
  motionPreference.addEventListener('change', configure);
  window.addEventListener('resize', configure);
}

watchEntrances();

function handOverlay() {
  const layer = document.createElement('div');
  layer.className = 'map-gesture';
  layer.setAttribute('aria-hidden', 'true');
  layer.innerHTML = `<div class="gesture-guide"><svg viewBox="15 3 107 74" focusable="false">
    <circle class="contact-ring" cx="82" cy="22" r="9"/>
    <path class="drag-trail" d="M82 22 Q59 10 34 20" pathLength="1"/>
    <g transform="translate(82 22)"><g class="drag-hand">
      <path d="M-2 16V2.4C-2-1.3 3.4-1.3 3.4 2.4v7c0-3.5 5-3.5 5 0v1.7c0-3.2 4.9-3.2 4.9 0v2.1c0-3.1 4.8-3.1 4.8.1v8.1c0 6.3-3.8 10.7-9.3 10.7H7c-3.6 0-6.3-1.9-9-5.5l-6-8.6c-1.8-2.6 1.5-5.7 3.8-3.3l2.2 2.3z"/>
    </g></g>
  </svg><span>Drag to rotate</span></div>`;
  return layer;
}

export function offerDragHint(catalogue) {
  const key = 'whole-map-dragged-v2';
  try { if (sessionStorage.getItem(key)) return; } catch {}
  const hints = new Map();
  const listeners = new AbortController();
  const observer = new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries) {
      hints.get(target).hidden = !isIntersecting;
    }
  });

  function learned() {
    observer.disconnect();
    listeners.abort();
    for (const hint of hints.values()) hint.remove();
    try { sessionStorage.setItem(key, '1'); } catch {}
  }

  for (const map of catalogue.querySelectorAll('.map-viewer')) {
    const hint = handOverlay();
    hint.hidden = true;
    hints.set(map, hint);
    map.append(hint);
    observer.observe(map);
    map.addEventListener('mapinteraction', learned, {signal:listeners.signal});
  }
}
