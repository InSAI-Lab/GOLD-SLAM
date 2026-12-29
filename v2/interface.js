(() => {
  'use strict';
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const mast = document.querySelector('.mast');
  const toggle = mast.querySelector('.menu-toggle');
  const links = [...mast.querySelectorAll('nav a, .mast-dataset')];
  const progress = mast.querySelector('.scroll-progress');
  const sections = [...document.querySelectorAll('main > section[id]')];

  function setMenu(open) {
    mast.dataset.open = String(open);
    toggle.setAttribute('aria-expanded', String(open));
    toggle.setAttribute('aria-label', open ? 'Close navigation' : 'Open navigation');
  }
  toggle.addEventListener('click', () => setMenu(toggle.getAttribute('aria-expanded') !== 'true'));
  for (const link of links) link.addEventListener('click', () => setMenu(false));
  document.addEventListener('pointerdown', event => { if (!mast.contains(event.target)) setMenu(false); });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && toggle.getAttribute('aria-expanded') === 'true') {
      setMenu(false);
      toggle.focus();
    }
  });
  matchMedia('(max-width:760px)').addEventListener('change', () => setMenu(false));
  const pagePath = location.pathname.replace(/\/index\.html$/, '/');
  for (const link of document.querySelectorAll('a[href*="#"]')) {
    if (link.origin === location.origin && link.pathname === pagePath && link.hash) {
      link.pathname = location.pathname;
      link.search = location.search;
    }
  }

  let scrollScheduled = false;
  function updateScroll() {
    scrollScheduled = false;
    const y = Math.max(0, window.scrollY);
    mast.toggleAttribute('data-scrolled', y > 4);
    progress.style.transform = 'scaleX(' + Math.min(1, y / Math.max(1,document.documentElement.scrollHeight-innerHeight)) + ')';
    let active = '';
    for (const section of sections) {
      if (section.getBoundingClientRect().top > Math.min(240,innerHeight * .32)) break;
      active = section.dataset.navSection || section.id;
    }
    for (const link of links) {
      if (link.hash.slice(1) === active) link.setAttribute('aria-current','location');
      else link.removeAttribute('aria-current');
    }
  }
  function scheduleScroll() {
    if (!scrollScheduled) { scrollScheduled = true; requestAnimationFrame(updateScroll); }
  }
  addEventListener('scroll', scheduleScroll, {passive:true});
  addEventListener('resize', scheduleScroll);
  document.addEventListener('atlasready', scheduleScroll);
  updateScroll();

  // Only cycle text gradients on headings the reader can see.
  if ('IntersectionObserver' in window) {
    const ink = new IntersectionObserver(entries => {
      for (const entry of entries) entry.target.toggleAttribute('data-ink-visible', entry.isIntersecting);
    });
    for (const word of document.querySelectorAll('.spectrum-word')) ink.observe(word);
  }
  const setPageVisibility = () => document.documentElement.toggleAttribute('data-page-hidden', document.hidden);
  document.addEventListener('visibilitychange', setPageVisibility);
  setPageVisibility();

  if ('IntersectionObserver' in window) {
    const arrival = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting || reduced.matches || entry.target.classList.contains('entered')) continue;
        const fromAbove = entry.boundingClientRect.top < (entry.rootBounds?.top ?? 0) + 2;
        entry.target.style.setProperty('--arrival-sign', fromAbove ? '-1' : '1');
        entry.target.classList.add('entered');
      }
    }, {rootMargin: '48px 0px'});
    // Rearm outside a wider margin so the entrance translation cannot retrigger itself.
    const departure = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) entry.target.classList.remove('entered');
      }
    }, {rootMargin: '100px 0px'});
    function observeWithin(root) {
      for (const item of root.querySelectorAll('[data-enter]')) {
        arrival.observe(item);
        departure.observe(item);
      }
    }
    observeWithin(document);
    document.addEventListener('atlasready', () => observeWithin(document.getElementById('sequence-rows')));
  }

  {
    const root = document.documentElement;
    root.classList.toggle('pointer-live', matchMedia('(any-hover:hover)').matches);
    document.addEventListener('pointerover', event => {
      root.classList.toggle('pointer-live', event.pointerType === 'mouse' || event.pointerType === 'pen');
    }, {passive:true});
    let active, frame, x, y;
    document.addEventListener('pointermove', event => {
      if (event.pointerType === 'touch' || reduced.matches) {
        active?.classList.remove('lit'); active = null; return;
      }
      // Keep card decoration out of a map's pointer/render loop.
      const target = event.buttons || event.target.closest('.map-viewer') ? null : event.target.closest('[data-light]');
      if (active !== target) {
        active?.classList.remove('lit');
        active = target;
        active?.classList.add('lit');
      }
      if (!active) return;
      x = event.clientX; y = event.clientY;
      if (!frame) frame = requestAnimationFrame(() => {
        frame = 0;
        if (!active) return;
        const rect = active.getBoundingClientRect();
        const localX = x - rect.left, localY = y - rect.top;
        const distances = [localX, rect.width - localX, localY, rect.height - localY];
        const edge = distances.indexOf(Math.min(...distances));
        active.style.setProperty('--light-x', (edge === 0 ? 0 : edge === 1 ? rect.width : localX) + 'px');
        active.style.setProperty('--light-y', (edge === 2 ? 0 : edge === 3 ? rect.height : localY) + 'px');
      });
    }, {passive:true});
    document.addEventListener('pointerleave', () => { active?.classList.remove('lit'); active = null; });
  }
})();
