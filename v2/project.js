'use strict';
(() => {
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
const film = document.querySelector('#project-film');
const mast = document.querySelector('.mast');
function typeTitle() {
  const line = document.querySelector('.full-title');
  const text = line.querySelector('.title-reserve').textContent;
  const output = line.querySelector('.typing');
  if (reduceMotion.matches || document.hidden) return;
  line.classList.add('is-typing');
  const start = performance.now();
  function advance(now) {
    const count = Math.min(text.length,Math.floor((now-start)/31)+1);
    if (reduceMotion.matches || document.hidden || count === text.length) {
      line.classList.remove('is-typing');
      output.textContent='';
      return;
    }
    output.textContent = text.slice(0,count);
    requestAnimationFrame(advance);
  }
  requestAnimationFrame(advance);
}
if (document.prerendering) document.addEventListener('prerenderingchange', typeTitle, {once:true});
else typeTitle();

function setupReel() {
  const hero = document.querySelector('.hero');
  const art = hero.querySelector('.hero-art');
  const reel = hero.querySelector('video');
  const controls = hero.querySelector('.hero-controls');
  const toggle = controls.querySelector('.reel-toggle');
  let wanted = !reduceMotion.matches && !navigator.connection?.saveData;
  let visible = hero.getBoundingClientRect().bottom > 0;

  function controlsState() {
    toggle.dataset.paused = String(!wanted);
    const label = wanted ? 'Pause background film' : 'Play background film';
    toggle.setAttribute('aria-label', label);
    toggle.title = label;
    hero.toggleAttribute('data-reel-paused', !wanted || !visible || document.hidden || !film.paused);
  }
  function ensureSource() {
    if (reel.getAttribute('src')) return;
    reel.src = matchMedia('(max-width:760px)').matches ? reel.dataset.mobile : reel.dataset.desktop;
  }
  function reconcile() {
    controlsState();
    if (!wanted || !visible || document.hidden || !film.paused) { reel.pause(); return; }
    ensureSource();
    reel.play().catch(error => {
      if (error.name !== 'AbortError') { wanted = false; controlsState(); }
    });
  }
  reel.addEventListener('playing', () => art.classList.add('is-playing'));
  reel.addEventListener('error', () => { art.classList.remove('is-playing'); wanted = false; controls.hidden = true; hero.setAttribute('data-reel-paused',''); });
  toggle.addEventListener('click', () => { wanted = !wanted; reconcile(); });
  reduceMotion.addEventListener('change', () => { wanted = !reduceMotion.matches && !navigator.connection?.saveData; reconcile(); });
  new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; reconcile(); }).observe(hero);
  document.addEventListener('visibilitychange', reconcile);
  film.addEventListener('play', reconcile);
  film.addEventListener('pause', reconcile);
  controls.hidden = false;
  reconcile();
}
if ('IntersectionObserver' in window) setupReel();
const chapters = document.querySelector('.chapters');
const chapterButtons = [...chapters.querySelectorAll('[data-chapter]')];
let initialSeek = null;
function highlightChapter() {
  let index = 0;
  chapterButtons.forEach((b,i) => { if (Number(b.dataset.chapter)<=film.currentTime+.05) index=i; });
  chapterButtons.forEach((b,i) => {
    const start = Number(b.dataset.chapter);
    const end = chapterButtons[i + 1] ? Number(chapterButtons[i + 1].dataset.chapter) : film.duration;
    const fraction = Number.isFinite(end) ? (film.currentTime - start) / (end - start) : 0;
    b.style.setProperty('--played', Math.max(0, Math.min(1, fraction)));
    if (i===index) b.setAttribute('aria-current','time');
    else b.removeAttribute('aria-current');
  });
}
for (const button of chapterButtons) {
  button.addEventListener('click',() => {
    const time = Number(button.dataset.chapter);
    if (film.readyState) { initialSeek=null; film.currentTime=time; }
    else initialSeek=time;
    if (film.getBoundingClientRect().bottom<mast.offsetHeight+30) {
      film.scrollIntoView({block:'center',behavior:reduceMotion.matches?'instant':'smooth'});
    }
    film.play().catch(() => {});
  });
}
film.addEventListener('loadedmetadata',() => {
  if (initialSeek!==null) { film.currentTime=initialSeek; initialSeek=null; }
});
film.addEventListener('timeupdate',highlightChapter);
chapters.hidden=false;
highlightChapter();

function setupBenchmarks() {
  const dataset = document.querySelector('#bench-filter');
  const metric = document.querySelector('#metric-filter');
  const status = document.querySelector('#table-status');
  const scroller = document.querySelector('.benchmark-scroll');
  const table = scroller.querySelector('table');
  const groups = [...table.tBodies];
  const columns = [...table.querySelectorAll('colgroup')].slice(1);
  const originalColumns = columns.map(group => [...group.children]);
  const columnHeads = [...table.tHead.rows[0].cells].slice(1);
  const metricHeads = [...table.tHead.rows[1].cells];
  const rows = groups.flatMap(group => [...group.rows].slice(1));
  // An out-of-memory result occupies all four metric columns of one method.
  const fields = rows.flatMap(row => {
    let metricIndex = 0;
    return [...row.cells].slice(1).map(cell => {
      const span = cell.colSpan;
      const first = metricIndex % 4;
      metricIndex += span;
      return {cell, first, span};
    });
  });
  const compact = matchMedia('(max-width:760px)');
  let manual = false;

  function setColumns() {
    const single = metric.value !== 'all';
    const index = Number(metric.value);
    table.classList.toggle('single-metric',single);
    columnHeads.forEach(head => { head.colSpan = single ? 1 : 4; });
    columns.forEach((group,i) => {
      if (single) { group.replaceChildren(); group.span=1; }
      else { group.removeAttribute('span'); group.replaceChildren(...originalColumns[i]); }
    });
    metricHeads.forEach((head,i) => { head.hidden = single && i%4 !== index; });
    for (const {cell, first, span} of fields) {
      cell.colSpan = single ? 1 : span;
      cell.hidden = single && span===1 && first!==index;
    }
    groups.forEach(group => { group.rows[0].cells[0].colSpan=single ? 5 : 17; });
    scroller.scrollLeft=0;
  }
  function refine(animate) {
    const matched=[];
    for (const group of groups) {
      group.hidden = Boolean(dataset.value && group.rows[0].textContent.trim()!==dataset.value);
      if (!group.hidden) matched.push(...[...group.rows].slice(1));
    }
    scroller.scrollTop=0;
    status.textContent = matched.length+' sequences · '+metric.selectedOptions[0].textContent;
    if (animate && !reduceMotion.matches && typeof Element.prototype.animate==='function') {
      matched.slice(0,8).forEach((row,i) => row.animate(
        [{opacity:.35,transform:'translateY(6px)'},{opacity:1,transform:'none'}],
        {duration:360,delay:Math.min(i,5)*24,easing:'ease-out'}));
    }
  }
  function screenDefault() {
    if (manual) return;
    metric.value=compact.matches?'0':'all';
    setColumns(); refine(false);
  }
  dataset.addEventListener('change',() => refine(true));
  metric.addEventListener('change',() => { manual=true; setColumns(); refine(true); });
  compact.addEventListener('change',screenDefault);
  for (const label of [dataset,metric]) label.closest('label').hidden=false;
  screenDefault();
}
setupBenchmarks();

const dialog = document.querySelector('#figure-dialog');
const zoomLevel = dialog.querySelector('[data-zoom-level]');
if (typeof dialog.showModal === 'function') {
  document.querySelector('[data-zoom]').addEventListener('click',event => {
    if (event.ctrlKey||event.metaKey||event.shiftKey||event.altKey) return;
    event.preventDefault();
    dialog.showModal();
    document.body.classList.add('modal-open');
  });
  dialog.querySelector('[autofocus]').addEventListener('click',() => dialog.close());
  dialog.addEventListener('click',event => {
    if (event.target !== dialog) return;
    const rect=dialog.getBoundingClientRect();
    if (event.clientX<rect.left||event.clientX>rect.right||event.clientY<rect.top||event.clientY>rect.bottom) dialog.close();
  });
  function setZoom(zoomed) {
    dialog.dataset.zoomed=String(zoomed);
    zoomLevel.setAttribute('aria-pressed',String(zoomed));
    zoomLevel.textContent=zoomed ? 'Fit to screen':'Actual size';
  }
  zoomLevel.addEventListener('click',() => setZoom(dialog.dataset.zoomed!=='true'));
  dialog.addEventListener('close',() => { document.body.classList.remove('modal-open'); setZoom(false); });
}

const panel = document.querySelector('#scene-panel');
new MutationObserver(() => {
  if (!reduceMotion.matches) panel.animate([{opacity:.5},{opacity:1}], {duration:420,easing:'ease-out'});
}).observe(panel, {attributes:true,attributeFilter:['aria-labelledby']});
})();
