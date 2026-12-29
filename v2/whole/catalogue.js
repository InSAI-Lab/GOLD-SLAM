import {validLink} from '../../assets/site.js?v=contact-section';

const base = new URL(document.body.dataset.base, location.href);
const cards = document.querySelector('#sequence-rows');
const template = document.querySelector('#sequence-card');
const count = document.querySelector('#sequence-count');
const search = document.querySelector('#sequence-search');
const filters = [...document.querySelectorAll('#sequences [data-filter]')];
const labels = {WG:'Weak geometry', HD:'High dynamics', LL:'Low light', E:'Easy'};
let selected = 'all';
let entries = [];
let started = false;

function createCard(record, preset, SequenceMap) {
  const {name,preview} = record;
  const row = template.content.firstElementChild.cloneNode(true);
  row.id = 'sequence-' + name;
  row.querySelector('h4').textContent = name;
  row.querySelector('.platform').textContent = record.platform === 'UAV' ? 'UAV flight' : record.platform;
  row.querySelector('.conditions').textContent = record.tags.map(tag => labels[tag] || tag).join(' · ');
  if (record.reference && record.reference !== 'AprilGrid endpoints') {
    const note = document.createElement('p');
    note.className = 'reference'; note.textContent = record.reference;
    row.querySelector('.sequence-info').append(note);
  }
  const files = row.querySelector('.sequence-files');
  const size = record.size_gib == null ? '' : ' (' + record.size_gib.toFixed(1) + ' GiB)';
  for (const [raw, label] of [[record.data_url,'Sensor data' + size],[record.reference_url,'Reference file']]) {
    const href = validLink(raw);
    if (!href) continue;
    const link = document.createElement('a'); link.href = href; link.textContent = label;
    files.append(link); files.hidden = false;
  }
  function file(suffix) {
    const asset = encodeURIComponent(name) + '-' + suffix;
    return new URL('assets/whole/' + asset, base).href;
  }
  const photo = row.querySelector('.erp-preview');
  photo.href = file('erp.webp');
  const image = photo.querySelector('img');
  image.src = photo.href; image.alt = 'Recorded panoramic image from WHOLE ' + name;
  const previewURL = preview.detail
    ? new URL('v2/whole/interaction/' + encodeURIComponent(name) + '-' + preview.detail.file, base).href : null;
  const view = new SequenceMap(name, preview, file, {...preset, appearance:{...preset?.appearance, background:'light'}}, {previewURL});
  const poster = view.stage.querySelector('img');
  poster.addEventListener('error', () => { poster.hidden = true; view.useCloudPoster(); }, {once:true});
  row.querySelector('.interactive-map').append(view.stage);
  return {record,row};
}

function filterRows() {
  if (!entries.length) return;
  const query = search.value.trim().toLowerCase();
  let matches = 0;
  for (const {record,row} of entries) {
    row.hidden = !(record.name.toLowerCase().includes(query) && (selected === 'all' || record.tags.includes(selected)));
    if (!row.hidden) matches++;
  }
  count.textContent = matches === entries.length ? matches + ' sequences' : matches + ' of ' + entries.length + ' sequences';
  document.querySelector('#empty-state').hidden = matches !== 0;
}
function selectFilter(value) {
  selected = value;
  for (const button of filters) button.setAttribute('aria-pressed', String(button.dataset.filter === selected));
  filterRows();
}
for (const button of filters) button.addEventListener('click', () => selectFilter(button.dataset.filter));
search.addEventListener('input', filterRows);
document.querySelector('#reset-search').addEventListener('click', () => {
  search.value = '';
  selectFilter('all');
  search.focus();
});

function showLinkedSequence() {
  if (!location.hash.startsWith('#sequence-')) return;
  const row = document.getElementById(location.hash.slice(1));
  if (!row?.matches('.sequence-entry')) return;
  if (row.hidden) {
    search.value = '';
    selectFilter('all');
  }
  row.scrollIntoView({block:'start',behavior:'instant'});
}

async function initCatalogue() {
  const [{SequenceMap,loadMapCatalogue},{offerDragHint}] = await Promise.all([
    import('../../assets/map-viewer.js?v=atlas-interaction-3'),
    import('../../assets/motion.js?v=catalogue-hints-1')
  ]);
  const {sequences,presets} = await loadMapCatalogue(base);
  // Inserting the rows above a directly linked section must keep that section in view.
  const target = location.hash && document.getElementById(location.hash.slice(1));
  const restore = target && target.closest('#hardware, #reference, #contact') &&
    Math.abs(target.getBoundingClientRect().top) < innerHeight;
  entries = sequences.map(record => createCard(record,presets[record.name],SequenceMap));
  cards.append(...entries.map(entry => entry.row));
  offerDragHint(cards);
  filterRows();
  document.dispatchEvent(new Event('atlasready'));
  if (restore) target.scrollIntoView({block:'start',behavior:'instant'});
  else showLinkedSequence();
}

function whenNear(element, margin, prepare) {
  const observer = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) return;
    observer.disconnect();
    prepare();
  }, {rootMargin:margin + 'px 0px'});
  observer.observe(element);
}

function startCatalogue() {
  if (started) return;
  started = true;
  initCatalogue().catch(error => {
    count.textContent = 'The sequence catalogue could not be loaded. Please reload the page.';
    console.error(error);
  }).finally(() => {
    const diagram = document.querySelector('#hardware-visual');
    whenNear(diagram.parentElement,850,() => diagram.replaceWith(diagram.content));
  });
}
function followHash() {
  if (!location.hash) return;
  if (location.hash.startsWith('#sequence-')) {
    if (entries.length) showLinkedSequence();
    else startCatalogue();
  } else if (document.getElementById(location.hash.slice(1))?.closest('#whole-dataset, #contact')) {
    startCatalogue();
  }
}
whenNear(document.querySelector('#whole-dataset'),1200,startCatalogue);
const datasetLink = document.querySelector('.mast-dataset');
datasetLink.addEventListener('pointerenter',startCatalogue,{once:true});
datasetLink.addEventListener('focus',startCatalogue,{once:true});
window.addEventListener('hashchange',followHash);
followHash();

const switcher = document.querySelector('.atlas-switch');
const images = {cloud:document.querySelector('#atlas-cloud'), panorama:document.querySelector('#atlas-panorama')};
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const choices = [...switcher.querySelectorAll('button')];
let requestedView = 'cloud';
function preparePanorama() {
  const image = images.panorama;
  if (image.hasAttribute('src')) return;
  image.fetchPriority = 'low';
  image.src = image.dataset.src;
  image.decode().catch(() => {});
}
if (!navigator.connection?.saveData) whenNear(switcher.parentElement,500,preparePanorama);
async function changeView(target) {
  requestedView = target;
  const image = images[target];
  if (image.dataset.src && !image.hasAttribute('src')) image.src = image.dataset.src;
  if (!image.complete || !image.naturalWidth) {
    try { await image.decode(); } catch { return; }
  }
  if (requestedView !== target) return;
  for (const choice of choices) choice.setAttribute('aria-pressed',String(choice.dataset.atlasView === target));
  for (const option of Object.values(images)) option.hidden = option !== image;
  if (!reduced.matches) image.animate([{opacity:.38,transform:'scale(.99)'},{opacity:1,transform:'none'}],{duration:460,easing:'ease-out'});
}
for (const choice of choices) choice.addEventListener('click', () => changeView(choice.dataset.atlasView));
switcher.hidden = false;
