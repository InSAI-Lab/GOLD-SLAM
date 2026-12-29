'use strict';

const compare = document.getElementById('comparison');
const range = document.getElementById('comparison-range');
range.addEventListener('input', () => {
  compare.style.setProperty('--split', range.value + '%');
  range.setAttribute('aria-valuetext', range.value + '% without DAEP');
});

const video = document.getElementById('project-film');
const play = document.querySelector('.film-play');
play.hidden = false;
function playFilm() {
  video.play().catch(() => { /* Native controls remain available. */ });
}
play.addEventListener('click', playFilm);
video.addEventListener('play', () => {
  video.parentElement.classList.add('started');
  play.hidden = true;
});
document.querySelector('[data-open-film]').addEventListener('click', event => {
  if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  playFilm();
});
let filmHasBeenVisible = false;
new IntersectionObserver(([entry]) => {
  if (entry.isIntersecting) filmHasBeenVisible = true;
  else if (filmHasBeenVisible && !document.fullscreenElement && !video.webkitDisplayingFullscreen) video.pause();
}).observe(video);
