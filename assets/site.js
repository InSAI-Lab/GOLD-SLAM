'use strict';

const base = new URL(document.body.dataset.base, window.location.href);

export function validLink(value) {
  if (typeof value !== 'string' || !value.trim()) return null;
  try {
    const url = new URL(value, base);
    return ['http:', 'https:'].includes(url.protocol) ? url.href : null;
  } catch { return null; }
}

async function siteConfig() {
  const response = await fetch(new URL('site-config.json', base));
  if (!response.ok) throw new Error('Site configuration unavailable');
  const config = await response.json();
  document.querySelectorAll('[data-release-href], [data-config-href]').forEach(link => {
    const pending = link.closest('.pending-resources');
    const key = link.dataset.releaseHref || link.dataset.configHref;
    const url = validLink(config[key]);
    if (!url || (key === 'github_url' && !config.github_public)) return;
    link.href = url;
    link.hidden = false;
    if (pending) {
      link.removeAttribute('aria-disabled');
      link.removeAttribute('aria-describedby');
      pending.before(link);
      pending.hidden = !pending.querySelector('[data-release-href]');
    }
  });
  if (config.contact) {
    for (const contact of document.querySelectorAll('[data-contact]')) {
      if (contact instanceof HTMLAnchorElement) contact.href = `mailto:${config.contact}`;
      else contact.textContent = config.contact;
    }
  }
  const citation = document.getElementById('citation-block');
  if (config.citation && citation) {
    citation.hidden = false;
    document.getElementById('citation-text').textContent = config.citation;
    const copy = document.getElementById('copy-citation');
    copy.addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(config.citation); copy.textContent = 'Copied'; }
      catch { copy.textContent = 'Select and copy the citation above'; }
    });
  }
}

siteConfig().catch(error => console.error(error));
