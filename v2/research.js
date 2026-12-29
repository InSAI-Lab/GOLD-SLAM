(() => {
  'use strict';
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');

  function setupField() {
    const field = document.getElementById('observation-field');
    const hero = field.closest('.hero');
    const copy = hero.querySelector('.hero-content');
    const marks = document.createElement('div');
    marks.className = 'field-events';
    const cursor = document.createElement('div');
    cursor.className = 'cursor-matrix';
    field.append(marks, cursor);
    let protectedRects = [], locations = [];
    let width = 0, height = 0, resetFrame = 0;
    const random = (min, max) => min + Math.random() * (max - min);

    const kinds = ['mesh', 'scan', 'splat'];
    const colors = [
      ['#73ecd4', '#d6f7c6'], ['#dfac69', '#ffdf9d'],
      ['#66cee0', '#b9e7ef'], ['#e6a180', '#f7cf9b']
    ];

    // Each small layer is drawn once. The compositor handles its fade and motion.
    function paintMark(mark, kind, w, h) {
      const [color, light] = colors[Math.floor(Math.random() * colors.length)];
      const dpi = Math.min(devicePixelRatio || 1, 2);
      const flipped = Math.random() < .5;
      const layers = ['field-base', 'field-accent'].map(name => {
        const canvas = document.createElement('canvas');
        canvas.className = name;
        canvas.width = Math.ceil(w * dpi);
        canvas.height = Math.ceil(h * dpi);
        mark.append(canvas);
        const ctx = canvas.getContext('2d');
        if (!ctx) return null;
        ctx.scale(canvas.width / 156, canvas.height / 86);
        if (flipped) { ctx.translate(156, 0); ctx.scale(-1, 1); }
        ctx.fillStyle = color;
        return ctx;
      });
      const [base, accent] = layers;
      if (!base || !accent) return;
      function dot(ctx, x, y, size, alpha) {
        ctx.globalAlpha = alpha;
        ctx.beginPath();
        ctx.arc(x, y, size, 0, Math.PI * 2);
        ctx.fill();
      }
      if (kind === 'mesh') {
        const points = [[10,54],[33,25],[51,65],[64,36],[85,13],[99,54],[122,31],[144,42]]
          .map(([x,y]) => [x + random(-5,5), y + random(-6,6)]);
        base.lineJoin = 'round';
        base.lineWidth = 1.25;
        for (const [i, triangle] of [[0,1,3],[0,3,2],[2,3,5],[1,4,3],[3,4,6],[3,6,5],[5,6,7]].entries()) {
          base.beginPath();
          triangle.forEach((id,j) => { const [x,y] = points[id]; if (j) base.lineTo(x,y); else base.moveTo(x,y); });
          base.closePath();
          base.fillStyle = i % 3 === 0 ? light : color;
          base.globalAlpha = random(.045,.14);
          base.fill();
          base.strokeStyle = color;
          base.globalAlpha = .50;
          base.stroke();
        }
        accent.fillStyle = light;
        for (const [i, [x, y]] of points.entries()) {
          dot(base, x, y, i % 3 ? 1.9 : 2.7, .88);
          if (i % 2 === 0) dot(accent, x, y, 2.2, .98);
        }
      } else if (kind === 'scan') {
        // Broken scan lines across a shallow, sloping surface.
        const bend = random(6,13);
        accent.fillStyle = light;
        for (let row=0; row<5; row++) {
          for (let col=0; col<24; col++) {
            if (Math.random() < .11 || col < row % 3 || col > 23 - row % 4) continue;
            const u = col / 23;
            const x = 9 + 126*u + row*2;
            const y = 42 - u*17 + Math.sin(u*4.4 + .16*row)*bend + (row-2)*6 + random(-.7,.7);
            dot(base,x,y,random(.75,1.6),random(.38,.86));
            if (Math.abs(col - (9+row)) < 3) dot(accent,x,y,1.6,.95);
          }
        }
      } else {
        // Anisotropic splats follow a curved patch, with their long axes along its tangent.
        for (let i=0; i<34; i++) {
          const u = random(-1,1), v = random(-1,1);
          const x = 78 + u*55 + v*7;
          const y = 47 - u*15 + u*u*10 + v*13;
          const rx = random(5,13), ry = random(1.6,3.8), rotation = -.32 + u*.38 + random(-.16,.16);
          base.save();
          base.translate(x,y); base.rotate(rotation); base.scale(rx,ry);
          const feather = base.createRadialGradient(0,0,0,0,0,1);
          feather.addColorStop(0, i%4===0 ? light : color);
          feather.addColorStop(.43, color+'b8');
          feather.addColorStop(1, color+'00');
          base.globalAlpha = random(.59,.95);
          base.fillStyle = feather; base.fillRect(-1,-1,2,2);
          base.restore();
          if (i%6===0) {
            accent.fillStyle = light;
            accent.beginPath(); accent.ellipse(x,y,rx*.43,ry*.5,rotation,0,Math.PI*2); accent.fill();
          }
        }
      }
    }

    function reset() {
      resetFrame = 0;
      const bounds = field.getBoundingClientRect();
      width = bounds.width;
      height = bounds.height;
      if (!width || !height) return;
      // Actual line boxes leave the space between wrapped lines and columns available.
      protectedRects = [];
      function protect(rect) {
        if (rect.width && rect.height) protectedRects.push({
          l: rect.left - bounds.left - 6, r: rect.right - bounds.left + 6,
          t: rect.top - bounds.top - 5, b: rect.bottom - bounds.top + 5
        });
      }
      const text = document.createTreeWalker(copy, NodeFilter.SHOW_TEXT);
      const range = document.createRange();
      while (text.nextNode()) {
        const node = text.currentNode;
        if (!node.textContent.trim() || node.parentElement.closest('svg,.typing,.sr-only')) continue;
        range.selectNodeContents(node);
        for (const rect of range.getClientRects()) protect(rect);
      }
      for (const item of hero.querySelectorAll('.hero-content img,.hero-dock a,.hero-controls')) protect(item.getBoundingClientRect());

      // Knock out glyph lines in the decorative layer. Marks can now cross the middle
      // of the composition without ever passing in front of a name or control.
      const holes = protectedRects.map(r => 'M' + r.l.toFixed(1) + ' ' + r.t.toFixed(1) + 'H' + r.r.toFixed(1) + 'V' + r.b.toFixed(1) + 'H' + r.l.toFixed(1) + 'Z').join('');
      const mask = '<svg xmlns="http://www.w3.org/2000/svg" width="' + width + '" height="' + height + '"><defs><mask id="space"><rect width="100%" height="100%" fill="white"/><path d="' + holes + '"/></mask></defs><rect width="100%" height="100%" fill="white" mask="url(#space)"/></svg>';
      marks.style.maskImage = 'url("data:image/svg+xml,' + encodeURIComponent(mask) + '")';

      const still = reduced.matches || Boolean(navigator.connection?.saveData);
      field.classList.toggle('still-field', still);
      const count = still ? 4 : Math.max(6, Math.min(width < 680 ? 8 : 15, Math.round(width * height / 90000)));
      locations = [];
      const slots = Array.from({length: count}, () => document.createElement('span'));
      marks.replaceChildren(...slots);

      const offset = Math.floor(Math.random()*kinds.length);
      function draw(slot, index, first) {
        const kind = kinds[(index + offset + Number(slot.dataset.turn || 0)) % kinds.length];
        const scale = Math.min(1.24, Math.max(.75, width / 1140));
        const w = random(90,166) * scale;
        const h = w * random(.47,.70);
        const pos = choosePosition(index, w, h);
        locations[index] = pos;
        const mark = document.createElement('i');
        mark.className = 'field-mark field-' + kind;
        mark.style.left = pos.x + 'px';
        mark.style.top = pos.y + 'px';
        mark.style.width = w + 'px';
        mark.style.height = h + 'px';
        const life = random(5.8,9.5);
        mark.style.setProperty('--life', life + 's');
        mark.style.setProperty('--tilt', random(-14,14) + 'deg');
        mark.style.setProperty('--delay', (first ? -random(.12,.82)*life : random(.08,.55)) + 's');
        paintMark(mark,kind,w,h);
        if (!still) mark.addEventListener('animationend', event => {
          if (event.target !== mark || event.animationName !== 'field-appearance' || !slot.isConnected) return;
          slot.dataset.turn = String(Number(slot.dataset.turn || 0) + 1);
          draw(slot,index,false);
        });
        slot.replaceChildren(mark);
      }
      slots.forEach((slot,i) => draw(slot,i,true));
    }

    function choosePosition(index, w, h) {
      let best;
      for (let attempt=0; attempt<35; attempt++) {
        const x = random(w*.24, width-w*.24), y = random(h*.24, height-h*.24);
        const l = x-w*.43, r = x+w*.43, t = y-h*.36, b = y+h*.36;
        let penalty = 0;
        for (const rect of protectedRects) {
          penalty += Math.max(0, Math.min(r,rect.r)-Math.max(l,rect.l)) * Math.max(0, Math.min(b,rect.b)-Math.max(t,rect.t));
        }
        penalty = Math.max(0, penalty - w*h*.16);
        for (const [i, p] of locations.entries()) {
          if (i !== index && Math.hypot(p.x-x, p.y-y) < (w+p.w)*.36) penalty += 450;
        }
        if (!best || penalty < best.penalty) best = {x, y, w, penalty};
        if (!penalty) break;
      }
      return best;
    }
    function scheduleReset() {
      if (!resetFrame) resetFrame = requestAnimationFrame(reset);
    }
    const sizing = new ResizeObserver(scheduleReset);
    sizing.observe(field);
    sizing.observe(copy);
    document.fonts.ready.then(scheduleReset);
    reduced.addEventListener('change', scheduleReset);

    let pointerFrame = 0, clientX, clientY;
    function hideCursor() {
      if (pointerFrame) cancelAnimationFrame(pointerFrame);
      pointerFrame = 0;
      cursor.classList.remove('pointed');
    }
    hero.addEventListener('pointermove', event => {
      if (event.pointerType === 'touch' || document.hidden || event.buttons) { hideCursor(); return; }
      clientX = event.clientX; clientY = event.clientY;
      if (pointerFrame) return;
      pointerFrame = requestAnimationFrame(() => {
        pointerFrame = 0;
        const bounds = field.getBoundingClientRect();
        const x = clientX-bounds.left, y = clientY-bounds.top;
        cursor.style.transform = 'translate3d(' + x + 'px,' + y + 'px,0) translate(-50%,-50%)';
        cursor.classList.toggle('over-copy', protectedRects.some(rect => x>=rect.l && x<=rect.r && y>=rect.t && y<=rect.b));
        cursor.classList.add('pointed');
      });
    }, {passive: true});
    for (const event of ['pointerleave', 'pointercancel', 'pointerdown']) hero.addEventListener(event, hideCursor);
    window.addEventListener('scroll', hideCursor, {passive:true});
    window.addEventListener('blur', hideCursor);
    document.addEventListener('keydown', hideCursor);
    document.addEventListener('visibilitychange', hideCursor);
  }

  function setupPipeline() {
    const box = document.querySelector('.pipeline');
    const tabs = [...box.querySelectorAll('[role="tab"]')];
    const evidence = [...document.querySelectorAll('[data-evidence]')];
    const panels = tabs.map(tab => document.getElementById(tab.getAttribute('aria-controls')));
    const prepared = new WeakSet();
    function prepareFigures(figures) {
      for (const figure of figures) {
        for (const image of figure.querySelectorAll('img')) {
          if (prepared.has(image)) continue;
          prepared.add(image);
          if (figure.hidden) image.fetchPriority = 'low';
          image.loading = 'eager';
          image.decode().catch(() => prepared.delete(image));
        }
      }
    }
    const replay = matchMedia('(max-width:760px)').matches ? document.getElementById('flow-video') : null;
    let approaching = false;
    function warmFigures() {
      if (!approaching || navigator.connection?.saveData) return;
      if (replay && !replay.ended && box.getBoundingClientRect().top > innerHeight + 24) {
        // Leave the first few seconds of a phone's connection to the visible sensor replay.
        const t = replay.currentTime;
        const ranges = replay.buffered;
        let ready = false;
        for (let i=0; i<ranges.length; i++) {
          if (ranges.start(i) <= t + .05 && ranges.end(i) >= t + 4) ready = true;
        }
        if (!ready) return;
      }
      prepareFigures(evidence);
      approach.disconnect();
      arrival?.disconnect();
      replay?.removeEventListener('progress', warmFigures);
    }
    const approach = new IntersectionObserver(([entry]) => {
      approaching = entry.isIntersecting;
      warmFigures();
    }, {rootMargin:'1200px 0px'});
    const arrival = replay ? new IntersectionObserver(warmFigures, {rootMargin:'24px 0px'}) : null;
    approach.observe(box);
    arrival?.observe(box);
    replay?.addEventListener('progress', warmFigures);
    tabs.forEach((tab, i) => {
      const prepare = () => prepareFigures(evidence.filter(figure => figure.dataset.evidence === panels[i].id));
      tab.addEventListener('pointerenter', prepare, {once:true});
      tab.addEventListener('focus', prepare, {once:true});
    });
    const signals = panels.map(panel => {
      const line = panel.querySelector('.pipeline-signal');
      const reserve = document.createElement('span');
      reserve.className = 'signal-reserve';
      reserve.textContent = line.textContent;
      const typed = document.createElement('span');
      typed.className = 'signal-typed';
      typed.setAttribute('aria-hidden', 'true');
      typed.textContent = reserve.textContent;
      line.replaceChildren(reserve, typed);
      return {line, typed, text: reserve.textContent};
    });
    let current = 0, timer, visible = false, played = false;
    function finish() {
      clearTimeout(timer);
      const {line, typed, text} = signals[current];
      typed.textContent = text;
      line.classList.remove('is-typing');
    }
    function type() {
      finish();
      if (!visible || reduced.matches) return;
      const {line, typed, text} = signals[current];
      let count = 0;
      line.classList.add('is-typing');
      function tick() {
        count++;
        typed.textContent = text.slice(0, count);
        if (count < text.length) timer = setTimeout(tick, 24);
        else line.classList.remove('is-typing');
      }
      tick();
    }
    function choose(index) {
      finish();
      current = index;
      tabs.forEach((tab, i) => {
        const active = i === index;
        tab.setAttribute('aria-selected', String(active));
        tab.tabIndex = active ? 0 : -1;
        panels[i].setAttribute('role', 'tabpanel');
        panels[i].setAttribute('aria-labelledby', tab.id);
        panels[i].setAttribute('aria-hidden', String(!active));
        panels[i].inert = !active;
        panels[i].tabIndex = active ? 0 : -1;
      });
      for (const figure of evidence) figure.hidden = figure.dataset.evidence !== panels[index].id;
      if (visible) prepareFigures(evidence.filter(figure => !figure.hidden));
      type();
    }
    tabs.forEach((tab, i) => {
      tab.addEventListener('click', () => { if (current !== i) choose(i); });
      tab.addEventListener('keydown', event => {
        let next;
        switch (event.key) {
          case 'ArrowRight': next = (i + 1) % tabs.length; break;
          case 'ArrowLeft': next = (i + tabs.length - 1) % tabs.length; break;
          case 'Home': next = 0; break;
          case 'End': next = tabs.length - 1; break;
          default: return;
        }
        event.preventDefault();
        choose(next);
        tabs[next].focus();
      });
    });
    box.classList.add('has-tabs');
    box.querySelector('[role="tablist"]').hidden = false;
    choose(0);
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      if (visible && !played) { played = true; type(); }
      if (!visible) finish();
    }, {threshold: .15}).observe(box);
    reduced.addEventListener('change', finish);
  }

  function setupDepthChart() {
    const chart = document.getElementById('depth-chart');
    const table = document.querySelector('.benchmark-table');
    const scope = document.getElementById('bench-filter');
    const labels = [...table.tHead.rows[0].cells].slice(1).map(th => th.textContent.trim());
    // Read the original metric columns before the compact table projects a single metric.
    const records = [...table.tBodies].flatMap(body => {
      const group = body.rows[0].textContent.trim();
      return [...body.rows].slice(1).map(row => {
        const sequence = row.cells[0].firstChild.textContent.trim();
        const depths = [];
        let col = 0;
        for (const cell of [...row.cells].slice(1)) {
          col += cell.colSpan;
          if (col % 4 === 0) depths.push(cell.classList.contains('oom') ? null : Math.round(Number(cell.textContent) * 1000));
        }
        return {group, sequence, depths};
      });
    });
    function aggregate(group) {
      const all = records.filter(record => !group || group === record.group);
      const matched = all.filter(record => record.depths.length === labels.length && record.depths.every(Number.isFinite));
      const methods = labels.map((name, i) => {
        const ordered = [...matched].sort((a, b) => a.depths[i] - b.depths[i]);
        const mean = matched.reduce((sum, row) => sum + row.depths[i], 0) / matched.length / 1000;
        return {name, i, mean, min: ordered[0], max: ordered.at(-1)};
      });
      return {methods};
    }
    const scopes = new Map([...scope.options].map(opt => [opt.value, aggregate(opt.value)]));
    const maxMean = Math.max(...[...scopes.values()].flatMap(group => group.methods.map(method => method.mean).filter(Number.isFinite)));
    if (!Number.isFinite(maxMean) || maxMean <= 0) return;
    const step = Math.max(.5, Math.ceil(maxMean / 4 * 2) / 2);
    const axis = chart.querySelector('.depth-axis');
    for (let i = 0; i <= 4; i++) {
      const tick = document.createElement('span');
      tick.style.left = i * 25 + '%';
      tick.textContent = String(i * step);
      axis.append(tick);
    }
    const filters = chart.querySelector('.depth-scopes');
    for (const opt of scope.options) {
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.scope = opt.value;
      button.textContent = opt.textContent;
      button.addEventListener('click', () => {
        if (scope.value === opt.value) return;
        scope.value = opt.value;
        scope.dispatchEvent(new Event('change', {bubbles: true}));
      });
      filters.append(button);
    }
    const rows = chart.querySelector('.depth-rows');
    const range = chart.querySelector('.depth-range');
    let current, pinned = labels.indexOf('GOLD-SLAM');
    let plotInView = false;
    let growing = [];
    function growBars() {
      for (const animation of growing) animation.cancel();
      growing = [];
      if (!plotInView || reduced.matches) return;
      for (const [i, row] of [...rows.children].entries()) {
        const fill = row.querySelector('.depth-rail i');
        growing.push(fill.animate(
          [{transform: 'scaleX(0)'}, {transform: 'scaleX(' + row.style.getPropertyValue('--fraction') + ')'}],
          {duration: 540, delay: i * 32, easing: 'cubic-bezier(.22,.72,.23,1)', fill: 'backwards'}
        ));
      }
    }
    function showRange(index) {
      const method = current.methods[index];
      if (!method.min) { range.textContent = ''; return; }
      const label = document.createElement('b');
      label.textContent = method.name;
      const seq = rec => (scope.value ? '' : rec.group + ' / ') + rec.sequence + ' (' + (rec.depths[index] / 1000).toFixed(3) + ' m)';
      range.replaceChildren(label, '  ·  Lowest error on ' + seq(method.min) + '  ·  Highest error on ' + seq(method.max));
    }
    const buttons = labels.map((name, i) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'depth-row' + (name === 'GOLD-SLAM' ? ' depth-ours' : '');
      button.dataset.method = name;
      const label = document.createElement('span');
      label.className = 'depth-name';
      label.textContent = name;
      const rail = document.createElement('span');
      rail.className = 'depth-rail';
      rail.setAttribute('aria-hidden', 'true');
      rail.append(document.createElement('i'));
      const value = document.createElement('span');
      value.className = 'depth-value';
      button.append(label, rail, value);
      button.addEventListener('pointerenter', event => { if (event.pointerType !== 'touch') showRange(i); });
      button.addEventListener('focus', () => showRange(i));
      button.addEventListener('blur', () => showRange(pinned));
      button.addEventListener('click', () => {
        pinned = i;
        buttons.forEach((row, j) => row.setAttribute('aria-pressed', String(j === i)));
        showRange(i);
      });
      return button;
    });
    rows.addEventListener('pointerleave', () => {
      const focused = buttons.indexOf(document.activeElement);
      showRange(focused < 0 ? pinned : focused);
    });
    function draw() {
      current = scopes.get(scope.value);
      for (const button of filters.children) button.setAttribute('aria-pressed', String(button.dataset.scope === scope.value));
      for (const method of [...current.methods].sort((a, b) => a.mean - b.mean)) {
        const row = buttons[method.i];
        const valid = Number.isFinite(method.mean);
        row.querySelector('.depth-value').textContent = valid ? method.mean.toFixed(3) : '—';
        row.setAttribute('aria-label', method.name + (valid ? ', mean Depth-L1 ' + method.mean.toFixed(3) + ' meters. Show sequence range.' : ', no matched sequences.'));
        row.setAttribute('aria-pressed', String(method.i === pinned));
        row.style.setProperty('--fraction', valid ? method.mean / (4 * step) : 0);
        rows.append(row);
      }
      showRange(pinned);
      growBars();
    }
    scope.addEventListener('change', draw);
    draw();
    chart.hidden = false;
    new IntersectionObserver(([entry]) => {
      plotInView = entry.isIntersecting;
      growBars();
    }, {rootMargin:'16px 0px'}).observe(rows);
    reduced.addEventListener('change', growBars);
  }

  setupField();
  setupPipeline();
  setupDepthChart();
})();
