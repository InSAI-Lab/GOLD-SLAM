import {drawDensePoints} from './map-points.js?v=interaction-lod-1';

const axes = ['X','Y','Z'];
const cropDefaults = {minX:null,maxX:null,minY:null,maxY:null,minZ:null,maxZ:null};
const defaultAppearance = Object.freeze({pointSize:0.9, brightness:1, projection:'perspective', background:'light', maxDistance:null, ...cropDefaults});
// The first editor saved only the camera. Match its baked poster when loading those views.
const cameraOnlyAppearance = {...defaultAppearance, pointSize:1.2, projection:'orthographic'};
const backgrounds = {light:0xfff4f9f8, dark:0xff212a24};
const observers = new WeakMap();
function updateVisibility(entries) {
  for (const entry of entries) {
    const view = observers.get(entry.target);
    if (!view) continue;
    view.visible = entry.isIntersecting;
    clearTimeout(view.releaseTimer);
    clearTimeout(view.warmTimer);
    if (view.visible && view.previewURL && !view.engaged) {
      // Prepare just the interactive sample on approach. Full resolution waits for input.
      if (!navigator.connection?.saveData) view.warmTimer = setTimeout(() => view.preparePreview(), 100);
    } else if (view.visible) view.load();
    else if (!view.keepLoaded) {
      view.releaseTimer = setTimeout(() => {
        // A card can move into the open dialog before its visibility update arrives.
        if (!view.visible && expanded?.view !== view) view.release();
      }, 2500);
    }
  }
}
const visibility = new IntersectionObserver(updateVisibility, {rootMargin: '180px 0px'});
const catalogueVisibility = new IntersectionObserver(updateVisibility, {rootMargin:'400px 0px'});
const resize = new ResizeObserver(entries => {
  for (const entry of entries) observers.get(entry.target)?.redraw();
});
const dialog = document.getElementById('expanded-map');
let expanded = null;

dialog?.querySelector('[data-close-map]').addEventListener('click', () => dialog.close());
dialog?.addEventListener('close', () => {
  if (!expanded) return;
  const {view, slot} = expanded;
  slot.replaceWith(view.stage);
  expanded = null;
  view.expandButton.focus({preventScroll:true});
  view.redraw();
});

function button(text, title) {
  const el = document.createElement('button');
  el.type = 'button'; el.textContent = text; el.title = title; el.setAttribute('aria-label', title);
  return el;
}

export async function loadMapCatalogue(base) {
  const [catalogue, views] = await Promise.all([
    fetch(new URL('sequences.json', base), {cache:'no-cache'}),
    fetch(new URL('whole/map-views.json', base), {cache:'no-cache'})
  ]);
  if (!catalogue.ok || (!views.ok && views.status !== 404)) throw new Error('Map catalogue unavailable');
  const {sequences} = await catalogue.json();
  return {sequences, presets: views.ok ? await views.json() : {}};
}

function unpack(buffer, meta) {
  const n = meta.points;
  const poseOffset = Math.ceil(n * 9 / 4) * 4;
  if (buffer.byteLength !== poseOffset + meta.poses * 12) throw new Error('Incomplete map file');
  const packed = new Uint16Array(buffer, 0, n * 3);
  const bytes = new Uint8Array(buffer, n * 6, n * 3);
  const path = new Float32Array(buffer, poseOffset, meta.poses * 3);
  const xyz = new Float32Array(n * 3);
  const colors = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const j = 3 * i;
    for (let k = 0; k < 3; k++) xyz[j+k] = packed[j+k] * meta.step[k] + meta.lower[k] - meta.home.center[k];
    let r = bytes[j], g = bytes[j+1], b = bytes[j+2];
    if (meta.shadow_curve) {
      const y = (54*r + 183*g + 19*b + 128) >> 8;
      const gain = y ? Math.min(meta.shadow_curve[y]/y, 255/Math.max(r,g,b)) : 1;
      r = Math.round(r*gain); g = Math.round(g*gain); b = Math.round(b*gain);
    }
    colors[i] = (255 << 24) | (b << 16) | (g << 8) | r;
  }
  for (let j = 0; j < path.length; j++) path[j] -= meta.home.center[j % 3];
  return {xyz, colors, path, words:packed};
}

function denseCloud(buffer, meta, points = meta.detail.points) {
  const bytes = points * 12;
  if (buffer.byteLength !== bytes + meta.poses * 12) throw new Error('Incomplete detail map');
  const path = new Float32Array(buffer, bytes);
  for (let i = 0; i < path.length; i++) path[i] -= meta.home.center[i % 3];
  return {packed:new Uint8Array(buffer, 0, bytes), words:new Uint16Array(buffer, 0, bytes/2), path};
}

function decodeForSoftware(data, grid) {
  const {words} = data;
  const count = data.packed.length/12;
  const xyz = new Float32Array(count*3), colors = new Uint32Array(count);
  for (let i=0; i<count; i++) {
    const start = 6*i, color = 12*i+8;
    for (let k=0; k<3; k++) xyz[3*i+k] = words[start+k]*grid.step[k]+grid.origin[k];
    colors[i] = 0xff000000 | data.packed[color+2]<<16 | data.packed[color+1]<<8 | data.packed[color];
  }
  Object.assign(data, {xyz, colors});
}

function adjustBrightness(colors, gain) {
  if (gain === 1) return colors;
  // Use the same gain for all channels, with a shoulder that preserves bright surfaces.
  const factors = Float32Array.from({length:256}, (_, peak) => gain / (1 + (gain - 1) * peak / 255));
  return colors.map(color => {
    const r = color & 255, g = (color >>> 8) & 255, b = (color >>> 16) & 255;
    const factor = factors[Math.max(r, g, b)];
    return 0xff000000 | Math.round(b * factor) << 16 | Math.round(g * factor) << 8 | Math.round(r * factor);
  });
}

// Cache coverage for a circular dot at four subpixel positions. Dragging then
// needs only a depth test and a small, precomputed footprint for each center.
function dotKernels(diameter, width) {
  const radius = diameter / 2, reach = Math.ceil(radius + 1);
  return Array.from({length:4}, (_, quadrant) => {
    const offsets = [], columns = [], weights = [];
    const x0 = (quadrant & 1) / 2 + .25, y0 = (quadrant >> 1) / 2 + .25;
    for (let dy = -reach; dy <= reach; dy++) {
      for (let dx = -reach; dx <= reach; dx++) {
        const distance = Math.hypot(dx + .5 - x0, dy + .5 - y0);
        const weight = Math.round(256 * Math.min(1, Math.max(0, radius + .5 - distance)));
        if (weight) { offsets.push(dy * width + dx); columns.push(dx); weights.push(weight); }
      }
    }
    return {offsets:Int32Array.from(offsets), columns:Int16Array.from(columns), weights:Uint16Array.from(weights)};
  });
}

function projectScale(scale, near, inverseDistance) {
  const w = 1 - near * inverseDistance;
  return w > .04 ? scale / w : 0;
}

export class SequenceMap {
  constructor(name, meta, file, preset = null, {keepLoaded=false, previewURL=null} = {}) {
    this.name = name; this.meta = meta; this.file = file;
    this.keepLoaded = keepLoaded;
    this.previewURL = previewURL;
    this.visibilityObserver = previewURL ? catalogueVisibility : visibility;
    const origin = meta.lower.map((v,i) => v - meta.home.center[i]);
    const extent = Math.hypot(...origin.map((v,i) => Math.max(Math.abs(v), Math.abs(v + 65535*meta.step[i])))) + 1;
    this.grid = {origin, step:meta.step, extent};
    this.originalView = {camera:{yaw:meta.home.yaw, pitch:meta.home.pitch, zoom:1, panX:0, panY:0}, appearance:defaultAppearance};
    this.setInitialView(preset);
    this.visible = false; this.pointers = new Map();
    this.stage = document.createElement('div');
    this.stage.className = 'map-viewer'; this.stage.dataset.map = name;
    const poster = document.createElement('img');
    poster.src = file(preset?.poster || meta.detail?.poster || 'map.webp'); poster.alt = 'Initial view of the ' + name + ' reconstruction'; poster.loading = 'lazy';
    poster.width = 640; poster.height = 320;
    this.canvas = document.createElement('canvas'); this.canvas.tabIndex = 0;
    this.canvas.setAttribute('aria-label', name + ' interactive 3D point cloud');
    this.canvas.setAttribute('aria-describedby', 'map-instructions');
    this.ctx = this.canvas.getContext('2d', {alpha:false});
    this.tools = document.createElement('div'); this.tools.className = 'map-tools';
    const resetButton = button('↺', 'Reset ' + name + ' map view');
    resetButton.addEventListener('click', () => this.reset(true));
    this.expandButton = button('⛶', 'Expand ' + name + ' map');
    this.expandButton.dataset.expand = '';
    this.expandButton.addEventListener('click', () => this.expand());
    this.tools.append(resetButton);
    if (dialog) this.tools.append(this.expandButton);
    this.retry = button('Retry map', 'Retry loading the ' + name + ' map'); this.retry.className = 'retry-map'; this.retry.hidden = true;
    this.retry.addEventListener('click', () => this.activate());
    this.stage.append(poster, this.canvas, this.tools, this.retry);
    observers.set(this.stage, this); this.visibilityObserver.observe(this.stage); resize.observe(this.stage);
    this.reset();
    this.bindInput();
  }

  reset(fromInput = false) {
    if (fromInput) this.activate();
    this.setView(this.initialView);
    if (fromInput) this.userInteracted();
  }

  setInitialView(preset) {
    this.initialView = preset
      ? {camera:preset.camera || this.originalView.camera, appearance:{...cameraOnlyAppearance, ...preset.appearance}}
      : this.originalView;
  }

  getView() {
    return {camera:this.getCamera(), appearance:{...this.appearance}};
  }

  setView({camera, appearance}) {
    this.appearance = {...defaultAppearance, ...appearance};
    this.updateClip();
    this.setCamera(camera);
  }

  setAppearance(changes) {
    Object.assign(this.appearance, changes);
    if (Object.keys(changes).some(key => key === 'maxDistance' || Object.hasOwn(cropDefaults, key))) this.updateClip();
    this.cameraChanged();
  }

  updateClip() {
    // Compare the original quantized coordinates before applying any camera transform.
    // Integer cutoffs give the GPU, the software renderer and the count identical edges.
    this.clipMin = []; this.clipMax = [];
    axes.forEach((axis, i) => {
      const min = this.appearance['min'+axis], max = this.appearance['max'+axis];
      const origin = this.meta.lower[i], step = this.meta.step[i];
      this.clipMin[i] = min == null ? 0 : Math.min(65536, Math.max(0, Math.ceil((min-origin)/step)));
      this.clipMax[i] = max == null ? 65535 : Math.max(-1, Math.min(65535, Math.floor((max-origin)/step)));
    });
    this.hasAxisCrop = Object.keys(cropDefaults).some(key => this.appearance[key] != null);
    this.pointFilter = null;
  }

  getPointFilter() {
    if (this.pointFilter) return this.pointFilter;
    const {words, packed} = this.data;
    const stride = packed ? 6 : 3, total = words.length/stride;
    const maxDm = packed && this.appearance.maxDistance != null ? this.appearance.maxDistance*10 : null;
    if (!this.hasAxisCrop && maxDm == null) return this.pointFilter = {count:total, mask:null};
    const [x0,y0,z0] = this.clipMin, [x1,y1,z1] = this.clipMax;
    const mask = new Uint8Array(total);
    let count = 0;
    for (let i=0, j=0; i<total; i++, j+=stride) {
      if (words[j]<x0 || words[j]>x1 || words[j+1]<y0 || words[j+1]>y1 || words[j+2]<z0 || words[j+2]>z1) continue;
      if (maxDm != null && words[j+3]>maxDm) continue;
      mask[i] = 1;
      count++;
    }
    return this.pointFilter = {count, mask};
  }

  retainedPointCount() {
    const limit = this.appearance.maxDistance, detail = this.meta.detail;
    if (!this.hasAxisCrop) {
      if (limit == null) return detail?.points || this.meta.points;
      if (detail?.withinMeters) return detail.withinMeters[Math.min(limit, detail.withinMeters.length-1)];
    }
    return this.data ? this.getPointFilter().count : null;
  }

  getCamera() {
    return {yaw:Math.atan2(Math.sin(this.yaw), Math.cos(this.yaw)), pitch:this.pitch, zoom:this.zoom, panX:this.panX, panY:this.panY};
  }

  setCamera({yaw, pitch, zoom, panX, panY}) {
    this.yaw=yaw; this.pitch=pitch; this.zoom=zoom; this.panX=panX; this.panY=panY;
    this.cameraChanged();
  }

  cameraChanged() {
    this.redraw();
    this.stage.dispatchEvent(new Event('camerachange'));
  }

  release() {
    clearTimeout(this.warmTimer);
    this.controller?.abort();
    this.previewController?.abort();
    this.previewTask = this.previewController = this.pendingDetail = null;
    this.engaged = this.fullDetail = false;
    this.retry.hidden = true;
    delete this.stage.dataset.loading;
    this.data = this.frame = this.pixels = this.depth = this.displayColors = this.pointFilter = null;
    this.lastBrightness = undefined;
    delete this.stage.dataset.ready;
  }

  destroy() {
    this.visibilityObserver.unobserve(this.stage); resize.unobserve(this.stage); observers.delete(this.stage);
    this.visible = false;
    clearTimeout(this.releaseTimer); clearTimeout(this.settleTimer); this.release();
    this.stage.remove();
  }

  activate() {
    this.engaged = true;
    this.load();
  }

  useCloudPoster() {
    this.previewPoster = true;
    if (this.visible && this.previewURL) {
      this.preparePreview();
      this.redraw();
    }
  }

  setCloud(data, fullDetail) {
    this.data = data;
    this.fullDetail = fullDetail;
    this.pointFilter = this.displayColors = null;
    this.lastBrightness = undefined;
    this.redraw();
  }

  preparePreview() {
    if (!this.previewURL || this.data || this.previewTask || !this.ctx) return this.previewTask;
    const controller = new AbortController();
    this.previewController = controller;
    this.previewTask = (async () => {
      try {
        const response = await fetch(this.previewURL, {signal:controller.signal});
        if (!response.ok) return;
        const buffer = await response.arrayBuffer();
        if (controller.signal.aborted) return;
        const points = buffer.byteLength / 12 - this.meta.poses;
        if (points > 0 && points <= this.meta.detail.points && Number.isInteger(points)) {
          this.setCloud(denseCloud(buffer, this.meta, points), false);
        }
      } catch {
        // A missing preview or an interrupted prefetch still allows the full cloud to load.
      } finally {
        if (this.previewController === controller) this.previewTask = this.previewController = null;
      }
    })();
    return this.previewTask;
  }

  async load() {
    if (this.previewURL && !this.engaged) return;
    if (this.fullDetail || this.pendingDetail || (!this.previewURL && this.data)) { this.redraw(); return; }
    if (this.loading || !this.ctx) return;
    this.loading = true; this.retry.hidden = true;
    const controller = this.controller = new AbortController();
    if (this.previewURL && !this.data) this.stage.dataset.loading = 'true';
    try {
      if (this.previewURL) {
        await this.preparePreview();
        if (controller.signal.aborted) return;
        if (this.data) this.redraw();
      }
      const res = await fetch(this.file(this.meta.detail?.file || 'map.bin'), {signal:controller.signal});
      if (!res.ok) throw new Error('Map unavailable');
      const buffer = await res.arrayBuffer();
      if (controller.signal.aborted) return;
      const data = this.meta.detail ? denseCloud(buffer, this.meta) : unpack(buffer, this.meta);
      if (this.previewURL && this.moving && this.data) this.pendingDetail = data;
      else this.setCloud(data, true);
    } catch {
      if (!controller.signal.aborted) this.retry.hidden = false;
    } finally {
      this.loading = false;
      delete this.stage.dataset.loading;
      if (controller.signal.aborted && this.visible && (!this.previewURL || this.engaged)) this.load();
    }
  }

  expand() {
    if (!dialog || expanded) return;
    const slot = document.createComment('map');
    this.stage.before(slot);
    expanded = {view:this, slot};
    dialog.querySelector('.map-dialog-title').textContent = 'WHOLE · ' + this.name;
    dialog.append(this.stage); dialog.showModal();
    this.canvas.focus({preventScroll:true}); this.activate();
  }

  zoomBy(factor) {
    this.zoom = Math.min(36, Math.max(.12, this.zoom * factor));
  }

  userInteracted() {
    if (this.previewURL && !this.engaged) this.activate();
    if (this.hasInteracted) return;
    this.hasInteracted = true;
    this.stage.dispatchEvent(new Event('mapinteraction'));
  }

  bindInput() {
    const canvas = this.canvas;
    if (this.previewURL) {
      this.stage.addEventListener('pointerenter', () => this.preparePreview());
      canvas.addEventListener('focus', () => this.activate());
    }
    canvas.addEventListener('pointerdown', e => {
      if (e.pointerType === 'mouse' && ![0,1,2].includes(e.button)) return;
      canvas.focus({preventScroll:true}); this.activate();
      this.pointers.set(e.pointerId, {x:e.clientX,y:e.clientY,startX:e.clientX,startY:e.clientY,pan:e.shiftKey || e.button!==0});
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener('pointermove', e => {
      const prev = this.pointers.get(e.pointerId);
      if (!prev) return;
      const dx = e.clientX-prev.x, dy = e.clientY-prev.y;
      const second = [...this.pointers.entries()].find(([id]) => id!==e.pointerId)?.[1];
      const rect = canvas.getBoundingClientRect();
      if (second) {
        const oldDistance = Math.hypot(second.x-prev.x, second.y-prev.y);
        const newDistance = Math.hypot(second.x-e.clientX, second.y-e.clientY);
        if (oldDistance>2 && newDistance>2) this.zoomBy(newDistance/oldDistance);
        this.panX += dx / (2*rect.width); this.panY += dy / (2*rect.height);
      } else if (prev.pan || e.shiftKey) {
        this.panX += dx / rect.width; this.panY += dy / rect.height;
      } else {
        this.yaw -= dx*.009;
        this.pitch = Math.max(-1.54, Math.min(1.54, this.pitch + dy*.009));
      }
      prev.x = e.clientX; prev.y = e.clientY; this.navigating(); this.cameraChanged();
      if (!this.hasDragged && Math.hypot(e.clientX-prev.startX, e.clientY-prev.startY) >= 6) {
        this.hasDragged = true;
        this.stage.dispatchEvent(new Event('mapdrag'));
        this.userInteracted();
      }
    });
    for (const type of ['pointerup','pointercancel','lostpointercapture']) {
      canvas.addEventListener(type, e => this.pointers.delete(e.pointerId));
    }
    canvas.addEventListener('contextmenu', e => e.preventDefault());
    canvas.addEventListener('wheel', e => {
      if (document.activeElement!==canvas && !e.ctrlKey) return;
      e.preventDefault();
      const units = e.deltaMode===1 ? 16 : e.deltaMode===2 ? canvas.clientHeight : 1;
      this.zoomBy(Math.exp(-Math.max(-350,Math.min(350,e.deltaY*units))*.002)); this.navigating(); this.cameraChanged();
      if (e.deltaY) this.userInteracted();
    }, {passive:false});
    canvas.addEventListener('dblclick', () => this.reset(true));
    canvas.addEventListener('keydown', e => {
      const arrows = {ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]};
      if (e.key in arrows) {
        const [x,y] = arrows[e.key];
        if (e.shiftKey) { this.panX += x*.06; this.panY += y*.06; }
        else { this.yaw += x*.12; this.pitch = Math.max(-1.54,Math.min(1.54,this.pitch-y*.12)); }
      } else if (['+','='].includes(e.key)) this.zoomBy(1.2);
      else if (e.key==='-') this.zoomBy(1/1.2);
      else if (e.key==='Home') this.reset();
      else return;
      e.preventDefault(); this.cameraChanged(); this.userInteracted();
    });
  }

  navigating() {
    this.moving = true;
    clearTimeout(this.settleTimer);
    this.settleTimer = setTimeout(() => {
      this.moving = false;
      if (this.pendingDetail) {
        this.setCloud(this.pendingDetail, true);
        this.pendingDetail = null;
      } else if (this.interactionFrame || this.softwarePreview) this.redraw();
    }, this.previewURL ? 150 : 110);
  }

  redraw() {
    if (!this.data || this.pending || (this.previewURL && !this.engaged && !this.previewPoster) || (!this.visible && !this.keepLoaded && expanded?.view!==this)) return;
    this.pending = true;
    requestAnimationFrame(() => { this.pending = false; this.paint(); });
  }

  drawSoftware(params, forceFull) {
    const {width:w,height:h,diameter,background,scale,inverseDistance,rotation:[a,b,e,f]} = params;
    const cx=w*(.5+this.panX), cy=h*(.5+this.panY);
    if (!this.frame || this.frame.width!==w || this.frame.height!==h) {
      this.frame=this.ctx.createImageData(w,h); this.pixels=new Uint32Array(this.frame.data.buffer); this.depth=new Float32Array(w*h);
    }
    this.pixels.fill(background); this.depth.fill(-Infinity);
    if (!this.data.xyz) decodeForSoftware(this.data, this.grid);
    const {xyz} = this.data;
    const {brightness} = this.appearance;
    if (this.lastBrightness !== brightness) {
      this.displayColors = adjustBrightness(this.data.colors, brightness);
      this.lastBrightness = brightness;
    }
    const colors = this.displayColors;
    this.softwarePreview = Boolean(this.moving && !forceFull && this.data.packed);
    if (this.lastDiameter !== diameter || this.kernelWidth !== w) {
      this.kernels = dotKernels(diameter, w);
      this.lastDiameter = diameter; this.kernelWidth = w;
    }
    const margin = Math.ceil(diameter / 2 + 1);
    const pixels=this.pixels, depth=this.depth;
    const stride = this.softwarePreview ? Math.max(1, Math.ceil(colors.length / params.softwareBudget)) : 1;
    const {mask} = this.getPointFilter();
    for (let i=0, j=0; i<colors.length; i+=stride,j+=3*stride) {
      if (mask && !mask[i]) continue;
      const x=xyz[j], y=xyz[j+1], z=xyz[j+2], side=-b*x+a*y;
      const near=-f*side+e*z, factor=projectScale(scale, near, inverseDistance);
      if (!factor) continue;
      const sx=cx+(a*x+b*y)*factor, sy=cy-(e*side+f*z)*factor;
      if (sx < 0 || sy < 0 || sx >= w || sy >= h) continue;
      const col = Math.floor(sx), row = Math.floor(sy), center = row*w+col;
      const kernel = this.kernels[(sx-col >= .5 ? 1 : 0) + (sy-row >= .5 ? 2 : 0)];
      const edge = col < margin || col >= w-margin || row < margin || row >= h-margin;
      const color = colors[i];
      for (let k=0; k<kernel.offsets.length; k++) {
        const index = center + kernel.offsets[k];
        if (edge && (col+kernel.columns[k]<0 || col+kernel.columns[k]>=w || index<0 || index>=pixels.length)) continue;
        if (near <= depth[index]) continue;
        depth[index] = near;
        const alpha = kernel.weights[k];
        if (alpha === 256) { pixels[index] = color; continue; }
        const under = pixels[index], other = 256-alpha;
        const rb = (((color & 0xff00ff)*alpha + (under & 0xff00ff)*other) >>> 8) & 0xff00ff;
        const g = (((color & 0xff00)*alpha + (under & 0xff00)*other) >>> 8) & 0xff00;
        pixels[index] = 0xff000000 | rb | g;
      }
    }
    this.ctx.putImageData(this.frame,0,0);
  }

  paint(forceFull = false) {
    const c = this.canvas, rect = c.getBoundingClientRect();
    if (!this.data || rect.width<2 || rect.height<2) return;
    // At rest, match the raster used by the saved poster and view editor.
    const isExpanded = expanded?.view === this;
    const density = Math.min(window.devicePixelRatio || 1, 1500 / Math.max(rect.width, rect.height));
    const stillWidth = isExpanded ? Math.round(rect.width*density) : 1280;
    const stillHeight = isExpanded ? Math.round(rect.height*density) : 640;
    this.interactionFrame = Boolean(this.previewURL && this.moving && !forceFull);
    // Keep the orbit, projected dot size and clipping identical at the smaller working resolution.
    const motionScale = this.interactionFrame
      ? Math.min(1, rect.width / stillWidth, 900 / stillWidth, 650 / stillHeight) : 1;
    const w = Math.max(1, Math.round(stillWidth * motionScale)), h = Math.max(1, Math.round(stillHeight * motionScale));
    if (c.width!==w || c.height!==h) { c.width=w; c.height=h; }
    const {pointSize, projection, background} = this.appearance;
    const a=Math.cos(this.yaw), b=Math.sin(this.yaw), e=Math.sin(this.pitch), f=Math.cos(this.pitch);
    const baseScale=Math.min(w/this.meta.home.span[0], h/this.meta.home.span[1]);
    const scale=baseScale*this.zoom;
    // Both projections have the same framing at the orbit center.
    const inverseDistance = projection === 'perspective' ? 2 * Math.tan(Math.PI / 8) * baseScale / h : 0;
    const cx=w*(.5+this.panX), cy=h*(.5+this.panY);
    const referenceScale = Math.min(w/640, h/320);
    const params = {width:w,height:h,scale,panX:this.panX,panY:this.panY,rotation:[a,b,e,f],inverseDistance,
      diameter:pointSize*referenceScale,background:backgrounds[background],appearance:this.appearance,
      clipMin:this.clipMin,clipMax:this.clipMax,
      softwareBudget:this.interactionFrame ? Math.max(48000, Math.min(96000, w*h*.48)) : 150000,
      pointBudget:this.interactionFrame ? Math.max(100000, Math.min(300000, w*h*1.4)) : Infinity};
    const accelerated = this.data.packed && drawDensePoints(this.ctx, this.data, this.grid, params);
    if (!accelerated) this.drawSoftware(params, forceFull);
    const renderer = accelerated ? 'webgl' : 'canvas';
    if (this.stage.dataset.renderer !== renderer) this.stage.dataset.renderer = renderer;
    const path=this.data.path, ctx=this.ctx, track=new Path2D();
    let first, last, connected=false;
    for (let j=0;j<path.length;j+=3) {
      const x=path[j],y=path[j+1],z=path[j+2],side=-b*x+a*y;
      const factor=projectScale(scale, -f*side+e*z, inverseDistance);
      if (!factor) { connected=false; continue; }
      const px=cx+(a*x+b*y)*factor, py=cy-(e*side+f*z)*factor;
      if (connected) track.lineTo(px,py); else track.moveTo(px,py);
      connected=true;
      if (!j) first=[px,py];
      if (j===path.length-3) last=[px,py];
    }
    const markerScale = referenceScale * 1.18;
    ctx.lineJoin='round'; ctx.lineCap='round';
    ctx.lineWidth=3.4*markerScale; ctx.strokeStyle='#15565e'; ctx.stroke(track);
    ctx.lineWidth=1.9*markerScale; ctx.strokeStyle='#20e1e7'; ctx.stroke(track);
    if (first) {
      ctx.beginPath(); ctx.arc(...first,6*markerScale,0,Math.PI*2);
      ctx.fillStyle='#fafbf8';ctx.fill();ctx.strokeStyle='#087766';ctx.lineWidth=2.4*markerScale;ctx.stroke();
    }
    if (last) {
      const [px,py]=last, radius=4.1*markerScale;
      ctx.beginPath();ctx.moveTo(px,py-radius);ctx.lineTo(px+radius,py);ctx.lineTo(px,py+radius);ctx.lineTo(px-radius,py);ctx.closePath();
      ctx.fillStyle='#ee7330';ctx.fill();ctx.lineWidth=1.3*markerScale;ctx.strokeStyle='#703514';ctx.stroke();
    }
    if (!this.stage.dataset.ready) {
      delete this.stage.dataset.loading;
      this.stage.dataset.rendered='true';
      this.stage.dataset.ready='true';
      this.stage.dispatchEvent(new Event('mapready'));
    }
  }
}
