// The exports contain independent, full-size WebP frames. Read a second at a
// time so visitors can play and pause an actual animation without a full download.
export class WebpPlayer {
  constructor(scene, mobile, firstFrame, paint, onError) {
    this.url = mobile ? scene.mobile_image : scene.image;
    this.indexUrl = scene.frame_index;
    this.variant = mobile ? 'mobile' : 'desktop';
    this.count = scene.frames;
    this.fps = scene.fps;
    this.nextFrame = firstFrame;
    this.paint = paint;
    this.onError = onError;
    this.controller = new AbortController();
    this.blocks = new Map();
    this.frames = new Map();
    this.playing = false;
  }

  async readBlock(group) {
    const offsets = this.offsets;
    const first = group * this.fps;
    const start = offsets[first];
    const end = offsets[Math.min(first + this.fps, this.count)];
    if (this.firstResponse) await this.firstResponse;
    if (this.fullFile) return this.fullFile.slice(start, end);
    const request = this.fetchRange(start, end);
    // A host may return the entire file for a range. Discover that once,
    // before fetching another group in parallel (e.g. across a loop boundary).
    if (!this.firstResponse) this.firstResponse = request.then(() => {}, () => {});
    return request;
  }

  async fetchRange(start, end) {
    const response = await fetch(this.url, {
      headers: {Range: 'bytes=' + start + '-' + (end - 1)}, signal: this.controller.signal
    });
    if (!response.ok) throw new Error('Animation unavailable');
    const blob = await response.blob();
    if (response.status === 200 && blob.size === this.offsets[this.count]) {
      this.fullFile = blob;
      return blob.slice(start, end);
    }
    if (response.status !== 206 || blob.size !== end - start) throw new Error('Incomplete animation');
    return blob;
  }

  block(group) {
    if (!this.blocks.has(group)) this.blocks.set(group, this.readBlock(group));
    return this.blocks.get(group);
  }

  async decode(index) {
    if (!this.indexRequest) {
      this.indexRequest = fetch(this.indexUrl, {signal: this.controller.signal, cache: 'no-cache'}).then(async response => {
        if (!response.ok) throw new Error('Frame index unavailable');
        this.offsets = (await response.json())[this.variant];
        if (this.offsets.length !== this.count + 1) throw new Error('Invalid frame index');
      });
    }
    await this.indexRequest;
    const group = Math.floor(index / this.fps);
    const block = await this.block(group);
    // ANMF has an 8-byte chunk header followed by a 16-byte frame header.
    const origin = this.offsets[group * this.fps];
    const body = block.slice(this.offsets[index] + 24 - origin, this.offsets[index + 1] - origin);
    const header = Uint8Array.of(82,73,70,70,0,0,0,0,87,69,66,80);
    new DataView(header.buffer).setUint32(4, body.size + 4, true);
    const still = new Blob([header, body], {type: 'image/webp'});
    if (typeof createImageBitmap === 'function') return createImageBitmap(still);
    const img = new Image();
    const url = URL.createObjectURL(still);
    try { img.src = url; await img.decode(); return img; }
    finally { URL.revokeObjectURL(url); }
  }

  prepare(index) {
    if (this.frames.has(index)) return;
    this.frames.set(index, null);
    this.decode(index).then(image => {
      if (this.controller.signal.aborted) image.close?.();
      else this.frames.set(index, image);
    }).catch(() => {
      if (this.controller.signal.aborted) return;
      this.close();
      this.onError();
    });
  }

  tick = now => {
    if (!this.playing) return;
    const next = this.nextFrame;
    for (let ahead = 0; ahead < 8; ahead++) this.prepare((next + ahead) % this.count);
    const image = this.frames.get(next);
    if (image && now + .5 >= this.due) {
      this.paint(image, next);
      this.frames.delete(next);
      image.close?.();
      this.nextFrame = (next + 1) % this.count;
      const group = Math.floor(this.nextFrame / this.fps);
      const nextGroup = (group + 1) % Math.ceil(this.count / this.fps);
      for (const key of this.blocks.keys()) {
        if (key !== group && key !== nextGroup) this.blocks.delete(key);
      }
      // Start the next network request well before the current second runs out.
      if (this.nextFrame % this.fps === 4) this.block(nextGroup).catch(() => {});
      const period = 1000 / this.fps;
      this.due = now - this.due >= period ? now + period : this.due + period;
    }
    this.request = requestAnimationFrame(this.tick);
  };

  async restore(frame) {
    try {
      const image = await this.decode(frame);
      if (!this.playing && !this.controller.signal.aborted) this.paint(image, frame);
      image.close?.();
    } catch {
      // The poster stays visible. Starting playback will retry through the normal error path.
    }
  }

  start() {
    if (this.playing || this.controller.signal.aborted) return;
    this.playing = true;
    this.due = performance.now();
    this.request = requestAnimationFrame(this.tick);
  }

  pause() {
    this.playing = false;
    cancelAnimationFrame(this.request);
  }

  close() {
    this.pause();
    this.controller.abort();
    for (const image of this.frames.values()) image?.close?.();
    this.frames.clear();
    this.blocks.clear();
    this.fullFile = null;
  }
}
