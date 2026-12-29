// All catalogue cards share one WebGL surface. Only the currently drawn cloud
// occupies a GPU vertex buffer; the completed image is copied to its own card.
let renderer;

const vertexShader = `
  precision highp float;
  attribute vec3 position;
  attribute float distanceDm;
  attribute vec3 color;
  uniform vec3 origin, stepSize, clipMin, clipMax;
  uniform vec4 rotation;
  uniform vec2 frame;
  uniform vec2 pan;
  uniform float inverseDistance, depthExtent, brightness, limitDm;
  uniform mediump float diameter;
  varying mediump vec3 rgb;
  varying mediump float spriteSize;
  void main() {
    vec3 p = origin + position * stepSize;
    float side = dot(p.xy, vec2(-rotation.y, rotation.x));
    float near = -rotation.w * side + rotation.z * p.z;
    float w = 1.0 - near * inverseDistance;
    vec2 screen = vec2(dot(p.xy, rotation.xy), rotation.z * side + rotation.w * p.z);
    gl_Position = vec4(screen * frame + pan * w, -near / depthExtent * w, w);
    if (w <= 0.04 || distanceDm > limitDm || any(lessThan(position,clipMin)) || any(greaterThan(position,clipMax))) {
      gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    }
    gl_PointSize = max(1.0, diameter + 1.0);
    spriteSize = gl_PointSize;
    rgb = color * (brightness / (1.0 + (brightness - 1.0) * max(max(color.r, color.g),color.b)));
  }`;

const fragmentShader = `
  precision mediump float;
  uniform float diameter;
  varying vec3 rgb;
  varying float spriteSize;
  void main() {
    float radius = length(gl_PointCoord - 0.5) * spriteSize;
    float coverage = clamp(diameter * 0.5 + 0.5 - radius, 0.0, 1.0);
    if (coverage <= 0.0) discard;
    gl_FragColor = vec4(rgb, coverage);
  }`;

function createRenderer() {
  const surface = document.createElement('canvas');
  const gl = surface.getContext('webgl', {alpha:false, antialias:true, depth:true, powerPreference:'default'});
  if (!gl) return null;
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER,vertexShader], [gl.FRAGMENT_SHADER,fragmentShader]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source); gl.compileShader(shader);
    gl.attachShader(program, shader); gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
  gl.useProgram(program);
  const uniforms = {};
  for (const name of ['origin','stepSize','clipMin','clipMax','rotation','frame','pan','inverseDistance','depthExtent','diameter','brightness','limitDm']) {
    uniforms[name] = gl.getUniformLocation(program, name);
  }
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  for (const [name, count, type, normalized, offset] of [
    ['position',3,gl.UNSIGNED_SHORT,false,0], ['distanceDm',1,gl.UNSIGNED_SHORT,false,6], ['color',3,gl.UNSIGNED_BYTE,true,8]
  ]) {
    const index = gl.getAttribLocation(program, name);
    gl.enableVertexAttribArray(index);
    gl.vertexAttribPointer(index, count, type, normalized, 12, offset);
  }
  gl.enable(gl.DEPTH_TEST);
  if (gl.getContextAttributes().antialias) gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE);
  else { gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); }
  surface.addEventListener('webglcontextlost', event => { event.preventDefault(); renderer = null; });
  surface.addEventListener('webglcontextrestored', () => { renderer = undefined; });
  let current;
  return (ctx, data, home, params) => {
    if (gl.isContextLost()) return false;
    const {width,height,scale,panX,panY,rotation,inverseDistance,diameter,background,appearance} = params;
    if (surface.width !== width || surface.height !== height) { surface.width = width; surface.height = height; }
    gl.viewport(0,0,width,height);
    if (current !== data.packed) {
      gl.bufferData(gl.ARRAY_BUFFER, data.packed, gl.STATIC_DRAW);
      current = data.packed;
    }
    gl.uniform3fv(uniforms.origin, home.origin); gl.uniform3fv(uniforms.stepSize, home.step);
    gl.uniform3fv(uniforms.clipMin, params.clipMin); gl.uniform3fv(uniforms.clipMax, params.clipMax);
    gl.uniform4fv(uniforms.rotation, rotation);
    gl.uniform2f(uniforms.frame, 2*scale/width, 2*scale/height);
    gl.uniform2f(uniforms.pan, 2*panX, -2*panY);
    gl.uniform1f(uniforms.inverseDistance, inverseDistance); gl.uniform1f(uniforms.depthExtent, home.extent);
    gl.uniform1f(uniforms.diameter, diameter); gl.uniform1f(uniforms.brightness, appearance.brightness);
    gl.uniform1f(uniforms.limitDm, appearance.maxDistance == null ? 65535 : appearance.maxDistance * 10);
    gl.clearColor((background&255)/255, ((background>>>8)&255)/255, ((background>>>16)&255)/255, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    // The packed file is shuffled on export, so its prefix spans the entire scene.
    const count = Math.min(data.packed.length / 12, params.pointBudget ?? Infinity);
    gl.drawArrays(gl.POINTS, 0, Math.floor(count));
    ctx.drawImage(surface, 0, 0);
    return true;
  };
}

export function drawDensePoints(ctx, data, home, params) {
  if (renderer === undefined) renderer = createRenderer();
  return renderer ? renderer(ctx, data, home, params) : false;
}
