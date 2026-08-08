// Popout — head-tracked gaussian splats from a single 2D image.
//
// Pipeline:  image -> monocular depth (Depth Anything V2 small, ONNX/WebGPU)
//                  -> per-pixel 3D gaussians (position from depth, colour from image)
//                  -> off-axis ("fish-tank VR") projection driven by webcam head position.
//
// The illusion comes from the projection, not from rotating the camera: the image plane
// stays fixed in world space and the *eye* moves, so the frustum becomes asymmetric.
// That is the Kooima generalized perspective construction.

import { pipeline, RawImage } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1';
import { FilesetResolver, FaceLandmarker } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';

const MP = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
const FACE_MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

const $ = id => document.getElementById(id);
const canvas = $('gl'), video = $('cam');

// ───────────────────────────────────────────────────────── status helpers
function stat(dot, text, cls) {
  const d = $('d' + dot), t = $('t' + dot);
  if (t) t.textContent = text;
  if (d) d.className = 'dot' + (cls ? ' ' + cls : '');
}

// ───────────────────────────────────────────────────────── 1€ filter
// Casiez et al. Low lag at low speed, low jitter at high speed.
class OneEuro {
  constructor(minCutoff = 1.0, beta = 0.02, dCutoff = 1.0) {
    this.minCutoff = minCutoff; this.beta = beta; this.dCutoff = dCutoff;
    this.x = null; this.dx = 0; this.t = null;
  }
  static alpha(cutoff, dt) { const r = 2 * Math.PI * cutoff * dt; return r / (r + 1); }
  filter(x, t) {
    if (this.x === null) { this.x = x; this.t = t; return x; }
    const dt = Math.max(1e-3, (t - this.t) / 1000); this.t = t;
    const dx = (x - this.x) / dt;
    this.dx += OneEuro.alpha(this.dCutoff, dt) * (dx - this.dx);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
    this.x += OneEuro.alpha(cutoff, dt) * (x - this.x);
    return this.x;
  }
  reset() { this.x = null; this.dx = 0; this.t = null; }
}
const fx = new OneEuro(), fy = new OneEuro(), fz = new OneEuro();

// ───────────────────────────────────────────────────────── WebGL2 splat renderer
const VS = `#version 300 es
layout(location=0) in vec2 aCorner;   // quad corner, -1..1
layout(location=1) in vec3 aPos;      // splat centre (world)
layout(location=2) in vec3 aCol;      // splat colour
layout(location=3) in vec2 aMeta;     // x = world radius, y = edge confidence (1 = flat, 0 = cliff)

uniform mat4 uView, uProj;
uniform float uSize, uEdgeCut;

out vec3 vCol; out vec2 vUV; out float vA;

void main(){
  vA  = mix(1.0, aMeta.y, uEdgeCut);
  vCol = aCol;
  vUV  = aCorner;
  vec4 vp = uView * vec4(aPos, 1.0);
  vp.xy  += aCorner * aMeta.x * uSize;   // view-space billboard: always faces the eye
  gl_Position = uProj * vp;
}`;

const FS = `#version 300 es
precision highp float;
in vec3 vCol; in vec2 vUV; in float vA;
out vec4 o;
void main(){
  float r2 = dot(vUV, vUV);
  if (r2 > 1.0) discard;
  // Falloff is deliberately wide: at exp(-3.5) the half-alpha radius is 0.45 of the quad,
  // which leaves visible diagonal gaps between neighbours (screen-door). 2.2 puts it at
  // 0.56, enough for adjacent gaussians to overlap into a continuous surface.
  float a = exp(-2.2 * r2) * vA;
  o = vec4(vCol * a, a);                // premultiplied
}`;

let gl, prog, vao, instBuf, uni = {}, splatCount = 0;

function compile(src, type) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}

function initGL() {
  gl = canvas.getContext('webgl2', { antialias: false, alpha: false, premultipliedAlpha: true });
  if (!gl) { stat('Splat', 'no WebGL2', 'err'); throw new Error('WebGL2 unavailable'); }

  prog = gl.createProgram();
  gl.attachShader(prog, compile(VS, gl.VERTEX_SHADER));
  gl.attachShader(prog, compile(FS, gl.FRAGMENT_SHADER));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  for (const n of ['uView', 'uProj', 'uSize', 'uEdgeCut']) uni[n] = gl.getUniformLocation(prog, n);

  vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  const quad = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quad);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

  instBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
  const S = 8 * 4;                                   // stride: xyz rgb size edge
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, S, 0);  gl.vertexAttribDivisor(1, 1);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, S, 12); gl.vertexAttribDivisor(2, 1);
  gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, S, 24); gl.vertexAttribDivisor(3, 1);
  gl.bindVertexArray(null);

  gl.disable(gl.DEPTH_TEST);                          // splats blend, they do not occlude
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);       // premultiplied over
  gl.clearColor(0, 0, 0, 1);
}

function uploadSplats(arr, count) {
  gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
  gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
  splatCount = count;
  stat('Splat', count.toLocaleString() + ' pts', 'on');
}

// Column-major, matching WebGL's expectation.
const frustum = (l, r, b, t, n, f) => new Float32Array([
  2*n/(r-l), 0, 0, 0,
  0, 2*n/(t-b), 0, 0,
  (r+l)/(r-l), (t+b)/(t-b), -(f+n)/(f-n), -1,
  0, 0, -2*f*n/(f-n), 0,
]);
const translate = (x, y, z) => new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, x,y,z,1]);

// ───────────────────────────────────────────────────────── scene state
const scene = {
  ready: false,
  halfW: 1, halfH: 1,        // image plane half-extents in world units
  eyeZ0: 2.6,                // resting eye distance
};
const eye = { x: 0, y: 0, z: 2.6 };

function render() {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  gl.viewport(0, 0, w, h);
  gl.clear(gl.COLOR_BUFFER_BIT);
  if (!scene.ready || !splatCount) return;

  // Off-axis frustum: the screen rectangle is fixed at z = 0, the eye moves.
  const n = 0.05, ez = Math.max(0.35, eye.z), f = ez + 40;
  const k = n / ez;
  gl.useProgram(prog);
  gl.uniformMatrix4fv(uni.uProj, false, frustum(
    (-scene.halfW - eye.x) * k, (scene.halfW - eye.x) * k,
    (-scene.halfH - eye.y) * k, (scene.halfH - eye.y) * k, n, f));
  gl.uniformMatrix4fv(uni.uView, false, translate(-eye.x, -eye.y, -ez));
  gl.uniform1f(uni.uSize, parseFloat($('sSize').value));
  gl.uniform1f(uni.uEdgeCut, parseFloat($('sEdge').value));

  gl.bindVertexArray(vao);
  gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, splatCount);
  gl.bindVertexArray(null);
}

// ───────────────────────────────────────────────────────── depth model
let depthPipe = null, depthLoading = null;

// `'gpu' in navigator` only proves the API exists — headless Chrome and blocklisted GPUs
// expose it and then fail at requestAdapter(). Ask for a real adapter up front, because a
// failed WebGPU session poisons onnxruntime's backend registration and the wasm retry
// afterwards fails too.
async function webgpuUsable() {
  try {
    if (!navigator.gpu?.requestAdapter) return false;
    return !!(await navigator.gpu.requestAdapter());
  } catch { return false; }
}

async function getDepthPipe() {
  if (depthPipe) return depthPipe;
  if (depthLoading) return depthLoading;
  depthLoading = (async () => {
    const gpu = await webgpuUsable();
    stat('Depth', gpu ? 'loading (webgpu)…' : 'loading (wasm)…', 'busy');
    depthPipe = await pipeline('depth-estimation', 'onnx-community/depth-anything-v2-small',
      gpu ? { device: 'webgpu', dtype: 'fp32' } : { device: 'wasm', dtype: 'q8' });
    stat('Depth', gpu ? 'ready (webgpu)' : 'ready (wasm)', 'on');
    return depthPipe;
  })();
  depthLoading.catch(() => { depthLoading = null; });   // let a later click retry
  return depthLoading;
}

// ───────────────────────────────────────────────────────── image -> splats
const GRID_MAX = 480;      // splats along the long edge; ~150k total at 4:3
const INFER_MAX = 700;     // downscale before the depth net

function imageToCanvas(img, maxSide) {
  const s = Math.min(1, maxSide / Math.max(img.width, img.height));
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(img.width * s));
  c.height = Math.max(1, Math.round(img.height * s));
  c.getContext('2d', { willReadFrequently: true }).drawImage(img, 0, 0, c.width, c.height);
  return c;
}

async function buildFromImage(img) {
  stat('Depth', 'estimating…', 'busy');
  $('hint').textContent = 'Estimating depth…';

  // 1. depth
  const inC = imageToCanvas(img, INFER_MAX);
  const rgba = inC.getContext('2d').getImageData(0, 0, inC.width, inC.height).data;
  const rgb = new Uint8ClampedArray(inC.width * inC.height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i]; rgb[j+1] = rgba[i+1]; rgb[j+2] = rgba[i+2];
  }
  const pipe = await getDepthPipe();
  const out = await pipe(new RawImage(rgb, inC.width, inC.height, 3));
  const dImg = out.depth;                       // grayscale RawImage, 255 = nearest
  stat('Depth', 'ready', 'on');

  // 2. colour source at grid resolution
  const aspect = img.width / img.height;
  const gw = aspect >= 1 ? GRID_MAX : Math.round(GRID_MAX * aspect);
  const gh = aspect >= 1 ? Math.round(GRID_MAX / aspect) : GRID_MAX;
  const cc = document.createElement('canvas'); cc.width = gw; cc.height = gh;
  cc.getContext('2d', { willReadFrequently: true }).drawImage(img, 0, 0, gw, gh);
  const cData = cc.getContext('2d').getImageData(0, 0, gw, gh).data;

  // 3. depth resampled onto the same grid, normalised to 0..1 (1 = nearest)
  const dch = dImg.channels || 1;
  const dep = new Float32Array(gw * gh);
  let dMin = Infinity, dMax = -Infinity;
  for (let y = 0; y < gh; y++) {
    const sy = Math.min(dImg.height - 1, Math.floor((y + 0.5) / gh * dImg.height));
    for (let x = 0; x < gw; x++) {
      const sx = Math.min(dImg.width - 1, Math.floor((x + 0.5) / gw * dImg.width));
      const v = dImg.data[(sy * dImg.width + sx) * dch];
      dep[y * gw + x] = v;
      if (v < dMin) dMin = v; if (v > dMax) dMax = v;
    }
  }
  const span = Math.max(1e-6, dMax - dMin);
  for (let i = 0; i < dep.length; i++) dep[i] = (dep[i] - dMin) / span;

  // 4. edge confidence: how big is the local depth jump? cliffs get faded so the
  //    single-view "rubber sheet" between foreground and background is suppressed.
  const edge = new Float32Array(gw * gh);
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      const i = y * gw + x, d = dep[i];
      let g = 0;
      if (x > 0)      g = Math.max(g, Math.abs(d - dep[i - 1]));
      if (x < gw - 1) g = Math.max(g, Math.abs(d - dep[i + 1]));
      if (y > 0)      g = Math.max(g, Math.abs(d - dep[i - gw]));
      if (y < gh - 1) g = Math.max(g, Math.abs(d - dep[i + gw]));
      const t = Math.min(1, Math.max(0, (g - 0.015) / (0.085 - 0.015)));
      edge[i] = 1 - t * t * (3 - 2 * t);         // smoothstep, 1 = flat
    }
  }

  // 5. emit. Image plane spans [-halfW,halfW] x [-halfH,halfH] at z = 0.
  scene.halfH = 1; scene.halfW = aspect;
  lastBuild = { gw, gh, dep, edge, cData, aspect };
  emitSplats();
  fitCanvas(aspect);
  scene.ready = true;
  $('hint').textContent = faceOn ? 'Move your head — the image should move against you'
                                 : 'Move the mouse over the image, or enable the webcam';
}

let lastBuild = null;
const currentDepthSlider = () => parseFloat($('sDepth').value);

// Build the instance buffer from the cached depth/colour grid. Runs on load and whenever
// the depth slider moves — the model never has to run again.
function emitSplats() {
  if (!lastBuild) return;
  const { gw, gh, dep, edge, cData, aspect } = lastBuild;
  const spacing = 2 * aspect / gw, rowH = 2 / gh;
  const radius = spacing * 0.75;
  const scale = 0.5 * currentDepthSlider();
  const zBack = -0.5 * scale - 0.02;

  // Backfill layer: a coarse, dimmed copy of the image sitting behind everything, so the
  // gaps that open at depth discontinuities reveal plausible background instead of black.
  // A single photo contains no genuinely occluded data — this is a cheap stand-in for
  // inpainting, not a recovery of what is really behind the object.
  const bw = Math.max(2, gw >> 2), bh = Math.max(2, gh >> 2);
  const n = gw * gh + bw * bh;
  const arr = new Float32Array(n * 8), zs = new Float32Array(n);
  const order = new Uint32Array(n);
  let k = 0;

  for (let y = 0; y < bh; y++) {
    for (let x = 0; x < bw; x++, k++) {
      let r = 0, g = 0, b = 0, cnt = 0;
      for (let yy = y * 4; yy < Math.min(gh, y * 4 + 4); yy++)
        for (let xx = x * 4; xx < Math.min(gw, x * 4 + 4); xx++) {
          const c = (yy * gw + xx) * 4;
          r += cData[c]; g += cData[c + 1]; b += cData[c + 2]; cnt++;
        }
      const o = k * 8, d = 0.6 / (cnt * 255);      // dimmed: reads as shadow behind the object
      arr[o]     = -aspect + (x + 0.5) * spacing * 4;
      arr[o + 1] = 1 - (y + 0.5) * rowH * 4;
      arr[o + 2] = zBack;
      arr[o + 3] = r * d; arr[o + 4] = g * d; arr[o + 5] = b * d;
      arr[o + 6] = radius * 4; arr[o + 7] = 1;
      zs[k] = zBack; order[k] = k;
    }
  }

  for (let y = 0, i = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++, i++, k++) {
      const pz = (dep[i] - 0.5) * scale;
      const c = i * 4, o = k * 8;
      arr[o]     = -aspect + (x + 0.5) * spacing;
      arr[o + 1] = 1 - (y + 0.5) * rowH;
      arr[o + 2] = pz;
      arr[o + 3] = cData[c] / 255; arr[o + 4] = cData[c + 1] / 255; arr[o + 5] = cData[c + 2] / 255;
      arr[o + 6] = radius; arr[o + 7] = edge[i];
      zs[k] = pz; order[k] = k;
    }
  }

  // Back-to-front sort (ascending z, since +z faces the eye). The eye only travels a
  // little, so one static ordering stays valid — no per-frame re-sort needed.
  order.sort((a, b) => zs[a] - zs[b]);
  const sorted = new Float32Array(n * 8);
  for (let i = 0; i < n; i++) sorted.set(arr.subarray(order[i] * 8, order[i] * 8 + 8), i * 8);
  uploadSplats(sorted, n);
}

function fitCanvas(aspect) {
  const stage = $('stage');
  const availW = stage.clientWidth - 56, availH = stage.clientHeight - 56;
  let w = availW, h = w / aspect;
  if (h > availH) { h = availH; w = h * aspect; }
  canvas.style.width = Math.round(w) + 'px';
  canvas.style.height = Math.round(h) + 'px';
}

// ───────────────────────────────────────────────────────── head tracking
let faceLandmarker = null, faceOn = false, lastVideoTime = -1;
const HEAD_GAIN = 0.6;    // world units of eye travel at full head travel; ~13deg at rest distance

async function startCamera() {
  try {
    stat('Face', 'requesting…', 'busy');
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: 'user' }, audio: false });
    video.srcObject = stream;
    await video.play();

    stat('Face', 'loading model…', 'busy');
    const fileset = await FilesetResolver.forVisionTasks(MP + '/wasm');
    faceLandmarker = await FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: FACE_MODEL, delegate: 'GPU' },
      runningMode: 'VIDEO', numFaces: 1,
    });
    faceOn = true;
    video.classList.toggle('show', $('preview').checked);
    $('bCam').textContent = 'Webcam on';
    $('bCam').disabled = true;
    stat('Face', 'tracking', 'on');
    $('hint').textContent = 'Move your head — the image should move against you';
  } catch (e) {
    console.error(e);
    stat('Face', 'denied / failed', 'err');
    $('hint').textContent = 'Webcam unavailable — mouse fallback is active';
  }
}

function trackHead(now) {
  if (!faceOn || video.readyState < 2) return false;
  if (video.currentTime === lastVideoTime) return true;
  lastVideoTime = video.currentTime;

  let res;
  try { res = faceLandmarker.detectForVideo(video, now); } catch { return true; }
  const lm = res?.faceLandmarks?.[0];
  if (!lm) return true;

  // 33 / 263 are the outer eye corners of the 478-point mesh.
  const a = lm[33], b = lm[263];
  const cx = (a.x + b.x) / 2, cy = (a.y + b.y) / 2;
  const iod = Math.hypot((a.x - b.x) * (video.videoWidth / video.videoHeight), a.y - b.y);

  const gain = parseFloat($('sGain').value) * HEAD_GAIN;
  const sign = $('mirror').checked ? -1 : 1;
  const tx = sign * (cx - 0.5) * 2 * gain;
  const ty = -(cy - 0.5) * 2 * gain;
  // Wider eyes in frame == face is closer == eye should sit nearer the screen.
  const tz = Math.min(5.0, Math.max(1.4, scene.eyeZ0 * (0.16 / Math.max(0.04, iod))));

  applyEye(tx, ty, tz, now);
  return true;
}

function applyEye(tx, ty, tz, now) {
  const s = parseFloat($('sSmooth').value);
  const mc = 5.0 + (0.25 - 5.0) * s;             // more smoothing == lower cutoff
  fx.minCutoff = fy.minCutoff = fz.minCutoff = mc;
  fx.beta = fy.beta = 0.02; fz.beta = 0.01;
  eye.x = fx.filter(tx, now);
  eye.y = fy.filter(ty, now);
  eye.z = fz.filter(tz, now);
}

// mouse fallback
canvas.addEventListener('pointermove', e => {
  if (faceOn) return;
  const r = canvas.getBoundingClientRect();
  const gain = parseFloat($('sGain').value) * HEAD_GAIN;
  applyEye(((e.clientX - r.left) / r.width - 0.5) * 2 * gain,
           -((e.clientY - r.top) / r.height - 0.5) * 2 * gain,
           scene.eyeZ0, performance.now());
});
canvas.addEventListener('pointerleave', () => {
  if (!faceOn) applyEye(0, 0, scene.eyeZ0, performance.now());
});

// ───────────────────────────────────────────────────────── main loop
let frames = 0, fpsT = performance.now();
function loop(now) {
  trackHead(now);
  render();
  if (++frames >= 30) {
    const fps = Math.round(frames * 1000 / (now - fpsT));
    stat('Fps', fps + ' fps', fps >= 45 ? 'on' : fps >= 25 ? 'busy' : 'err');
    frames = 0; fpsT = now;
  }
  requestAnimationFrame(loop);
}

// ───────────────────────────────────────────────────────── image input
function loadFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => { buildFromImage(img).catch(showErr); URL.revokeObjectURL(url); };
  img.onerror = () => showErr(new Error('could not decode that image'));
  img.src = url;
}
function showErr(e) {
  console.error(e);
  stat('Depth', 'failed', 'err');
  $('hint').textContent = 'Failed: ' + e.message;
}

// A synthetic scene with unambiguous depth layers — works with no network and makes
// it obvious at a glance whether the parallax is actually correct.
function sampleImage() {
  const c = document.createElement('canvas'); c.width = 1024; c.height = 768;
  const x = c.getContext('2d');
  const sky = x.createLinearGradient(0, 0, 0, 768);
  sky.addColorStop(0, '#0d1b3a'); sky.addColorStop(1, '#3a2340');
  x.fillStyle = sky; x.fillRect(0, 0, 1024, 768);
  for (let i = 0; i < 220; i++) {
    x.fillStyle = `rgba(255,255,255,${0.15 + Math.random() * 0.6})`;
    x.fillRect(Math.random() * 1024, Math.random() * 330, 1.6, 1.6);
  }
  const bands = [
    { y: 430, c: '#2b3550' }, { y: 500, c: '#39445f' },
    { y: 575, c: '#4a566f' }, { y: 660, c: '#5d6a83' },
  ];
  for (const b of bands) {                                   // receding ridgelines
    x.fillStyle = b.c; x.beginPath(); x.moveTo(0, 768);
    for (let px = 0; px <= 1024; px += 16)
      x.lineTo(px, b.y + Math.sin(px * 0.011 + b.y) * 34 + Math.sin(px * 0.031) * 14);
    x.lineTo(1024, 768); x.closePath(); x.fill();
  }
  x.fillStyle = '#0f0f14';                                   // hard foreground silhouette
  x.beginPath(); x.ellipse(300, 720, 190, 150, 0, 0, Math.PI * 2); x.fill();
  x.beginPath(); x.moveTo(760, 768); x.lineTo(820, 470); x.lineTo(880, 768); x.closePath(); x.fill();
  x.fillStyle = '#E85D04';
  x.beginPath(); x.arc(690, 250, 46, 0, Math.PI * 2); x.fill();
  const img = new Image();
  img.onload = () => buildFromImage(img).catch(showErr);
  img.src = c.toDataURL();
}

// ───────────────────────────────────────────────────────── wiring
$('bUpload').onclick = () => $('file').click();
$('file').onchange = e => loadFile(e.target.files[0]);
$('bSample').onclick = () => sampleImage();
$('bCam').onclick = () => startCamera();
$('preview').onchange = e => video.classList.toggle('show', e.target.checked && faceOn);

for (const [s, v, fmt] of [['sDepth','vDepth',2], ['sSize','vSize',2],
                           ['sEdge','vEdge',2], ['sGain','vGain',2], ['sSmooth','vSmooth',2]]) {
  const el = $(s);
  const sync = () => { $(v).textContent = parseFloat(el.value).toFixed(fmt); };
  el.addEventListener('input', sync); sync();
}
$('sDepth').addEventListener('input', () => { clearTimeout(window.__dt); window.__dt = setTimeout(emitSplats, 40); });

const drop = $('drop');
addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('hot'); });
addEventListener('dragleave', e => { if (e.target === document.documentElement) drop.classList.remove('hot'); });
addEventListener('drop', e => { e.preventDefault(); drop.classList.remove('hot'); loadFile(e.dataTransfer.files[0]); });
addEventListener('paste', e => {
  for (const it of e.clipboardData.items) if (it.type.startsWith('image/')) loadFile(it.getAsFile());
});
addEventListener('keydown', e => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'o') { e.preventDefault(); $('file').click(); }
});
addEventListener('resize', () => { if (lastBuild) fitCanvas(lastBuild.aspect); });

// ───────────────────────────────────────────────────────── go
initGL();
fitCanvas(4 / 3);
requestAnimationFrame(loop);
getDepthPipe().catch(e => { console.error(e); stat('Depth', 'load failed', 'err'); });
