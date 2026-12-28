// GNM Full Tracker: face + body tracking in the browser with Google's GNM
// Body model. Combines the GNM Body Tracker (body, hands, fingers) with the
// GNM Face Tracker (expressions and head pose, on the same body).
//   1. MediaPipe Pose Landmarker -> 33 body points in 3D (+ Hand Landmarker
//      -> 21 points per hand, optional).
//   2. Retargeting -> local rotations of GNM Body's 64 joints (retarget.js).
//   3. GNM Body's 88-joint swing-twist rig, skinned on the GPU (WebGL2).
import {setupVersion} from './version.js';
import {createOsc} from './osc.js';
import {FilesetResolver, PoseLandmarker, HandLandmarker} from './lib/mediapipe/vision_bundle.mjs';
import {Body, I3, mul3, tr3, mv3, sub, add, scl, dot, cross, norm, unit, axisAngle, rotToQuat, quatToRot,
        rotToVec, rotBetween, slerp} from './kin.js';
import {Retargeter, LM, POSE_CONNECTIONS, HAND_CONNECTIONS, mirrorPose} from './retarget.js';
import * as Face from './face.js';

const VERSION = '1.8.0';
const params = new URLSearchParams(location.search);
const $ = (id) => document.getElementById(id);
// OSC in (see osc.js and setupOsc below)
const osc = createOsc({app: 'full', title: 'GNM Full Tracker', version: new URL(import.meta.url).searchParams.get('v') || 'dev',
  port: 9992, wsPort: 9982, relayFile: 'gnm_tracker_relay.py'});
const LIP_RIM = [5752, 5753, 5754, 5755, 5756, 5757, 5758, 5759, 5760, 5761, 5762, 5763, 5764, 5765, 5766, 5767, 5768, 5769, 5770, 5771, 5772, 5773, 5774, 5775, 5776, 5777, 5778, 5779, 5780, 5781, 5782, 5783, 5784, 5785, 5786, 5787, 5788, 5789, 5790, 5791, 5792, 5793, 5794, 5795, 5796, 5797, 5798, 5799, 5800, 5801, 5802, 5803, 5804, 5805, 5806, 5807, 11880, 11881, 11882, 11883, 11884, 11885, 11886, 11887, 11888, 11889, 11890, 11891, 11892, 11893, 11894, 11895, 11896, 11897, 11898, 11899, 11900, 11901, 11902, 11903, 11904, 11905, 11906, 11907, 11908, 11909, 11910, 11911, 11912, 11913, 11914, 11915, 11916, 11917, 11918, 11919, 11920, 11921, 11922, 11923, 11924, 11925, 11926, 11927, 11928, 11929, 11930, 11931, 11932, 11933, 11934, 11935, 12264, 12265, 12277, 12278];   // GNM Head vertices: the 2 edge loops just inside the lips (GNM sticky_lips.py LIP_EDGE_LOOPS rows 5-6)
const HOLD_MS = 500;
const F = [1, 0, 0, 0, -1, 0, 0, 0, -1];            // GNM axes (y up, facing +z) -> camera axes (y down, looking +z)
const D2R = Math.PI / 180;

// --------------------------------------------------------------------------
// Loading
// --------------------------------------------------------------------------
const files = {
  meta: ['models/body_meta.json', 72e3],
  template: ['models/body_template.bin', 445e3],
  tris: ['models/body_tris.bin', 444e3],
  skin: ['models/body_skin.bin', 891e3],
  id: ['models/body_id.bin', 2.23e6],
  parts: ['models/body_parts.bin', 311e3],
  headmap: ['models/body_headmap.bin', 74e3],
};
const FACE_FILES = {
  meta: ['models/head_meta.json', 33e3], template: ['models/head_template.bin', 214e3],
  expr: ['models/head_expr.bin', 20.5e6], id: ['models/head_id.bin', 9.4e6],
  o2p: ['models/openxr_to_pca.bin', 104e3], bsNames: ['models/openxr_names.json', 1.3e3],
  fitM: ['models/head_fitM.bin', 6.5e6], skin: ['models/head_skin.bin', 71e3], tongue: ['models/head_mouth5.json', 0.3e3], tflite: ['models/landmarks_edge_xxs.tflite', 33.4e6],
};
const MP_FILES = {full: ['models/pose_landmarker_full.task', 9.4e6], lite: ['models/pose_landmarker_lite.task', 5.8e6]};
const loaded = {};
let totalBytes = Object.values(files).reduce((a, f) => a + f[1], 0) + 13.8e6 + 9.4e6;
function setProgress() {
  const got = Object.values(loaded).reduce((a, b) => a + b, 0);
  $('loadBar').style.width = `${Math.min(100, (100 * got) / totalBytes).toFixed(1)}%`;
  $('loadText').textContent = `${(got / 1e6).toFixed(1)} / ${(totalBytes / 1e6).toFixed(0)} MB`;
}
async function fetchBuf(url, key = url) {
  const res = await fetch(`${url}?v=${VERSION}`);
  if (!res.ok) throw new Error(`Could not load ${url} (${res.status})`);
  const reader = res.body.getReader();
  const chunks = [];
  let n = 0;
  for (;;) {
    const {done, value} = await reader.read();
    if (done) break;
    chunks.push(value); n += value.length; loaded[key] = n; setProgress();
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

// --------------------------------------------------------------------------
// GNM Body data
// --------------------------------------------------------------------------
const M = {};   // model data
let body = null, retarget = null;
function setupBody(b) {
  const meta = JSON.parse(new TextDecoder().decode(b.meta));
  const V = meta.V;
  M.meta = meta; M.V = V;
  M.template = new Float32Array(b.template.buffer);
  M.tris = new Uint16Array(b.tris.buffer);
  M.partTris = new Uint32Array(b.parts.buffer);
  M.idQ = new Int8Array(b.id.buffer);
  M.nId = meta.id.names.length;
  // skinning: 8 joint indices (u8) + 8 weights (u16) per vertex
  const sk = b.skin, dv = new DataView(sk.buffer);
  M.skinIdx = new Uint8Array(V * 8); M.skinW = new Float32Array(V * 8); M.skinW16 = new Uint16Array(V * 8);
  for (let v = 0; v < V; v++) for (let i = 0; i < 8; i++) {
    M.skinIdx[8 * v + i] = sk[24 * v + i];
    const w = dv.getUint16(24 * v + 8 + 2 * i, true);
    M.skinW16[8 * v + i] = w; M.skinW[8 * v + i] = w / 65535;
  }
  M.bind = Float32Array.from(M.template);
  M.headmap = new Int16Array(b.headmap.buffer);   // body vertex -> GNM Head vertex (faces share GNM Head's expression basis), -1 = none
  M.headF = Float32Array.from(M.headmap);
  body = new Body(meta);
  retarget = new Retargeter(body, M.bind);
  // per-vertex material: 0 skin, 1 eye
  M.col = new Float32Array(V);
  // 1 white of the eye, 2 iris, 3 pupil, 4 teeth, 5 gums, 6 tongue, 7 inside of the mouth
  for (const [part, c] of [['eye_interiors', 1], ['irises', 2], ['pupils', 3], ['teeth', 4], ['gums', 5], ['tongue', 6], ['mouth_sock', 7]]) {
    const [o, n] = meta.parts[part] || [0, 0];
    for (let t = o; t < o + n; t++) M.col[M.partTris[t]] = c;
  }
  // the first rings inside the lips are lip, not mouth interior (GNM Head vertex ids, via the head map)
  const rim = new Set(LIP_RIM);
  for (let v = 0; v < V; v++) if (rim.has(M.headmap[v])) M.col[v] = 0;
  // drawn triangles: skin + eye interiors (corneas are clear, teeth/tongue hidden in the closed mouth)
  const ids = [];
  for (const p of ['skin', 'eye_interiors', 'upper_teeth_and_gums', 'lower_teeth_and_gums', 'tongue']) { const [o, n] = meta.parts[p]; for (let t = o; t < o + n; t++) ids.push(M.partTris[t]); }
  M.drawTris = Uint32Array.from(ids);
}
function partTris(name) { const [o, n] = M.meta.parts[name]; return M.partTris.subarray(o, o + n); }
function setIdentity(c) {      // c: Float32Array(nId), sigma units
  const n = M.V * 3, b = M.bind;
  b.set(M.template);
  for (let k = 0; k < M.nId; k++) {
    const s = c[k] * M.meta.id.scales[k];
    if (!s) continue;
    const o = k * n;
    for (let i = 0; i < n; i++) b[i] += s * M.idQ[o + i];
  }
  body.setIdentity(c);
  retarget.update();
  renderer.setBind(b);
}

// --------------------------------------------------------------------------
// Small helpers
// --------------------------------------------------------------------------
class OneEuro {   // smooth when still, responsive when moving
  constructor(minCutoff, beta) { this.mc = minCutoff; this.beta = beta; this.x = null; }
  reset() { this.x = null; }
  static a(cut, dt) { const tau = 1 / (2 * Math.PI * cut); return 1 / (1 + tau / dt); }
  filter(x, dt) {
    if (!this.x || this.x.length !== x.length) { this.x = Float64Array.from(x); this.dx = new Float64Array(x.length); return this.x; }
    dt = Math.max(dt, 1e-3);
    const ad = OneEuro.a(1, dt);
    for (let i = 0; i < x.length; i++) {
      const dx = (x[i] - this.x[i]) / dt;
      this.dx[i] = ad * dx + (1 - ad) * this.dx[i];
      const a = OneEuro.a(this.mc + this.beta * Math.abs(this.dx[i]), dt);
      this.x[i] = a * x[i] + (1 - a) * this.x[i];
    }
    return this.x;
  }
}
const qpow = (R, t) => quatToRot(slerp([1, 0, 0, 0], rotToQuat(R), t));
function eulerXYZ(R) {   // degrees, R = Rx Ry Rz order-agnostic readout (x: bend, y: turn, z: tilt)
  const y = Math.asin(Math.max(-1, Math.min(1, R[2])));
  return [Math.atan2(-R[5], R[8]) / D2R, y / D2R, Math.atan2(-R[1], R[0]) / D2R];
}

// --------------------------------------------------------------------------
// MediaPipe
// --------------------------------------------------------------------------
const mp = {vision: null, pose: null, hands: null, poseKind: null, delegate: null, handsLoading: null};
async function makeTask(Cls, modelBytes, opts) {
  const want = params.get('delegate') === 'CPU' ? ['CPU'] : ['GPU', 'CPU'];
  let lastErr;
  for (const delegate of want) {
    try {
      const t = await Cls.createFromOptions(mp.vision, {baseOptions: {modelAssetBuffer: modelBytes, delegate}, runningMode: 'VIDEO', ...opts});
      return {task: t, delegate};
    } catch (e) { lastErr = e; console.warn(`${Cls.name} on ${delegate} failed:`, e.message); }
  }
  throw lastErr;
}
async function loadPose(kind) {
  if (mp.poseKind === kind && mp.pose) return;
  const bytes = await fetchBuf(MP_FILES[kind][0], `pose-${kind}`);
  const {task, delegate} = await makeTask(PoseLandmarker, bytes, {numPoses: 1, minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5});
  mp.pose?.close?.();
  mp.pose = task; mp.poseKind = kind; mp.delegate = delegate;
  $('iBackend').textContent = delegate === 'GPU' ? 'GPU (WebGL)' : 'CPU (WebAssembly)';
}
async function loadHands() {
  if (mp.hands) return;
  if (!mp.handsLoading) mp.handsLoading = (async () => {
    $('iHands').textContent = 'loading…';
    const bytes = await fetchBuf('models/hand_landmarker.task', 'hands');
    const {task} = await makeTask(HandLandmarker, bytes, {numHands: 2, minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5});
    mp.hands = task;
    $('iHands').textContent = 'on';
  })();
  await mp.handsLoading;
}

// --------------------------------------------------------------------------
// WebGL2 renderer: GNM Body skinned on the GPU with the 88-joint rig
// --------------------------------------------------------------------------
const VS = `#version 300 es
precision highp float; precision highp int;
in vec3 aPos; in vec4 aI0; in vec4 aI1; in vec4 aW0; in vec4 aW1; in float aCol; in float aHead;
uniform highp sampler2D uBones;   // RGBA32F, 3 texels (rows of a 3x4 matrix) per rig joint
uniform highp sampler2D uBasis;   // GNM Head expression basis, RGBA8_SNORM, texel (k*VH + v)
uniform highp sampler2D uCoef;    // R32F, coef[k] (already * scale * 127)
uniform int uNumExpr, uVH;
uniform mat3 uR; uniform vec3 uT; uniform mat4 uProj;
out vec3 vPos; out vec3 vBase;   // material colour, blended across triangles (no sawtooth at part edges)
uniform vec3 uColor;
vec3 xf(float fi, vec3 p) {
  int i = int(fi + 0.5); vec4 q = vec4(p, 1.0);
  return vec3(dot(texelFetch(uBones, ivec2(0, i), 0), q), dot(texelFetch(uBones, ivec2(1, i), 0), q), dot(texelFetch(uBones, ivec2(2, i), 0), q));
}
void main() {
  vec3 b = aPos;
  if (aHead >= 0.0 && uNumExpr > 0) {   // facial expression, in the bind pose
    int v = int(aHead + 0.5);
    for (int k = 0; k < uNumExpr; k++) {
      float c = texelFetch(uCoef, ivec2(k, 0), 0).r;
      if (c == 0.0) continue;
      int i = k * uVH + v;
      b += c * texelFetch(uBasis, ivec2(i & 4095, i >> 12), 0).xyz;
    }
  }
  vec3 p = aW0.x * xf(aI0.x, b) + aW0.y * xf(aI0.y, b) + aW0.z * xf(aI0.z, b) + aW0.w * xf(aI0.w, b);
  if (aW1.x > 0.0) p += aW1.x * xf(aI1.x, b) + aW1.y * xf(aI1.y, b) + aW1.z * xf(aI1.z, b) + aW1.w * xf(aI1.w, b);
  vec3 q = uR * p + uT;
  vPos = q;
  float vCol = aCol;
  vBase = vCol > 6.5 ? vec3(0.42, 0.16, 0.18) : vCol > 5.5 ? vec3(0.86, 0.45, 0.47) : vCol > 4.5 ? vec3(0.90, 0.56, 0.58)
    : vCol > 3.5 ? vec3(0.97, 0.95, 0.88) : vCol > 2.5 ? vec3(0.04, 0.05, 0.07) : vCol > 1.5 ? vec3(0.22, 0.33, 0.48)
    : vCol > 0.5 ? vec3(0.93, 0.95, 0.98) : uColor;
  gl_Position = uProj * vec4(q, 1.0);
}`;
const FS = `#version 300 es
precision highp float;
in vec3 vPos; in vec3 vBase;
uniform vec3 uColor; uniform float uAlpha;
out vec4 o;
void main() {
  vec3 n = normalize(cross(dFdx(vPos), dFdy(vPos)));
  vec3 toCam = normalize(-vPos);
  if (dot(n, toCam) < 0.0) n = -n;
  vec3 L = normalize(vec3(0.45, -0.6, -0.9));
  vec3 L2 = normalize(vec3(-0.6, -0.1, -0.8));
  float d = max(dot(n, L), 0.0), d2 = max(dot(n, L2), 0.0);
  float rim = pow(1.0 - max(dot(n, toCam), 0.0), 2.5);
  float spec = pow(max(dot(reflect(-L, n), toCam), 0.0), 24.0);
  vec3 base = vBase;
  vec3 c = base * (0.20 + 0.72 * d + 0.22 * d2) + 0.10 * spec + 0.28 * rim * vec3(0.88, 0.95, 1.0);
  o = vec4(c * uAlpha, uAlpha);
}`;
const VS_LINE = `#version 300 es
precision highp float;
in vec3 aPos; uniform mat3 uR; uniform vec3 uT; uniform mat4 uProj; out float vD;
void main() { vec3 q = uR * aPos + uT; vD = length(aPos.xz); gl_Position = uProj * vec4(q, 1.0); }`;
const FS_LINE = `#version 300 es
precision highp float; in float vD; uniform vec4 uColor; out vec4 o;
void main() { float a = uColor.a * clamp(1.0 - vD / 2.2, 0.0, 1.0); o = vec4(uColor.rgb * a, a); }`;

const renderer = {
  init(canvas) {
    const gl = canvas.getContext('webgl2', {premultipliedAlpha: true, alpha: true, antialias: true, preserveDrawingBuffer: true});
    if (!gl) throw new Error('WebGL2 is not available in this browser.');
    this.gl = gl;
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
    const prog = (vs, fs, attrs, unis) => {
      const pr = gl.createProgram();
      gl.attachShader(pr, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, fs));
      attrs.forEach((a, i) => gl.bindAttribLocation(pr, i, a)); gl.linkProgram(pr);
      if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(pr));
      const u = {}; for (const n of unis) u[n] = gl.getUniformLocation(pr, n);
      return {pr, u};
    };
    this.mesh = prog(VS, FS, ['aPos', 'aI0', 'aI1', 'aW0', 'aW1', 'aCol', 'aHead'], ['uBones', 'uR', 'uT', 'uProj', 'uColor', 'uAlpha', 'uBasis', 'uCoef', 'uNumExpr', 'uVH']);
    this.line = prog(VS_LINE, FS_LINE, ['aPos'], ['uR', 'uT', 'uProj', 'uColor']);
    const V = M.V;
    this.vao = gl.createVertexArray(); gl.bindVertexArray(this.vao);
    const buf = (data, usage = gl.STATIC_DRAW) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, usage); return b; };
    this.posBuf = buf(M.bind, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    buf(M.skinIdx);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, false, 8, 0);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, false, 8, 4);
    buf(M.skinW16);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 4, gl.UNSIGNED_SHORT, true, 16, 0);
    gl.enableVertexAttribArray(4); gl.vertexAttribPointer(4, 4, gl.UNSIGNED_SHORT, true, 16, 8);
    buf(M.col);
    gl.enableVertexAttribArray(5); gl.vertexAttribPointer(5, 1, gl.FLOAT, false, 0, 0);
    buf(M.headF);
    gl.enableVertexAttribArray(6); gl.vertexAttribPointer(6, 1, gl.FLOAT, false, 0, 0);
    // expression textures (filled when the face model has loaded)
    const tex = (unit) => { const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t);
      for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST); return t; };
    this.basisTex = tex(1); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8_SNORM, 1, 1, 0, gl.RGBA, gl.BYTE, new Int8Array(4));
    this.coefTex = tex(2); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, 1, 1, 0, gl.RED, gl.FLOAT, new Float32Array(1));
    this.nExpr = 0; gl.activeTexture(gl.TEXTURE0);
    this.ibo = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, Uint16Array.from(M.drawTris), gl.STATIC_DRAW);
    this.nIdx = M.drawTris.length;
    // bone texture
    this.nD = body.nD;
    this.boneData = new Float32Array(this.nD * 12);
    this.boneTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.boneTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 3, this.nD, 0, gl.RGBA, gl.FLOAT, this.boneData);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
    // floor grid (y = 0), 4 x 4 m, 25 cm spacing
    const g = [];
    for (let i = -8; i <= 8; i++) { const a = i * 0.25; g.push(a, 0, -2, a, 0, 2, -2, 0, a, 2, 0, a); }
    this.gridVao = gl.createVertexArray(); gl.bindVertexArray(this.gridVao);
    buf(new Float32Array(g)); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    this.nGrid = g.length / 3;
    gl.bindVertexArray(null);
  },
  initExpressions() {   // GNM Head expression basis (all components) as a GPU texture
    const gl = this.gl, H = Face.H, NE = H.NEr, V = H.V, texels = NE * V, rows = Math.ceil(texels / 4096);
    const data = new Int8Array(4096 * rows * 4), q = H.exprQ;
    for (let i = 0; i < texels; i++) { data[i * 4] = q[i * 3]; data[i * 4 + 1] = q[i * 3 + 1]; data[i * 4 + 2] = q[i * 3 + 2]; }
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.basisTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8_SNORM, 4096, rows, 0, gl.RGBA, gl.BYTE, data);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.coefTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, NE, 1, 0, gl.RED, gl.FLOAT, new Float32Array(NE));
    gl.activeTexture(gl.TEXTURE0);
    this.coef = new Float32Array(NE); this.nExpr = NE; this.VH = V;
  },
  setExpression(e) {   // e: GNM expression coefficients (sigma units) or null
    if (!this.nExpr) return;
    const H = Face.H;
    for (let k = 0; k < this.nExpr; k++) this.coef[k] = e && k < e.length ? e[k] * H.seR[k] * 127 : 0;
    const gl = this.gl; gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.coefTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.nExpr, 1, gl.RED, gl.FLOAT, this.coef); gl.activeTexture(gl.TEXTURE0);
  },
  setBind(b) { const gl = this.gl; gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, b); },
  setBones(X) {
    const d = this.boneData;
    X.forEach(({R, t}, i) => { const o = i * 12; d.set([R[0], R[1], R[2], t[0], R[3], R[4], R[5], t[1], R[6], R[7], R[8], t[2]], o); });
    const gl = this.gl; gl.bindTexture(gl.TEXTURE_2D, this.boneTex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 3, this.nD, gl.RGBA, gl.FLOAT, d);
  },
  resize() {
    const c = this.gl.canvas, dpr = Math.min(devicePixelRatio || 1, 2);
    const w = Math.round(c.clientWidth * dpr), h = Math.round(c.clientHeight * dpr);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    return dpr;
  },
  clear() {
    const gl = this.gl; gl.viewport(0, 0, gl.canvas.width, gl.canvas.height);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  },
  proj(cam, mirror) {
    const n = 0.05, fa = 60, sx = mirror ? -1 : 1, a = (fa + n) / (fa - n), b = (-2 * fa * n) / (fa - n);
    return [sx * 2 * cam.f / cam.W, 0, 0, 0, 0, -2 * cam.f / cam.H, 0, 0,
      sx * (2 * cam.cx / cam.W - 1), -(2 * cam.cy / cam.H - 1), a, 1, 0, 0, b, 0];
  },
  viewport(view) { const gl = this.gl; gl.viewport(view.x, gl.canvas.height - view.y - view.h, view.w, view.h); },
  // R, t: model -> camera (OpenCV axes); view: {x, y, w, h} canvas px; cam: {f, cx, cy, W, H}
  draw(view, cam, R, t, mirror, color, alpha) {
    const gl = this.gl, {pr, u} = this.mesh;
    this.viewport(view);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.depthMask(true);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(pr); gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.boneTex); gl.uniform1i(u.uBones, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.basisTex); gl.uniform1i(u.uBasis, 1);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.coefTex); gl.uniform1i(u.uCoef, 2);
    gl.activeTexture(gl.TEXTURE0);
    gl.uniform1i(u.uNumExpr, this.nExpr); gl.uniform1i(u.uVH, this.VH || 1);
    gl.uniformMatrix3fv(u.uR, false, [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]]);
    gl.uniform3fv(u.uT, t);
    gl.uniformMatrix4fv(u.uProj, false, this.proj(cam, mirror));
    gl.uniform3fv(u.uColor, color); gl.uniform1f(u.uAlpha, alpha);
    if (alpha < 1) {   // depth pre-pass so a see-through mesh shows only its front surface
      gl.colorMask(false, false, false, false);
      gl.drawElements(gl.TRIANGLES, this.nIdx, gl.UNSIGNED_SHORT, 0);
      gl.colorMask(true, true, true, true); gl.depthFunc(gl.LEQUAL);
    }
    gl.drawElements(gl.TRIANGLES, this.nIdx, gl.UNSIGNED_SHORT, 0);
    gl.bindVertexArray(null);
  },
  drawGrid(view, cam, R, t, mirror) {
    const gl = this.gl, {pr, u} = this.line;
    this.viewport(view);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(false);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(pr); gl.bindVertexArray(this.gridVao);
    gl.uniformMatrix3fv(u.uR, false, [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]]);
    gl.uniform3fv(u.uT, t); gl.uniformMatrix4fv(u.uProj, false, this.proj(cam, mirror));
    gl.uniform4fv(u.uColor, [0.30, 0.42, 0.62, 0.9]);
    gl.drawArrays(gl.LINES, 0, this.nGrid);
    gl.depthMask(true); gl.bindVertexArray(null);
  },
};

// --------------------------------------------------------------------------
// Manipulation panel: take over, or add to, the tracked body
// --------------------------------------------------------------------------
// Pose sliders rotate joints about the person's own axes (x: the person's
// left, y: up, z: forward): "bend" = about x, "turn" = about y, "tilt" = about z.
const SIDES = [['left', 'Left', 1], ['right', 'Right', -1]];
function poseGroups() {
  const g = [
    {group: 'Hips', items: [
      {id: 'hipsBend', label: 'Bend forward', joints: [['hips', 1]], axis: 0}, {id: 'hipsTurn', label: 'Turn left', joints: [['hips', 1]], axis: 1},
      {id: 'hipsTilt', label: 'Tilt right', joints: [['hips', 1]], axis: 2}]},
    {group: 'Spine', items: [
      {id: 'spineBend', label: 'Bend forward', joints: [['spine_1', 1 / 3], ['spine_2', 1 / 3], ['spine_3', 1 / 3]], axis: 0},
      {id: 'spineTurn', label: 'Twist left', joints: [['spine_1', 1 / 3], ['spine_2', 1 / 3], ['spine_3', 1 / 3]], axis: 1},
      {id: 'spineTilt', label: 'Lean right', joints: [['spine_1', 1 / 3], ['spine_2', 1 / 3], ['spine_3', 1 / 3]], axis: 2}]},
    {group: 'Neck & head', items: [
      {id: 'headNod', label: 'Nod down', joints: [['neck', 0.4], ['head', 0.6]], axis: 0},
      {id: 'headTurn', label: 'Turn left', joints: [['neck', 0.4], ['head', 0.6]], axis: 1},
      {id: 'headTilt', label: 'Tilt right', joints: [['neck', 0.4], ['head', 0.6]], axis: 2}]},
  ];
  for (const [s, S, sg] of SIDES) {
    g.push({group: `${S} arm`, items: [
      {id: `${s}ArmRaise`, label: 'Raise sideways', joints: [[`${s}_arm`, sg]], axis: 2, max: 150},
      {id: `${s}ArmFwd`, label: 'Swing forward', joints: [[`${s}_arm`, -1]], axis: 0, max: 150},
      {id: `${s}ArmTurn`, label: 'Turn', joints: [[`${s}_arm`, 1]], axis: 1},
      {id: `${s}Elbow`, label: 'Elbow bend', joints: [[`${s}_elbow`, 1]], axis: 'elbow', min: -10, max: 150},
      {id: `${s}HandBend`, label: 'Hand bend', joints: [[`${s}_hand`, 1]], axis: 0},
      {id: `${s}HandSide`, label: 'Hand sideways', joints: [[`${s}_hand`, 1]], axis: 2},
      {id: `${s}Fist`, label: 'Make a fist', fist: s, min: 0, max: 1}]});
  }
  for (const [s, S, sg] of SIDES) {
    g.push({group: `${S} leg`, items: [
      {id: `${s}LegFwd`, label: 'Lift forward', joints: [[`${s}_leg`, -1]], axis: 0, max: 120},
      {id: `${s}LegOut`, label: 'Out to the side', joints: [[`${s}_leg`, sg]], axis: 2},
      {id: `${s}LegTurn`, label: 'Turn', joints: [[`${s}_leg`, 1]], axis: 1},
      {id: `${s}Knee`, label: 'Knee bend', joints: [[`${s}_knee`, 1]], axis: 0, min: -5, max: 150},
      {id: `${s}Foot`, label: 'Foot up/down', joints: [[`${s}_foot`, -1]], axis: 0}]});
  }
  for (const gr of g) for (const it of gr.items) { if (it.max === undefined) it.max = 90; if (it.min === undefined) it.min = -it.max; }
  return g;
}
function bodyGroups() {
  const n = M.meta.id;
  return [
    {group: 'Proportions', note: 'correlated bone lengths (σ); the first one is mostly height', items: Array.from({length: n.n_skel}, (_, k) => ({id: `id${k}`, label: n.names[k], comp: k, min: -3, max: 3}))},
    {group: 'Build', note: 'soft-tissue shape (σ)', items: Array.from({length: n.n_body}, (_, k) => ({id: `id${n.n_skel + k}`, label: n.names[n.n_skel + k], comp: n.n_skel + k, min: -3, max: 3}))},
  ];
}
// Face sliders: named OpenXR blendshapes, turned into GNM expression
// coefficients with GNM's OpenXR->PCA matrix (from the GNM Face Tracker).
const FACE_PANEL = {
  expression: [
    {group: 'Eyes', items: [
      {id: 'blinkL', label: 'Blink left', bs: ['eyes_closed_l']},
      {id: 'blinkR', label: 'Blink right', bs: ['eyes_closed_r']},
      {id: 'wide', label: 'Wide eyes', bs: ['upper_lid_raiser_l', 'upper_lid_raiser_r']},
      {id: 'squint', label: 'Squint', bs: ['lid_tightener_l', 'lid_tightener_r']}]},
    {group: 'Brows', items: [
      {id: 'browIn', label: 'Inner brows up', bs: ['inner_brow_raiser_l', 'inner_brow_raiser_r']},
      {id: 'browOut', label: 'Outer brows up', bs: ['outer_brow_raiser_l', 'outer_brow_raiser_r']},
      {id: 'browDown', label: 'Brows down', bs: ['brow_lowerer_l', 'brow_lowerer_r']}]},
    {group: 'Mouth & jaw', items: [
      {id: 'jaw', label: 'Jaw open', bs: ['jaw_drop']},
      {id: 'jawSide', label: 'Jaw sideways', bs: ['jaw_sideways_left'], neg: ['jaw_sideways_right'], bipolar: true},
      {id: 'smileL', label: 'Smile left', bs: ['lip_corner_puller_l']},
      {id: 'smileR', label: 'Smile right', bs: ['lip_corner_puller_r']},
      {id: 'frown', label: 'Frown', bs: ['lip_corner_depressor_l', 'lip_corner_depressor_r']},
      {id: 'pucker', label: 'Pucker', bs: ['lip_pucker_l', 'lip_pucker_r']},
      {id: 'funnel', label: 'Funnel', bs: ['lip_funneler_lb', 'lip_funneler_lt', 'lip_funneler_rb', 'lip_funneler_rt']},
      {id: 'stretch', label: 'Stretch', bs: ['lip_stretcher_l', 'lip_stretcher_r']},
      {id: 'mouthSide', label: 'Mouth sideways', bs: ['mouth_left'], neg: ['mouth_right'], bipolar: true}]},
    {group: 'Cheeks & nose', items: [
      {id: 'puff', label: 'Cheek puff', bs: ['cheek_puff_l', 'cheek_puff_r']},
      {id: 'cheekUp', label: 'Cheeks up', bs: ['cheek_raiser_l', 'cheek_raiser_r']},
      {id: 'sneer', label: 'Nose wrinkle', bs: ['nose_wrinkler_l', 'nose_wrinkler_r']}]},
    {group: 'Tongue & pupils', items: [
      {id: 'tongue', label: 'Tongue out', bs: ['tongue_out']},
      {id: 'tongueSide', label: 'Tongue sideways', bs: ['tongue_left'], neg: ['tongue_right'], bipolar: true},
      {id: 'pupil', label: 'Pupil size', comp: 382, min: -3, max: 3}]},
  ],
};
for (const g of FACE_PANEL.expression) for (const it of g.items) if (it.min === undefined) { it.min = -1; it.max = 1; }
let PANEL = null;

const manip = {
  values: {}, mode: 'track', gain: 1, mirror: false, frozen: null, follow: false, smooth: 1,
  faceMode: 'track', faceGain: 1,
  // expression added by the face sliders: GNM coefficients + blendshape offsets (for sending)
  sliderExpr() {
    const H = Face.H, out = new Float64Array(H.NEr), bs = {};
    for (const g of FACE_PANEL.expression) for (const it of g.items) {
      const v = this.get(it.id);
      if (!v) continue;
      if (it.comp !== undefined) { out[it.comp] += v; continue; }
      const names = v < 0 && it.neg ? it.neg : it.bs, a = it.bipolar ? Math.abs(v) : v;
      for (const n of names) {
        bs[n] = (bs[n] || 0) + a;
        const i = H.bsNames.indexOf(n), row = i * H.NEr;
        for (let k = 0; k < H.NEr; k++) out[k] += a * H.o2p[row + k];
      }
    }
    return {pca: out, bs};
  },
  expression(tracked) {   // tracked GNM expression (or null) -> final coefficients (or null)
    if (!Face.H) return null;
    const e = new Float64Array(Face.H.NEr), m = this.faceMode;
    if (tracked && m !== 'override') for (let k = 0; k < tracked.length; k++) e[k] = tracked[k] * this.faceGain;
    if (m !== 'track') { const {pca} = this.sliderExpr(); for (let k = 0; k < e.length; k++) e[k] += pca[k]; }
    return e;
  },
  blendshapesOut(trackedBs) {
    const m = this.faceMode, {bs} = m === 'track' ? {bs: {}} : this.sliderExpr(), out = {};
    for (const n of Face.H.bsNames) {
      const v = (m !== 'override' && trackedBs ? trackedBs[n] : 0) + (bs[n] || 0);
      out[n] = Math.round(Math.max(0, Math.min(1, v)) * 1e4) / 1e4;
    }
    return out;
  },
  get(id) { return this.values[id] || 0; },
  identity() {
    const c = new Float32Array(M.nId);
    for (const g of PANEL.body) for (const it of g.items) c[it.comp] = this.get(it.id);
    return c;
  },
  // tracked local rotations (or null) -> final local rotations
  apply(tracked) {
    const nJ = body.nJ, j = body.index;
    let L = tracked && this.mode !== 'override' ? tracked.map((R) => R.slice()) : Array.from({length: nJ}, I3);
    if (tracked && this.mode !== 'override') {
      if (this.gain !== 1) for (let i = 1; i < nJ; i++) L[i] = qpow(L[i], this.gain);
      if (this.mirror) L = mirrorPose(L, M.meta.mirror_joints);
    }
    if (this.mode === 'track') return L;
    for (const g of PANEL.pose) for (const it of g.items) {
      const v = this.get(it.id);
      if (!v) continue;
      if (it.fist) { this.fist(L, it.fist, v); continue; }
      for (const [name, k] of it.joints) {
        const ji = j[name];
        let axis;
        if (it.axis === 'elbow') axis = retarget.limb[name.split('_')[0]].an;
        else { axis = [0, 0, 0]; axis[it.axis] = 1; }
        L[ji] = mul3(axisAngle(scl(axis, v * k * D2R)), L[ji]);
      }
    }
    return L;
  },
  fist(L, s, v) {   // curl all fingers about the hand's knuckle line
    const j = body.index, J = body.J;
    const ax = unit(sub(J[j[`${s}_hand_index_1`]], J[j[`${s}_hand_pinky_1`]]));
    const sgn = s === 'left' ? -1 : 1;
    for (const f of ['index', 'middle', 'ring', 'pinky']) for (let k = 1; k <= 3; k++) {
      const ji = j[`${s}_hand_${f}_${k}`];
      L[ji] = mul3(axisAngle(scl(ax, sgn * v * (k === 1 ? 80 : k === 2 ? 95 : 60) * D2R)), L[ji]);
    }
    const tax = unit(sub(J[j[`${s}_hand_middle_1`]], J[j[`${s}_hand`]]));
    for (let k = 1; k <= 3; k++) { const ji = j[`${s}_hand_thumb_${k}`]; L[ji] = mul3(axisAngle(scl(tax, -sgn * v * 25 * D2R)), L[ji]); }
  },
};

function buildPanel() {
  PANEL = {pose: poseGroups(), body: bodyGroups()};
  const root = $('panel'), tabs = root.querySelector('.ptabs'), pbody = root.querySelector('.pbody');
  PANEL.face = FACE_PANEL.expression;
  const TABS = {pose: 'Pose', face: 'Face', body: 'Body', effects: 'Effects'};
  const sliders = [];
  let modeButtons = null, faceModeButtons = null;
  for (const t of Object.keys(TABS)) {
    const b = document.createElement('button');
    b.className = 'ptab'; b.dataset.tab = t;
    const count = t === 'effects' ? 6 : PANEL[t].reduce((a, g) => a + g.items.length, 0);
    b.innerHTML = `${TABS[t]} <span class="pcount">${count}</span>`;
    b.onclick = () => show(t);
    tabs.appendChild(b);
    const page = document.createElement('div'); page.className = 'ppage'; page.dataset.tab = t;
    if (t === 'pose') {
      const head = document.createElement('div'); head.className = 'phead';
      head.innerHTML = `<div class="pseg"><button data-mode="track">Tracked</button><button data-mode="add">Add</button><button data-mode="override">Override</button></div><button class="preset">Reset</button>`;
      page.appendChild(head);
      const help = document.createElement('div'); help.className = 'phelp';
      help.textContent = 'Tracked pose, plus or instead of these joint rotations (degrees). Override starts from the rest pose.';
      page.appendChild(help);
      modeButtons = head.querySelectorAll('[data-mode]');
      modeButtons.forEach((x) => (x.onclick = () => setMode(x.dataset.mode)));
      head.querySelector('.preset').onclick = () => sliders.filter((x) => x.tab === 'pose').forEach((x) => x.set(0));
    } else if (t === 'face') {
      const head = document.createElement('div'); head.className = 'phead';
      head.innerHTML = `<div class="pseg"><button data-fmode="track">Tracked</button><button data-fmode="add">Add</button><button data-fmode="override">Override</button></div><button class="preset">Reset</button>`;
      page.appendChild(head);
      const help = document.createElement('div'); help.className = 'phelp';
      help.innerHTML = 'Tracked expression, plus or instead of these named blendshapes. Needs <b>Face</b> on for tracking.';
      page.appendChild(help);
      const ex = document.createElement('div'); ex.className = 'pcard';
      ex.innerHTML = `<div class="prow"><label title="Multiply the tracked expression">Exaggerate face</label><input type="range" min="0" max="3" step="0.01" value="1" id="pFaceGain"><output>×1.00</output></div>
        <div class="prow"><label title="Keep lips and cheeks outside the teeth and tongue (GNM's mouth collision test). Untick to compare.">Teeth & tongue behind lips</label><input type="checkbox" id="pCollide" checked><span></span></div>
        <div class="prow"><label title="Lips that almost touch are pulled shut, as in GNM's own fitter (sticky lips). Untick to compare.">Sticky lips</label><input type="checkbox" id="pSticky" checked><span></span></div>`;
      page.appendChild(ex);
      faceModeButtons = head.querySelectorAll('[data-fmode]');
      faceModeButtons.forEach((x) => (x.onclick = () => setFaceMode(x.dataset.fmode)));
      head.querySelector('.preset').onclick = () => sliders.filter((x) => x.tab === 'face').forEach((x) => x.set(0));
    } else if (t === 'body') {
      const head = document.createElement('div'); head.className = 'phead';
      head.innerHTML = `<span class="phelp" style="margin:0">GNM Body shape components</span><span><button class="preset" id="pRandom" title="A random plausible body">Random</button> <button class="preset">Reset</button></span>`;
      page.appendChild(head);
      head.querySelectorAll('.preset')[1].onclick = () => sliders.filter((x) => x.tab === 'body').forEach((x) => x.set(0, true));
      head.querySelector('#pRandom').onclick = () => {
        const g = () => { let u = 0; for (let i = 0; i < 6; i++) u += Math.random(); return (u - 3) * Math.SQRT2; };
        sliders.filter((x) => x.tab === 'body').forEach((x) => x.set(Math.round(Math.max(-2.5, Math.min(2.5, g())) * 100) / 100, true));
        manip.identityDirty = true; redrawIfIdle();
      };
    } else {
      page.innerHTML = `<div class="phelp">Change how the tracked body moves. These affect the 3D body, the STL and what's sent to apps.</div>
        <div class="pcard">
          <div class="prow"><label title="Multiply all tracked joint rotations">Exaggerate</label><input type="range" min="0" max="2" step="0.01" value="1" id="pGain"><output>×1.00</output></div>
          <div class="prow"><label title="Smooth the tracked body, hands and face over time: steadier, but it trails fast movements. Off by default.">Smoothing on</label><input type="checkbox" id="pSmoothOn"><span></span></div>
          <div class="prow"><label title="When smoothing is on: lower = smoother but slower to follow">Smoothing amount</label><input type="range" min="0" max="1" step="0.01" value="0.5" id="pSmooth"><output>0.50</output></div>
          <div class="prow"><label title="Swap left and right, like a mirror image">Mirror left ↔ right</label><input type="checkbox" id="pMirror"><span></span></div>
          <div class="prow"><label title="Hold the current tracked pose">Freeze pose</label><input type="checkbox" id="pFreeze"><span></span></div>
          <div class="prow"><label title="Move the 3D body around the floor as you move in front of the camera">Walk around</label><input type="checkbox" id="pFollow"><span></span></div>
          <div class="pnote">Walk around uses your position in the picture; press <b>Re-centre</b> to set where the middle is.</div>
          <div class="prow"><label></label><button id="pCentre" class="preset" title="Use where you stand now as the centre">Re-centre</button><span></span></div>
        </div>`;
    }
    if (PANEL[t]) for (const g of PANEL[t]) {
      const card = document.createElement('div'); card.className = 'pcard';
      card.innerHTML = `<div class="pgroup">${g.group} <span class="pcount">${g.items.length}</span></div>${g.note ? `<div class="phelp" style="margin:0 0 3px">${g.note}</div>` : ''}`;
      for (const it of g.items) {
        const row = document.createElement('div'); row.className = 'prow';
        const isPose = t === 'pose' && !it.fist, step = isPose ? 0.5 : 0.01;
        row.innerHTML = `<label title="${it.label}">${it.label}</label><input type="range" min="${it.min}" max="${it.max}" step="${step}" value="0"><output>0</output>`;
        const inp = row.querySelector('input'), outp = row.querySelector('output');
        const fmtv = (v) => (isPose ? `${v > 0 ? '+' : ''}${v.toFixed(0)}°` : `${v > 0 && it.min < 0 ? '+' : ''}${v.toFixed(2)}`);
        const set = (v, quiet) => {
          manip.values[it.id] = v; inp.value = v; outp.textContent = v ? fmtv(v) : (isPose ? '0°' : '0');
          outp.classList.toggle('on', v !== 0);
          if (t === 'pose' && v !== 0 && manip.mode === 'track') setMode('add');   // touching a slider switches to Add
          if (t === 'face' && v !== 0 && manip.faceMode === 'track') setFaceMode('add');
          if (t === 'body') manip.identityDirty = true;
          if (!quiet) redrawIfIdle();
        };
        inp.oninput = () => set(Number(inp.value));
        inp.ondblclick = () => set(0);
        sliders.push({tab: t, set});
        osc.add({address: `${t}/${it.id}`, label: it.label, group: `Panel: ${TABS[t]} · ${g.group}`, type: 'float', min: it.min, max: it.max,
          unit: isPose ? 'degrees' : undefined, get: () => manip.values[it.id] || 0, set: (v) => set(v)});
        card.appendChild(row);
      }
      page.appendChild(card);
    }
    pbody.appendChild(page);
  }
  function setMode(m) {
    manip.mode = m;
    modeButtons.forEach((b) => b.classList.toggle('sel', b.dataset.mode === m));
    root.querySelector('.ptab[data-tab="pose"]').classList.toggle('active-mode', m !== 'track');
    redrawIfIdle();
  }
  function setFaceMode(m) {
    manip.faceMode = m;
    faceModeButtons.forEach((b) => b.classList.toggle('sel', b.dataset.fmode === m));
    root.querySelector('.ptab[data-tab="face"]').classList.toggle('active-mode', m !== 'track' || manip.faceGain !== 1);
    redrawIfIdle();
  }
  function show(t) {
    root.querySelectorAll('.ptab').forEach((b) => b.classList.toggle('sel', b.dataset.tab === t));
    root.querySelectorAll('.ppage').forEach((p) => (p.hidden = p.dataset.tab !== t));
  }
  setMode('track'); setFaceMode('track'); show('pose');
  const modes = ['track', 'add', 'override'];
  osc.add({address: 'pose/mode', label: 'Pose mode', group: 'Panel: Pose', type: 'enum', options: modes, get: () => manip.mode, set: setMode});
  osc.add({address: 'pose/reset', label: 'Reset pose sliders', group: 'Panel: Pose', type: 'trigger', run: () => sliders.filter((x) => x.tab === 'pose').forEach((x) => x.set(0))});
  osc.add({address: 'face/mode', label: 'Face mode', group: 'Panel: Face', type: 'enum', options: modes, get: () => manip.faceMode, set: setFaceMode});
  osc.add({address: 'face/reset', label: 'Reset face sliders', group: 'Panel: Face', type: 'trigger', run: () => sliders.filter((x) => x.tab === 'face').forEach((x) => x.set(0))});
  osc.add({address: 'body/reset', label: 'Reset body shape', group: 'Panel: Body', type: 'trigger', run: () => { sliders.filter((x) => x.tab === 'body').forEach((x) => x.set(0, true)); manip.identityDirty = true; redrawIfIdle(); }});
  osc.button('pRandom', 'body/random', 'Random body shape', 'Panel: Body');
  $('pFaceGain').oninput = (e) => { manip.faceGain = Number(e.target.value); e.target.nextElementSibling.textContent = `×${manip.faceGain.toFixed(2)}`; setFaceMode(manip.faceMode); };
  $('pCollide').checked = Face.fit.collide;
  $('pCollide').onchange = (e) => { Face.fit.collide = e.target.checked; };
  $('pSticky').checked = Face.fit.sticky;
  $('pSticky').onchange = (e) => { Face.fit.sticky = e.target.checked; };
  $('pFaceGain').ondblclick = (e) => { e.target.value = 1; e.target.oninput(e); };
  const effectsDot = () => root.querySelector('.ptab[data-tab="effects"]').classList.toggle('active-mode', manip.gain !== 1 || manip.mirror || !!manip.frozen || manip.follow);
  $('pGain').oninput = (e) => { manip.gain = Number(e.target.value); e.target.nextElementSibling.textContent = `×${manip.gain.toFixed(2)}`; effectsDot(); redrawIfIdle(); };
  $('pGain').ondblclick = (e) => { e.target.value = 1; e.target.oninput(e); };
  $('pSmooth').oninput = (e) => { manip.smooth = Number(e.target.value) * 2; e.target.nextElementSibling.textContent = Number(e.target.value).toFixed(2); tracking.setSmoothing(manip.smooth); };
  $('pSmoothOn').checked = SMOOTH;
  $('pSmoothOn').onchange = (e) => { SMOOTH = e.target.checked; tracking.reset(); face.smoothExpr?.reset(); face.smoothRot?.reset(); face.smoothPos?.reset(); };
  $('pSmooth').ondblclick = (e) => { e.target.value = 0.5; e.target.oninput(e); };
  $('pMirror').onchange = (e) => { manip.mirror = e.target.checked; effectsDot(); redrawIfIdle(); };
  $('pFreeze').onchange = (e) => {
    manip.frozen = e.target.checked && view.tracked ? {L: view.tracked.map((R) => R.slice()), move: view.move.slice(), e: view.faceE ? Float64Array.from(view.faceE) : null, R: view.faceR ? view.faceR.slice() : null} : null;
    if (e.target.checked && !manip.frozen) e.target.checked = false;
    effectsDot();
  };
  $('pFollow').onchange = (e) => { manip.follow = e.target.checked; effectsDot(); redrawIfIdle(); };
  $('pCentre').onclick = () => { tracking.centre = null; };
  $('pResetAll').onclick = () => {
    sliders.forEach((x) => x.set(0, true)); manip.identityDirty = true;
    setMode('track'); setFaceMode('track');
    $('pFaceGain').value = 1; $('pFaceGain').oninput({target: $('pFaceGain')});
    $('pGain').value = 1; $('pGain').oninput({target: $('pGain')});
    for (const id of ['pMirror', 'pFreeze', 'pFollow']) { $(id).checked = false; $(id).onchange({target: $(id)}); }
    redrawIfIdle();
  };
}
// OSC in: everything in the page can be set from other apps (via the relay)
function setupOsc() {
  const F = 'Panel: Face', E = 'Panel: Effects';
  osc.input('pFaceGain', 'face/exaggerate', 'Exaggerate face', F);
  osc.input('pCollide', 'tracking/collide', 'Teeth & tongue behind lips (mouth collisions)', 'Tracking');
  osc.input('pSticky', 'tracking/sticky', 'Sticky lips', 'Tracking');
  osc.input('pGain', 'effects/exaggerate', 'Exaggerate body (multiply joint rotations)', E);
  osc.input('pSmoothOn', 'effects/smoothing_on', 'Smoothing on (off by default: no lag)', E);
  osc.input('pSmooth', 'effects/smoothing', 'Smoothing amount when on (lower = smoother)', E);
  osc.input('pMirror', 'effects/mirror', 'Mirror left / right', E);
  osc.input('pFreeze', 'effects/freeze', 'Freeze pose', E);
  osc.input('pFollow', 'effects/walk_around', 'Walk around', E);
  osc.button('pCentre', 'effects/recentre', 'Re-centre', E);
  osc.button('pResetAll', 'panel/reset', 'Reset the whole panel', 'Panel');
  const T = 'Tracking';
  osc.input('tFace', 'tracking/face', 'Track the face', T);
  osc.input('tHands', 'tracking/hands', 'Track the hands', T);
  osc.input('tLockLegs', 'tracking/lock_legs', 'Lock legs', T);
  osc.input('modelSelect', 'tracking/pose_model', 'Pose model', T);
  osc.button('btnCalib', 'tracking/recalibrate', 'Learn my face/body again', T);
  const tune = (name, key, label, min, max, note) => osc.add({address: `tracking/${name}`, label, group: 'Tracking (advanced)', type: 'float', min, max, note,
    get: () => Face.tune[key], set: (v) => { Face.tune[key] = v; }});
  tune('mouth_weight', 'mouthW', 'Extra weight on lip & teeth landmarks', 0, 10);
  tune('sticky_gap', 'stickyGap', 'Sticky lips: close gaps below (mm)', 0, 5);
  tune('sticky_weight', 'stickyW', 'Sticky lips strength', 0, 10);
  tune('collide_weight', 'collideW', 'Mouth collision strength', 0, 30);
  tune('tongue_reg', 'tongueReg', 'Tongue calmness', 0, 0.01, 'higher = the tongue moves less');
  tune('damp', 'damp', 'Face expression damping', 0, 0.01);
  tune('tongue_gap', 'tongueGap', 'Tongue: lips must be this far apart', 0, 0.05);
  tune('tongue_sig_start', 'tongueSig0', 'Tongue: tip uncertainty where it starts to count as out', 0.5, 3, 'x the median; hidden is ~0.7');
  tune('tongue_sig_full', 'tongueSig1', 'Tongue: tip uncertainty where it is fully out', 0.5, 5, 'x the median; out is 1.5-5');
  tune('tongue_past_start', 'tonguePast0', 'Tongue: start letting it out when the tip is this far past the lower lip', -0.03, 0.05);
  tune('tongue_past_full', 'tonguePast1', 'Tongue: fully free when the tip is this far past the lower lip', -0.02, 0.08);
  const V = 'View';
  osc.input('tLandmarks', 'view/points', 'Show landmark points', V);
  osc.input('tMesh', 'view/mesh_on_video', 'Show mesh on video', V);
  osc.input('tPanel', 'view/body', 'Show 3D body', V);
  osc.input('tMirror', 'view/mirror', 'Mirror', V);
  osc.input('tSide', 'view/panel', 'Show the control panel', V);
  const ov = (k, label, min, max, unit) => osc.add({address: `view/${k}`, label, group: V, type: 'float', min, max, unit,
    get: () => orbit[k], set: (v) => { orbit[k] = v; orbit.clamp(); orbit.kick(); }});
  ov('yaw', '3D view: turn', -180, 180, 'degrees'); ov('pitch', '3D view: tilt', -85, 85, 'degrees'); ov('zoom', '3D view: zoom', 0.3, 8);
  osc.add({address: 'view/turntable', label: '3D view: turntable', group: V, type: 'bool', get: () => !!orbit.turntable, set: (v) => { orbit.turntable = v; orbit.kick(); }});
  osc.add({address: 'view/face_closeup', label: '3D view: face close-up', group: V, type: 'bool', get: () => !!orbit.faceView,
    set: (v) => { if (!!orbit.faceView !== v) $('btnFaceView').click(); }});
  osc.add({address: 'view/reset', label: '3D view: reset camera', group: V, type: 'trigger', run: () => orbit.reset()});
  osc.button('btnCam', 'source/webcam', 'Start the webcam', 'Source');
  const X = 'Export';
  osc.button('btnShot', 'export/image', 'Save an image', X);
  osc.input('stlHeight', 'export/stl_height', 'STL height (mm)', X, {type: 'float', min: 20, max: 2000});
  osc.input('stlBase', 'export/stl_base', 'STL base', X);
  osc.input('stlEyes', 'export/stl_eyes', 'STL eyes', X);
  osc.button('stlGo', 'export/stl', 'Export STL (downloads a file)', X);
  $('oscCount').textContent = `${osc.params.size} addresses`;
  $('oscMap').onclick = () => osc.download();
  osc.onMessage = (address, args, ok) => {
    const el = $('oscLast');
    el.textContent = `${ok ? '✓' : '✗ unknown'} ${address} ${args.map((a) => (typeof a === 'number' ? Math.round(a * 1000) / 1000 : a)).join(' ')}`;
    el.className = ok ? 'ostatus ok' : 'ostatus';
  };
}
const live = () => state.running && !video.paused && !video.ended && video.readyState >= 2;
function redrawIfIdle() { if (!live() && renderer.gl) orbit.kick(); }

// --------------------------------------------------------------------------
// VMC protocol (humanoid bones, relative to a T-pose, Unity axes)
// --------------------------------------------------------------------------
const VMC = {
  map: null,
  init() {
    const j = body.index, map = [];
    const add = (gnm, unity, child, tdir) => map.push({j: j[gnm], unity, child: child ? j[child] : -1, tdir});
    add('hips', 'Hips'); add('spine_1', 'Spine'); add('spine_2', 'Chest'); add('spine_3', 'UpperChest');
    add('neck', 'Neck'); add('head', 'Head'); add('left_eye', 'LeftEye'); add('right_eye', 'RightEye');
    for (const [s, S, sg] of SIDES) {
      add(`${s}_shoulder`, `${S}Shoulder`, `${s}_arm`, [sg, 0, 0]);
      add(`${s}_arm`, `${S}UpperArm`, `${s}_elbow`, [sg, 0, 0]);
      add(`${s}_elbow`, `${S}LowerArm`, `${s}_hand`, [sg, 0, 0]);
      add(`${s}_hand`, `${S}Hand`, `${s}_hand_middle_1`, [sg, 0, 0]);
      for (const [f, U] of [['thumb', 'Thumb'], ['index', 'Index'], ['middle', 'Middle'], ['ring', 'Ring'], ['pinky', 'Little']]) {
        ['Proximal', 'Intermediate', 'Distal'].forEach((p, k) => add(`${s}_hand_${f}_${k + 1}`, `${S}${U}${p}`, `${s}_hand_${f}_${k + 2}`, f === 'thumb' ? null : [sg, 0, 0]));
      }
      add(`${s}_leg`, `${S}UpperLeg`, `${s}_knee`, [0, -1, 0]);
      add(`${s}_knee`, `${S}LowerLeg`, `${s}_foot`, [0, -1, 0]);
      add(`${s}_foot`, `${S}Foot`); add(`${s}_toe_base`, `${S}Toes`);
    }
    this.map = map;
    this.update();
  },
  update() {   // A_j: rotation taking the T-pose bone onto GNM's rest (A-pose) bone
    const J = body.J;
    for (const m of this.map) m.A = m.child >= 0 && m.tdir ? rotBetween(unit(m.tdir), unit(sub(J[m.child], J[m.j]))) : I3();
    const idx = new Map(this.map.map((m, i) => [m.j, i]));
    for (const m of this.map) {   // nearest mapped ancestor
      let p = body.parents[m.j];
      while (p >= 0 && !idx.has(p)) p = body.parents[p];
      m.parent = p >= 0 ? idx.get(p) : -1;
      // bone offset as it is in the T-pose (undo the parent's A-pose rotation)
      m.offset = p >= 0 ? mv3(tr3(this.map[m.parent].A), sub(J[m.j], J[p])) : J[m.j];
    }
  },
  // G: global joint rotations (GNM rest-relative); returns [[name, px,py,pz, qx,qy,qz,qw], ...]
  bones(G, fingers) {
    const W = this.map.map((m) => mul3(G[m.j], m.A));
    const out = [];
    this.map.forEach((m, i) => {
      if (!fingers && /Thumb|Index|Middle|Ring|Little/.test(m.unity)) return;
      const Lr = m.parent >= 0 ? mul3(tr3(W[m.parent]), W[i]) : W[i];
      const [w, x, y, z] = rotToQuat(Lr), o = m.offset;
      out.push([m.unity, -o[0], o[1], o[2], x, -y, -z, w].map((v) => (typeof v === 'number' ? Math.round(v * 1e5) / 1e5 : v)));
    });
    return out;
  },
};

// --------------------------------------------------------------------------
// Sending to other apps: WebSocket to the local relay
// --------------------------------------------------------------------------
const sender = {
  ws: null, retry: null, lastSent: 0,
  url: params.get('relay') || 'ws://localhost:9982',
  get enabled() { return $('tSend').checked; },
  setStatus(cls, text) { const el = $('sendStatus'); el.className = `pill ${cls}`; el.textContent = text; },
  connect() {
    if (!this.enabled || (this.ws && this.ws.readyState <= 1)) return;
    this.setStatus('wait', 'connecting…');
    let ws;
    try { ws = new WebSocket(this.url); } catch (e) { this.setStatus('off', 'relay not found'); this.schedule(); return; }
    this.ws = ws;
    ws.onopen = () => { this.setStatus('ok', 'connected'); this.pushedSaved = false; };
    ws.onmessage = (ev) => {
      let m; try { m = JSON.parse(ev.data); } catch { return; }
      if (m.type === 'osc') { osc.handle(m.address, m.args || []); return; }
      if (m.type !== 'config') return;
      const saved = outputs.load();
      if (saved && !this.pushedSaved) { this.pushedSaved = true; this.sendConfig(saved); return; }
      outputs.fill(m.config); outputs.status(m.outputs, true);
    };
    ws.onclose = () => { if (this.ws === ws) this.ws = null; if (this.enabled) { this.setStatus('off', 'relay not running'); this.schedule(); } };
    ws.onerror = () => {};
  },
  schedule() { clearTimeout(this.retry); this.retry = setTimeout(() => this.connect(), 2000); },
  toggle() {
    if (this.enabled) {
      this.connect(); $('sendHelp').open = true;
      if (!Face.mapper.m && !this.mapperLoading) this.mapperLoading = Promise.all([fetchBuf('models/openxr_mapper.tflite', 'mapper'), fetchBuf('models/openxr_names.json', 'mapperNames')])
        .then(([m, n]) => Face.mapper.load(m.buffer, new TextDecoder().decode(n))).catch((e) => console.error('blendshape mapper failed', e));
    }
    else { clearTimeout(this.retry); if (this.ws) { const w = this.ws; this.ws = null; w.close(); } this.setStatus('off', 'off'); }
  },
  ready() {
    if (!this.ws || this.ws.readyState !== 1) return false;
    const fps = Math.max(1, Number(document.querySelector('[data-k="rate.fps"]').value) || 60);
    const now = performance.now();
    if (now - this.lastSent < 1000 / fps - 2) return false;
    this.lastSent = now; return true;
  },
  send(msg) { if (this.ws && this.ws.readyState === 1) this.ws.send(JSON.stringify(msg)); },
  sendConfig(cfg) { if (this.ws && this.ws.readyState === 1) { this.ws.send(JSON.stringify({type: 'config', config: cfg})); return true; } return false; },
};
const outputs = {
  KEY: 'gnm-full-tracker-outputs',
  fields() { return document.querySelectorAll('#outMenu [data-k]'); },
  read() {
    const cfg = {};
    for (const el of this.fields()) {
      const [g, k] = el.dataset.k.split('.');
      cfg[g] = cfg[g] || {};
      cfg[g][k] = el.type === 'checkbox' ? el.checked : el.type === 'number' ? Number(el.value) : el.value.trim();
    }
    return cfg;
  },
  fill(cfg) {
    for (const el of this.fields()) {
      const [g, k] = el.dataset.k.split('.'); const v = cfg?.[g]?.[k];
      if (v === undefined) continue;
      if (el.type === 'checkbox') el.checked = !!v; else el.value = v;
    }
  },
  load() { try { return JSON.parse(localStorage.getItem(this.KEY) || 'null'); } catch { return null; } },
  save(cfg) { try { localStorage.setItem(this.KEY, JSON.stringify(cfg)); } catch {} },
  status(lines, ok) { const el = $('outStatus'); el.textContent = Array.isArray(lines) ? lines.join('\n') : lines; el.classList.toggle('ok', !!ok); },
  apply() {
    const cfg = this.read(); this.save(cfg);
    if (!sender.sendConfig(cfg)) this.status('Saved. It will be applied when the relay is connected (tick Send to apps).', false);
  },
  init() {
    const DEFAULTS = {livelink: {on: true, host: '127.0.0.1', port: 11111, subject: 'MaxRandomFace', fps: 30},
      feature: {on: true, host: '127.0.0.1', port: 8339, style: 'max', prefix: '/feature'},
      osc: {on: true, host: '127.0.0.1', port: 8338, faceosc: true, gnm: true},
      invert: {yaw: false, pitch: false, roll: false},
      vmc: {on: true, host: '127.0.0.1', port: 39539, fingers: true, root: false},
      body: {on: true, host: '127.0.0.1', port: 8340, prefix: '/body', rot: true, euler: false, pos: false, landmarks: false},
      udp: {on: false, host: '127.0.0.1', port: 9002, face: true, body: true}, rate: {fps: 60}};
    this.fill(DEFAULTS); const saved = this.load(); if (saved) this.fill(saved);
    let timer = null;
    for (const el of this.fields()) el.addEventListener(el.tagName === 'INPUT' && el.type !== 'checkbox' ? 'input' : 'change', () => {
      if (el.dataset.k === 'feature.style') { const pre = document.querySelector('[data-k="feature.prefix"]'); pre.value = el.value === 'max' ? '/feature' : '/arkit'; }
      clearTimeout(timer); timer = setTimeout(() => this.apply(), 400);
    });
    $('btnOut').onclick = (e) => { e.stopPropagation(); $('outMenu').hidden = !$('outMenu').hidden; $('stlMenu').hidden = true; };
    $('outMenu').addEventListener('click', (e) => e.stopPropagation());
    document.addEventListener('click', () => { $('outMenu').hidden = true; });
  },
};
outputs.init();
$('tSend').addEventListener('change', () => sender.toggle());

// --------------------------------------------------------------------------
// Tracking: landmarks -> smoothed GNM-axis points -> retargeted rotations
// --------------------------------------------------------------------------
// smoothing of the tracked body, hands and face: off by default (no lag); ?smooth=1 or the Effects switch turns it on
let SMOOTH = new URLSearchParams(location.search).get('smooth') === '1';
const smoothed = (flt, x, dt) => (SMOOTH ? flt.filter(x, dt) : Float64Array.from(x));
const tracking = {
  world: new OneEuro(1.2, 2.0), image: new OneEuro(1.2, 0.02),
  hands: {left: new OneEuro(1.5, 2.0), right: new OneEuro(1.5, 2.0)},
  handImg: {left: null, right: null},
  centre: null,
  setSmoothing(s) {   // s: 0 (smooth) .. 2 (responsive); 1 = default
    const mc = 0.3 * Math.pow(4, s);
    this.world.mc = mc; this.image.mc = mc;
    this.hands.left.mc = this.hands.right.mc = mc * 1.25;
  },
  reset() { this.world.reset(); this.image.reset(); this.hands.left.reset(); this.hands.right.reset(); },
};
function toGnm(p) { return [p.x, -p.y, -p.z]; }

// face tracking (GNM Face Tracker pipeline), seeded from the body's head points
const face = {ready: false, loading: null, smoothExpr: null, smoothRot: null, smoothPos: null, lastOk: 0, pred: null,
  get on() { return $('tFace').checked; }};
function faceRoiFromPose(il) {
  const P = (i) => [il[i].x * state.w, il[i].y * state.h];
  let cx = 0, cy = 0;
  for (let i = 0; i <= 10; i++) { const [x, y] = P(i); cx += x / 11; cy += y / 11; }
  const ear = Math.hypot(P(7)[0] - P(8)[0], P(7)[1] - P(8)[1]), eye = Math.hypot(P(2)[0] - P(5)[0], P(2)[1] - P(5)[1]);
  const size = Math.max(48, 1.9 * Math.max(ear, 2.6 * eye));
  return {x: cx - size / 2, y: cy - size / 2 + 0.05 * size, size};
}
async function loadFace() {
  if (face.ready) return;
  if (!face.loading) face.loading = (async () => {
    const total = Object.values(FACE_FILES).reduce((a, f) => a + f[1], 0);
    const timer = setInterval(() => {
      const got = Object.entries(loaded).filter(([k]) => k.startsWith('face-')).reduce((a, [, v]) => a + v, 0);
      $('iFace').textContent = `loading ${Math.round(100 * got / total)}%`;
    }, 300);
    try {
      const bufs = {};
      await Promise.all(Object.entries(FACE_FILES).map(async ([k, [url]]) => { bufs[k] = (await fetchBuf(url, `face-${k}`)).buffer; }));
      $('iFace').textContent = 'starting…';
      Face.setupHead(bufs);
      Face.fit.init();
      Face.fit.setCamera(state.w, state.h);
      renderer.initExpressions();
      await Face.initModel(bufs.tflite);
      face.smoothExpr = new OneEuro(2.0, 0.25); face.smoothRot = new Face.RotSmoother(1.2, 0.6); face.smoothPos = new OneEuro(1.2, 4.0);
      face.ready = true;
      $('iFace').textContent = `on · ${Face.backend()}`;
      $('btnCalib').disabled = false;
      redrawIfIdle();
    } finally { clearInterval(timer); }
  })();
  await face.loading;
}
// one face step on the current frame; returns true when the face is tracked
async function faceStep(il, dt) {
  const T = Face.tracker, fit = Face.fit;
  if (!T.roi) T.roi = faceRoiFromPose(il);
  const pred = await T.step(frameCanvas, state.w, state.h);
  let ok = false;
  if (pred) { ok = fit.step(pred.pts, true, pred.sig); if (!ok) T.roi = null; }
  if (ok) {
    face.pred = pred; face.lastOk = performance.now();
    view.faceE = Float64Array.from(SMOOTH ? face.smoothExpr.filter(fit.full(), dt) : fit.full());   // face + tongue
    view.faceR = SMOOTH ? face.smoothRot.filter(fit.R, dt) : fit.R.slice();
    view.faceT = Array.from(SMOOTH ? face.smoothPos.filter(fit.t, dt) : fit.t);
    stats.faceTracked++;
  } else if (performance.now() - face.lastOk > HOLD_MS) {
    fit.reset(); face.smoothExpr.reset(); face.smoothRot.reset(); face.smoothPos.reset();
    view.faceE = null; view.faceR = null; face.pred = null;
  }
  return ok;
}

// solve the camera translation that puts the posed model over the 2D landmarks
const OVERLAY_PAIRS = [['left_arm', 11], ['right_arm', 12], ['left_elbow', 13], ['right_elbow', 14], ['left_hand', 15], ['right_hand', 16],
  ['left_leg', 23], ['right_leg', 24], ['left_knee', 25], ['right_knee', 26], ['left_foot', 27], ['right_foot', 28]];
function solveTranslation(P, img, vis, cam) {
  const A = [0, 0, 0, 0, 0, 0, 0, 0, 0], b = [0, 0, 0];
  for (const [n, li] of OVERLAY_PAIRS) {
    const w = Math.max(0, vis[li] - 0.3); if (!w) continue;
    const p = P[body.index[n]], X = p[0], Y = -p[1], Z = -p[2];
    const a = (img[2 * li] - cam.cx) / cam.f, c = (img[2 * li + 1] - cam.cy) / cam.f;
    for (const [r, rhs] of [[[1, 0, -a], a * Z - X], [[0, 1, -c], c * Z - Y]]) {
      for (let i = 0; i < 3; i++) { b[i] += w * r[i] * rhs; for (let k = 0; k < 3; k++) A[3 * i + k] += w * r[i] * r[k]; }
    }
  }
  A[0] += 1e-6; A[4] += 1e-6; A[8] += 1e-6;
  const det = A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * A[7] - A[4] * A[6]);
  if (Math.abs(det) < 1e-9) return null;
  const inv = [A[4] * A[8] - A[5] * A[7], A[2] * A[7] - A[1] * A[8], A[1] * A[5] - A[2] * A[4],
    A[5] * A[6] - A[3] * A[8], A[0] * A[8] - A[2] * A[6], A[2] * A[3] - A[0] * A[5],
    A[3] * A[7] - A[4] * A[6], A[1] * A[6] - A[0] * A[7], A[0] * A[4] - A[1] * A[3]].map((v) => v / det);
  const t = mv3(inv, b);
  return t[2] > 0.3 ? t : null;
}

// --------------------------------------------------------------------------
// UI + main loop
// --------------------------------------------------------------------------
const video = $('video'), lmCanvas = $('lmCanvas'), lmCtx = lmCanvas.getContext('2d');
const frameCanvas = $('frameCanvas'), frameCtx = frameCanvas.getContext('2d');
const stage = $('stage');
const state = {running: false, w: 1280, h: 720, lastT: 0, fps: 0, stream: null, lastTs: 0, src: ''};
const view = {tracked: null, time: 0, img: null, vis: null, handsImg: {}, t: null, move: [0, 0, 0], floor: 0};
const stats = {frames: 0, tracked: 0, poseMs: [], handMs: [], faceMs: [], faceTracked: 0, conf: [], hands: 0};
let pendingSend = null;
window.__gnmBody = {stats, view, manip, tracking, face, Face, osc, get body() { return body; }, get retarget() { return retarget; }, VMC, sender};

function camK() { const fov = Number(params.get('fov')) || 60; const f = 0.5 * state.w / Math.tan(fov * D2R / 2); return {f, cx: state.w / 2, cy: state.h / 2, W: state.w, H: state.h}; }

function applyToggles() {
  stage.classList.toggle('nopanel', !$('tPanel').checked);
  $('work').classList.toggle('nopanel', !$('tSide').checked);
  const m = $('tMirror').checked;
  frameCanvas.classList.toggle('mirror', m); lmCanvas.classList.toggle('mirror', m);
  redrawIfIdle();
}
for (const id of ['tPanel', 'tMirror', 'tSide', 'tLockLegs']) $(id).addEventListener('change', applyToggles);
$('tHands').addEventListener('change', async () => {
  if ($('tHands').checked) { try { await loadHands(); } catch (e) { console.error(e); $('iHands').textContent = 'failed'; $('tHands').checked = false; } }
  else $('iHands').textContent = 'off';
});
$('modelSelect').addEventListener('change', async (e) => {
  const was = state.running; state.paused = true;
  try { await loadPose(e.target.value); tracking.reset(); } catch (err) { console.error(err); }
  state.paused = false; if (was && !state.running) { state.running = true; loop(); }
});
$('btnShot').onclick = saveImage;
$('btnCalib').onclick = () => { if (face.ready) Face.fit.recalibrate(); };
$('tFace').addEventListener('change', () => { if ($('tFace').checked) loadFace().catch((e) => { console.error(e); $('iFace').textContent = 'failed'; }); else $('iFace').textContent = 'off'; redrawIfIdle(); });
$('btnFaceView').onclick = (e) => { e.stopPropagation(); orbit.faceView = !orbit.faceView; $('btnFaceView').textContent = orbit.faceView ? 'Whole body' : 'Face close-up'; orbit.kick(); };

async function startSource(kind, deviceId) {
  stopSource();
  try {
    if (kind === 'cam') {
      state.stream = await navigator.mediaDevices.getUserMedia({video: {width: {ideal: 1280}, height: {ideal: 720}, ...(deviceId ? {deviceId: {exact: deviceId}} : {})}, audio: false});
      video.srcObject = state.stream; video.loop = false; state.src = 'cam';
      await listCameras();
    } else {
      video.srcObject = null; video.src = kind; video.loop = true; state.src = kind;
    }
    await video.play();
  } catch (e) {
    showError(kind === 'cam'
      ? `Could not open the webcam: ${e.message}\nAllow camera access for this page (the camera icon in the address bar) and try again.`
      : `Could not play the video: ${e.message}`);
    return;
  }
  await new Promise((r) => (video.videoWidth ? r() : video.addEventListener('loadedmetadata', r, {once: true})));
  state.w = video.videoWidth; state.h = video.videoHeight;
  stage.style.setProperty('--ar', `${state.w}/${state.h}`); stage.style.setProperty('--arn', String(state.w / state.h));
  lmCanvas.width = state.w; lmCanvas.height = state.h; frameCanvas.width = state.w; frameCanvas.height = state.h;
  tracking.reset(); tracking.centre = null; view.time = 0;
  if (face.ready) { Face.fit.setCamera(state.w, state.h); Face.fit.reset(); Face.tracker.roi = null; }
  $('btnShot').disabled = false;
  if (!state.running) { state.running = true; loop(); }
}
function stopSource() { if (state.stream) { state.stream.getTracks().forEach((t) => t.stop()); state.stream = null; } }
async function listCameras() {
  const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
  const sel = $('camSelect'), cur = state.stream?.getVideoTracks()[0]?.getSettings().deviceId;
  sel.innerHTML = '';
  devs.forEach((d, i) => { const o = document.createElement('option'); o.value = d.deviceId; o.textContent = d.label || `Camera ${i + 1}`; if (d.deviceId === cur) o.selected = true; sel.appendChild(o); });
  sel.hidden = devs.length < 2;
}
$('camSelect').onchange = (e) => startSource('cam', e.target.value);
$('btnCam').onclick = () => startSource('cam');
$('btnFile').onclick = () => $('fileInput').click();
$('fileInput').onchange = (e) => { const f = e.target.files[0]; if (f) startSource(URL.createObjectURL(f)); };

function showError(msg) {
  $('overlay').classList.remove('hidden');
  $('loadTitle').textContent = 'Something went wrong';
  $('err').textContent = msg;
  document.querySelector('.progress').style.display = 'none';
}
function nextFrame() {
  if ('requestVideoFrameCallback' in video) return new Promise((r) => video.requestVideoFrameCallback(() => r()));
  return new Promise((r) => requestAnimationFrame(() => r()));
}

async function loop() {
  while (state.running) {
    if (state.paused || video.readyState < 2 || video.paused || !mp.pose) { await new Promise((r) => requestAnimationFrame(r)); continue; }
    const t0 = performance.now();
    const dt = state.lastT ? (t0 - state.lastT) / 1000 : 1 / 30;
    state.lastT = t0;
    state.fps = state.fps ? 0.9 * state.fps + 0.1 / Math.max(dt, 1e-3) : 1 / Math.max(dt, 1e-3);
    let ts = Math.max(state.lastTs + 1, Math.round(t0)); state.lastTs = ts;
    let res = null, hres = null, poseMs = 0, handMs = 0, faceMs = 0, faceOk = false;
    frameCtx.drawImage(video, 0, 0, state.w, state.h);
    try {
      res = mp.pose.detectForVideo(frameCanvas, ts);
      poseMs = performance.now() - t0;
      if ($('tHands').checked && mp.hands && res.landmarks.length) {
        const t1 = performance.now(); hres = mp.hands.detectForVideo(frameCanvas, ts); handMs = performance.now() - t1;
      }
      if (face.ready && face.on && res.landmarks.length) {
        const t2 = performance.now(); faceOk = await faceStep(res.landmarks[0], dt); faceMs = performance.now() - t2;
      } else if (face.ready && (!face.on || !res.landmarks.length)) { view.faceE = null; view.faceR = null; face.pred = null; Face.tracker.roi = null; }
    } catch (e) { console.error(e); showError(String(e.stack || e)); state.running = false; break; }
    stats.frames++; if (faceOk) stats.faceMs.push(faceMs);
    const ok = !!res?.landmarks?.length;
    if (ok) {
      stats.tracked++; stats.poseMs.push(poseMs); if (hres) stats.handMs.push(handMs);
      process(res, hres, dt);
    } else if (view.tracked && performance.now() - view.time > HOLD_MS) {
      tracking.reset(); view.lost = true;
    }
    draw(ok);
    $('iFps').textContent = `${state.fps.toFixed(1)} fps`;
    $('iLm').textContent = ok ? `${poseMs.toFixed(0)} ms` : 'no person';
    if ($('tHands').checked && mp.hands) $('iHands').textContent = hres ? `${hres.landmarks.length} · ${handMs.toFixed(0)} ms` : '0';
    if (face.ready) $('iFace').textContent = !face.on ? 'off' : faceOk ? `${faceMs.toFixed(0)} ms${Face.fit.calib < Face.CALIB_FRAMES ? ` · learning ${Face.fit.calib}/${Face.CALIB_FRAMES}` : ''}` : 'no face';
    if (pendingSend) { await pendingSend; pendingSend = null; }
    await nextFrame();
  }
}

function process(res, hres, dt) {
  const wl = res.worldLandmarks[0], il = res.landmarks[0];
  const W = new Float64Array(99), vis = new Float64Array(33), img = new Float64Array(66);
  wl.forEach((p, i) => { const g = toGnm(p); W[3 * i] = g[0]; W[3 * i + 1] = g[1]; W[3 * i + 2] = g[2]; });
  il.forEach((p, i) => { vis[i] = p.visibility ?? 1; img[2 * i] = p.x * state.w; img[2 * i + 1] = p.y * state.h; });
  const Ws = smoothed(tracking.world, W, dt), Is = smoothed(tracking.image, img, dt);
  const pts = Array.from({length: 33}, (_, i) => [Ws[3 * i], Ws[3 * i + 1], Ws[3 * i + 2]]);
  // hands: match each detected hand to the nearest pose wrist
  const hands = {}, handsImg = {};
  if (hres && hres.landmarks.length) {
    const used = new Set();
    for (const [s, wi] of [['left', LM.lwr], ['right', LM.rwr]]) {
      let best = -1, bd = 0.12;
      hres.landmarks.forEach((h, k) => { if (used.has(k)) return; const d = Math.hypot(h[0].x - il[wi].x, (h[0].y - il[wi].y) * state.h / state.w); if (d < bd) { bd = d; best = k; } });
      if (best < 0) { tracking.hands[s].reset(); continue; }
      used.add(best);
      const hw = hres.worldLandmarks[best], flat = new Float64Array(63);
      hw.forEach((p, i) => { const g = toGnm(p); flat[3 * i] = g[0]; flat[3 * i + 1] = g[1]; flat[3 * i + 2] = g[2]; });
      const sm = smoothed(tracking.hands[s], flat, dt);
      hands[s] = Array.from({length: 21}, (_, i) => [sm[3 * i], sm[3 * i + 1], sm[3 * i + 2]]);
      handsImg[s] = hres.landmarks[best].map((p) => [p.x * state.w, p.y * state.h]);
    }
    stats.hands += Object.keys(hands).length;
  } else { tracking.hands.left.reset(); tracking.hands.right.reset(); }
  const headG = view.faceR ? mul3(F, view.faceR) : null;   // face tracker's head pose (camera) -> GNM axes
  const L = retarget.solve(pts, vis, hands, {legs: !$('tLockLegs').checked, headG});
  stats.conf.push(retarget.conf);
  view.tracked = L; view.time = performance.now(); view.lost = false;
  view.img = Is; view.vis = vis; view.handsImg = handsImg; view.world = pts;
}

// final pose: tracked (or frozen) -> manipulated -> FK, floor, overlay translation
function computePose() {
  if (manip.identityDirty) { manip.identityDirty = false; setIdentity(manip.identity()); VMC.update(); }
  const tracked = manip.frozen ? manip.frozen.L : view.tracked;
  const L = manip.apply(tracked);
  const {G, P} = body.fk(L);
  view.finalE = manip.expression(manip.frozen ? manip.frozen.e : view.faceE);
  renderer.setExpression(view.finalE);
  // stand on the floor: ankles ~7.8 cm and toes ~1.4 cm above it at rest
  const j = body.index, J = body.J;
  let floor = Infinity;
  for (const s of ['left', 'right']) {
    floor = Math.min(floor, P[j[`${s}_foot`]][1] - (J[j[`${s}_foot`]][1]), P[j[`${s}_toe_base`]][1] - J[j[`${s}_toe_base`]][1]);
  }
  view.floor = view.floor ? view.floor + (floor - view.floor) * 0.35 : floor;
  if (Math.abs(floor - view.floor) > 0.3) view.floor = floor;
  return {L, G, P};
}

function draw(ok) {
  const mirror = $('tMirror').checked;
  lmCtx.clearRect(0, 0, state.w, state.h);
  const dpr = renderer.resize();
  renderer.clear();
  const sr = stage.getBoundingClientRect(), vr = $('videoPane').getBoundingClientRect(), pr = $('panelPane').getBoundingClientRect();
  const toView = (r) => ({x: Math.round((r.left - sr.left) * dpr), y: Math.round((r.top - sr.top) * dpr), w: Math.round(r.width * dpr), h: Math.round(r.height * dpr)});
  const hud = [];
  const pose = computePose();
  const X = body.rigTransforms(pose.L, pose.G, pose.P);
  renderer.setBones(X);
  view.last = {...pose, X};
  const live = ok || (view.tracked && !view.lost);
  // overlay translation + walking position
  const cam = camK();
  if (ok && view.img) {
    const t = solveTranslation(pose.P, view.img, view.vis, cam);
    if (t) {
      view.t = view.t ? view.t.map((v, i) => v + (t[i] - v) * 0.5) : t;
      const pos = [view.t[0], -view.t[1], -view.t[2]];       // GNM axes, camera at the origin
      if (!tracking.centre) tracking.centre = pos.slice();
      view.move = [pos[0] - tracking.centre[0], 0, pos[2] - tracking.centre[2]];
    }
  }
  if (!ok && !live) hud.push(state.src ? 'looking for a person…' : '');
  if (live && ok && $('tLandmarks').checked) drawLandmarks();
  if (face.pred && face.on && $('tLandmarks').checked) {
    const g = lmCtx, pts = face.pred.pts, r = Math.max(1, state.w / 900);
    g.fillStyle = 'rgba(230,244,255,0.85)';
    for (let i = 0; i < 729; i++) g.fillRect(pts[2 * i] - r / 2, pts[2 * i + 1] - r / 2, r, r);
  }
  if (face.ready && face.on && Face.fit.R && Face.fit.calib < Face.CALIB_FRAMES) hud.push(`learning your face ${Face.fit.calib}/${Face.CALIB_FRAMES} – look at the camera`);
  if (manip.frozen) hud.push('frozen');
  const manipulated = manip.mode !== 'track' || manip.gain !== 1 || manip.mirror || !!manip.frozen;
  if (manipulated) hud.push('manipulated');
  if (live && retarget.conf) showConf(retarget.conf);
  // send
  if (sender.enabled && sender.ready()) {
    const found = live || manip.mode === 'override' || !!manip.frozen;
    sender.send(found ? message(pose, manipulated) : {type: 'body', t: Date.now() / 1000, found: false});
    sendFace(manipulated);
  }
  // overlay on the video
  if (live && view.t && $('tMesh').checked && !manip.frozen) renderer.draw(toView(vr), cam, F, view.t, mirror, [0.62, 0.82, 1.0], 0.6);
  // 3D view
  if ($('tPanel').checked) {
    const v = orbit.tick(), sx = mirror ? -1 : 1;
    const Rview = mul3(axisAngle([v.pitch * D2R, 0, 0]), axisAngle([0, -sx * v.yaw * D2R, 0]));
    const R = mul3(Rview, F);
    const fv = orbit.fv += ((orbit.faceView ? 1 : 0) - orbit.fv) * 0.25;   // eased body <-> face framing
    const dist = (3.1 - 2.55 * fv) / v.zoom;
    const move = manip.follow ? (manip.frozen ? manip.frozen.move : view.move) : [0, 0, 0];
    const headY = view.last ? view.last.P[body.index.head][1] - view.floor + 0.06 : 1.6;
    const headP = view.last ? view.last.P[body.index.head] : [0, 0, 0];
    const centre = [move[0] + fv * headP[0], 0.9 + fv * (headY - 0.9), move[2] + fv * headP[2]];
    const shift = [move[0], -view.floor, move[2]];
    const tc = sub([sx * v.panX, v.panY, dist], mv3(R, centre));
    const pcam = {f: 1.4 * state.h, cx: state.w / 2, cy: state.h / 2, W: state.w, H: state.h};
    renderer.drawGrid(toView(pr), pcam, R, tc, mirror);
    renderer.draw(toView(pr), pcam, R, add(tc, mv3(R, shift)), mirror, live || !state.src ? [0.60, 0.79, 0.97] : [0.66, 0.72, 0.80], 1.0);
  }
  $('hud').textContent = hud.join('\n');
}

function message(pose, manipulated) {
  const {L, G, P} = pose, names = M.meta.joints, cfg = outputs.read();
  const rnd = (v, k = 1e5) => Math.round(v * k) / k;
  const shift = [view.move[0], -view.floor, view.move[2]];
  const full = cfg.udp?.on;
  const msg = {type: 'body', t: Date.now() / 1000, found: true, manipulated, names,
    rot: L.map((R) => rotToQuat(R).map((v) => rnd(v))),                       // local rotations, w x y z
    euler: L.map((R) => eulerXYZ(R).map((v) => rnd(v, 100))),                 // degrees
    root: view.move.map((v) => rnd(v)), conf: retarget.conf};
  if (full || cfg.body?.pos) msg.pos = P.map((p) => [rnd(p[0] + shift[0]), rnd(p[1] + shift[1]), rnd(p[2] + shift[2])]);
  if ((full || cfg.body?.landmarks) && view.world) msg.landmarks = view.world.map((p, i) => [rnd(p[0]), rnd(p[1]), rnd(p[2]), rnd(view.vis[i], 1e3)]);
  if (cfg.vmc?.on) msg.vmc = {bones: VMC.bones(G, cfg.vmc.fingers), root: cfg.vmc.root ? [rnd(-view.move[0]), 0, rnd(view.move[2])] : [0, 0, 0]};
  return msg;
}

// face message for the relay: same as the GNM Face Tracker's (Live Link Face, ARKit OSC, FaceOSC)
const FRONT = [1, 0, 0, 0, -1, 0, 0, 0, -1];
function sendFace(manipulated) {
  if (!face.ready || !Face.mapper.m) return;
  const R = manip.frozen?.R || view.faceR, faceLive = !!R && face.on;
  const override = manip.faceMode === 'override';
  if (!faceLive && !override && !manip.frozen?.e) { sender.send({type: 'face', t: Date.now() / 1000, found: false}); return; }
  const Rs = R || FRONT, eu = Face.eulerDeg(Rs), q = Face.faceRotToQuat(Rs);
  const msg = {type: 'face', t: Date.now() / 1000, found: true, yaw: eu.yaw, pitch: eu.pitch, roll: eu.roll,
    rvec: Face.quatToVec(q), quat: q, tvec: view.faceT || [0, 0, 0.6], confidence: face.pred ? 1 / (1 + face.pred.medSigma) : 0,
    image: {w: state.w, h: state.h}, manipulated: manipulated || manip.faceMode !== 'track' || manip.faceGain !== 1};
  if (face.pred) {
    const [x0, y0, x1, y1] = Face.bbox(face.pred.pts);
    msg.face = {x: (x0 + x1) / 2, y: (y0 + y1) / 2, w: x1 - x0, h: y1 - y0, scale: (x1 - x0) / (0.25 * state.w)};
  }
  const tracked = new Float64Array(Face.H.NEr), e = manip.frozen?.e || view.faceE;
  if (e && !override) for (let k = 0; k < e.length; k++) tracked[k] = e[k] * manip.faceGain;
  pendingSend = Face.mapper.blendshapes(tracked).then((bs) => { msg.blendshapes = manip.blendshapesOut(bs); sender.send(msg); })
    .catch((err) => console.warn('blendshape mapping failed', err));
}

function showConf(c) {
  const box = $('confBox');
  const items = [['head', 'Head'], ['leftArm', 'L arm'], ['rightArm', 'R arm'], ['leftHand', 'L hand'], ['rightHand', 'R hand'], ['leftLeg', 'L leg'], ['rightLeg', 'R leg']];
  if (!box.firstChild) box.innerHTML = items.map(([k, l]) => `<span data-k="${k}"><i></i>${l}</span>`).join('');
  for (const [k] of items) { const v = c[k] ?? 0; box.querySelector(`[data-k="${k}"] i`).className = v > 0.8 ? 'on' : v > 0.3 ? 'mid' : ''; }
}

function drawLandmarks() {
  const g = lmCtx, p = view.img, vis = view.vis;
  const lw = Math.max(2, state.w / 450);
  g.lineCap = 'round'; g.lineWidth = lw;
  for (const [a, b] of POSE_CONNECTIONS) {
    if (vis[a] < 0.4 || vis[b] < 0.4) continue;
    const left = (a % 2 === 1 && a > 10) || (b % 2 === 1 && b > 10);
    g.strokeStyle = a <= 10 ? 'rgba(255,255,255,0.75)' : left ? 'rgba(255,190,90,0.9)' : 'rgba(110,190,255,0.9)';
    g.beginPath(); g.moveTo(p[2 * a], p[2 * a + 1]); g.lineTo(p[2 * b], p[2 * b + 1]); g.stroke();
  }
  const r = Math.max(2.5, state.w / 300);
  for (let i = 0; i < 33; i++) {
    if (vis[i] < 0.4) continue;
    g.fillStyle = '#fff'; g.beginPath(); g.arc(p[2 * i], p[2 * i + 1], r, 0, 7); g.fill();
  }
  g.lineWidth = Math.max(1.5, state.w / 700);
  for (const [s, pts] of Object.entries(view.handsImg || {})) {
    g.strokeStyle = s === 'left' ? 'rgba(255,220,150,0.95)' : 'rgba(170,220,255,0.95)';
    g.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) { g.moveTo(pts[a][0], pts[a][1]); g.lineTo(pts[b][0], pts[b][1]); }
    g.stroke();
  }
}

function saveImage() {
  const out = document.createElement('canvas'), gl = $('glCanvas');
  out.width = gl.width; out.height = gl.height;
  const g = out.getContext('2d');
  const sr = stage.getBoundingClientRect(), vr = $('videoPane').getBoundingClientRect(), pr = $('panelPane').getBoundingClientRect();
  const dpr = gl.width / sr.width;
  const vx = (vr.left - sr.left) * dpr, vy = (vr.top - sr.top) * dpr, vw = vr.width * dpr, vh = vr.height * dpr;
  g.fillStyle = '#0b0d10'; g.fillRect(0, 0, out.width, out.height);
  if ($('tPanel').checked) {
    const grd = g.createRadialGradient(0, 0, 0, 0, 0, 1);
    g.fillStyle = '#eef3fa'; g.fillRect((pr.left - sr.left) * dpr, (pr.top - sr.top) * dpr, pr.width * dpr, pr.height * dpr);
  }
  g.save();
  if ($('tMirror').checked) { g.translate(vx + vw, vy); g.scale(-1, 1); g.drawImage(frameCanvas, 0, 0, vw, vh); g.drawImage(lmCanvas, 0, 0, vw, vh); }
  else { g.drawImage(frameCanvas, vx, vy, vw, vh); g.drawImage(lmCanvas, vx, vy, vw, vh); }
  g.restore();
  g.drawImage(gl, 0, 0);
  const a = document.createElement('a');
  a.download = `gnm-full-${Date.now()}.png`; a.href = out.toDataURL('image/png'); a.click();
}

// --------------------------------------------------------------------------
// 3D view controls: mouse / touch / keys (view only, not sent anywhere)
// --------------------------------------------------------------------------
const orbit = {
  yaw: 0, pitch: 8, zoom: 1, panX: 0, panY: 0,
  cur: {yaw: 0, pitch: 8, zoom: 1, panX: 0, panY: 0},
  turntable: false, last: 0, faceView: false, fv: 0,
  reset() { Object.assign(this, {yaw: 0, pitch: 8, zoom: 1, panX: 0, panY: 0}); this.kick(); },
  clamp() { this.pitch = Math.max(-85, Math.min(85, this.pitch)); this.zoom = Math.max(0.3, Math.min(8, this.zoom)); },
  zoomBy(f) { this.zoom *= f; this.clamp(); this.kick(); },
  tick() {
    const now = performance.now(), dt = this.last ? Math.min(0.1, (now - this.last) / 1000) : 0.016;
    this.last = now;
    if (this.turntable) this.yaw += 25 * dt;
    const k = 1 - Math.exp(-dt * 18);
    let moving = this.turntable;
    for (const key of ['yaw', 'pitch', 'zoom', 'panX', 'panY']) {
      const diff = this[key] - this.cur[key];
      this.cur[key] += diff * k;
      if (Math.abs(diff) > (key === 'zoom' ? 1e-4 : key.startsWith('pan') ? 1e-5 : 0.01)) moving = true;
    }
    if (Math.abs((this.faceView ? 1 : 0) - this.fv) > 0.002) moving = true;
    this.moving = moving;
    return this.cur;
  },
  kick() {   // redraw while no video frames are coming in (idle, paused or ended)
    if (live() || this.raf) return;
    const step = () => { this.raf = 0; if (live() || !renderer.gl) return; draw(false); if (this.moving) this.raf = requestAnimationFrame(step); };
    this.raf = requestAnimationFrame(step);
  },
  init() {
    const el = $('panelPane');
    el.tabIndex = 0;
    el.title = 'Drag: rotate · right-drag / Shift-drag: pan · scroll: zoom · double-click: reset\nKeys: arrows rotate, Shift+arrows pan, + / − zoom, 0 or R reset, F front, S side, B back, T turntable';
    const pts = new Map();
    let mode = null, lastX = 0, lastY = 0, pinch0 = 0, zoom0 = 1;
    const unitsPerPx = () => 3.1 / this.zoom / (1.4 * el.clientHeight);
    el.addEventListener('contextmenu', (e) => e.preventDefault());
    el.addEventListener('pointerdown', (e) => {
      if (e.target.closest('button')) return;   // let buttons on the view (Face close-up) get their click
      el.focus({preventScroll: true}); el.setPointerCapture(e.pointerId);
      pts.set(e.pointerId, [e.clientX, e.clientY]);
      if (pts.size === 2) { const [a, b] = [...pts.values()]; pinch0 = Math.hypot(a[0] - b[0], a[1] - b[1]); zoom0 = this.zoom; mode = 'pinch'; }
      else { mode = e.button === 2 || e.button === 1 || e.shiftKey ? 'pan' : 'rotate'; lastX = e.clientX; lastY = e.clientY; }
      el.classList.add('dragging'); this.turntable = false;
    });
    el.addEventListener('pointermove', (e) => {
      if (!pts.has(e.pointerId)) return;
      pts.set(e.pointerId, [e.clientX, e.clientY]);
      if (mode === 'pinch' && pts.size === 2) { const [a, b] = [...pts.values()]; this.zoom = zoom0 * Math.hypot(a[0] - b[0], a[1] - b[1]) / Math.max(pinch0, 1); this.clamp(); }
      else if (mode === 'rotate') { this.yaw += (e.clientX - lastX) * 0.45; this.pitch += (e.clientY - lastY) * 0.45; this.clamp(); }
      else if (mode === 'pan') { const u = unitsPerPx(); this.panX += (e.clientX - lastX) * u; this.panY += (e.clientY - lastY) * u; }
      lastX = e.clientX; lastY = e.clientY;
      this.kick();
    });
    const up = (e) => { pts.delete(e.pointerId); if (pts.size === 0) { mode = null; el.classList.remove('dragging'); } else if (pts.size === 1) { const [p] = [...pts.values()]; lastX = p[0]; lastY = p[1]; mode = 'rotate'; } };
    el.addEventListener('pointerup', up); el.addEventListener('pointercancel', up);
    el.addEventListener('wheel', (e) => { e.preventDefault(); const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY; this.zoomBy(Math.exp(-delta * (e.ctrlKey ? 0.01 : 0.0015))); }, {passive: false});
    el.addEventListener('dblclick', (e) => { if (!e.target.closest('button')) this.reset(); });
    el.addEventListener('keydown', (e) => {
      const step = e.altKey ? 2 : 10, u = 3.1 / this.zoom * 0.04, k = e.key;
      if (k === 'ArrowLeft') { if (e.shiftKey) this.panX -= u; else this.yaw -= step; }
      else if (k === 'ArrowRight') { if (e.shiftKey) this.panX += u; else this.yaw += step; }
      else if (k === 'ArrowUp') { if (e.shiftKey) this.panY -= u; else this.pitch -= step; }
      else if (k === 'ArrowDown') { if (e.shiftKey) this.panY += u; else this.pitch += step; }
      else if (k === '+' || k === '=') this.zoom *= 1.15;
      else if (k === '-' || k === '_') this.zoom /= 1.15;
      else if (k === '0' || k === 'r' || k === 'R') { this.reset(); e.preventDefault(); return; }
      else if (k === 't' || k === 'T') this.turntable = !this.turntable;
      else if (k === 'f' || k === 'F') { this.yaw = 0; this.pitch = 8; }
      else if (k === 's' || k === 'S') { this.yaw = 90; this.pitch = 8; }
      else if (k === 'b' || k === 'B') { this.yaw = 180; this.pitch = 8; }
      else if (k === 'h' || k === 'H') { $('btnFaceView').click(); return; }
      else return;
      e.preventDefault(); this.clamp(); this.kick();
    });
  },
};

// --------------------------------------------------------------------------
// STL export for 3D printing: the body as shown, one closed solid
// --------------------------------------------------------------------------
function fanCap(pos, tris) {
  const count = new Map();
  for (let t = 0; t < tris.length; t += 3) for (let q = 0; q < 3; q++) { const k = `${tris[t + q]}_${tris[t + (q + 1) % 3]}`; count.set(k, (count.get(k) || 0) + 1); }
  const next = new Map();
  for (const key of count.keys()) { const [a, b] = key.split('_').map(Number); if (!count.has(`${b}_${a}`)) next.set(a, b); }
  const used = new Set(), out = Array.from(tris);
  for (const start of next.keys()) {
    if (used.has(start)) continue;
    const loop = []; let cur = start;
    while (cur !== undefined && !used.has(cur)) { used.add(cur); loop.push(cur); cur = next.get(cur); }
    const c = pos.length / 3, m = [0, 0, 0];
    for (const i of loop) for (let k = 0; k < 3; k++) m[k] += pos[3 * i + k] / loop.length;
    pos.push(...m);
    for (let i = 0; i < loop.length; i++) out.push(loop[(i + 1) % loop.length], loop[i], c);
  }
  return out;
}
function splitShells(tris) {
  const parent = new Map(), find = (x) => { while (parent.get(x) !== x) { parent.set(x, parent.get(parent.get(x))); x = parent.get(x); } return x; };
  for (const v of tris) if (!parent.has(v)) parent.set(v, v);
  for (let t = 0; t < tris.length; t += 3) { const a = find(tris[t]); parent.set(find(tris[t + 1]), a); parent.set(find(tris[t + 2]), a); }
  const groups = new Map();
  for (let t = 0; t < tris.length; t += 3) { const r = find(tris[t]); if (!groups.has(r)) groups.set(r, []); groups.get(r).push(tris[t], tris[t + 1], tris[t + 2]); }
  return [...groups.values()];
}
function signedVolume(pos, tris) {
  let v = 0;
  for (let t = 0; t < tris.length; t += 3) {
    const a = 3 * tris[t], b = 3 * tris[t + 1], c = 3 * tris[t + 2];
    v += pos[a] * (pos[b + 1] * pos[c + 2] - pos[b + 2] * pos[c + 1]) - pos[a + 1] * (pos[b] * pos[c + 2] - pos[b + 2] * pos[c]) + pos[a + 2] * (pos[b] * pos[c + 1] - pos[b + 1] * pos[c]);
  }
  return v / 6;
}
let manifoldLib = null;
async function getManifold() {
  if (!manifoldLib) { const Module = (await import(`./lib/manifold/manifold.js?v=${VERSION}`)).default; const wasm = await Module(); wasm.setup(); manifoldLib = wasm; }
  return manifoldLib;
}
async function buildPrintMesh({heightMM = 150, base = 'disc', eyes = 'merged'} = {}) {
  const {X} = view.last;
  let bind = M.bind;
  if (view.finalE && Face.H) {   // the facial expression, as drawn
    bind = Float32Array.from(M.bind);
    const H = Face.H, q = H.exprQ, VH = H.V;
    for (let k = 0; k < view.finalE.length; k++) {
      const c = view.finalE[k] * H.seR[k];
      if (!c) continue;
      const o = k * VH * 3;
      for (let v = 0; v < M.V; v++) { const h = M.headmap[v]; if (h < 0) continue; for (let a = 0; a < 3; a++) bind[3 * v + a] += c * q[o + 3 * h + a]; }
    }
  }
  const P = body.skin(bind, M.skinIdx, M.skinW, X);
  const pos = Array.from(P);
  const shells = [Array.from(partTris('skin'))];
  if (eyes === 'merged') {
    for (const side of ['left_eye', 'right_eye']) {
      const tr = Array.from(partTris(side));
      for (const piece of splitShells(tr)) shells.push(fanCap(pos, piece));
    }
  }
  for (const tr of shells) if (signedVolume(pos, tr) < 0) for (let t = 0; t < tr.length; t += 3) { const x = tr[t + 1]; tr[t + 1] = tr[t + 2]; tr[t + 2] = x; }
  // model (y up, face +z) -> printer mm (z up, face -y), feet on z = 0
  let minY = Infinity, maxY = -Infinity, cx = 0, cz = 0, n = 0;
  for (const i of new Set(shells[0])) { const y = pos[3 * i + 1]; if (y < minY) minY = y; if (y > maxY) maxY = y; cx += pos[3 * i]; cz += pos[3 * i + 2]; n++; }
  cx /= n; cz /= n;
  const k = heightMM / (maxY - minY);
  const nv = pos.length / 3, mm = new Float32Array(nv * 3);
  for (let i = 0; i < nv; i++) { mm[3 * i] = (pos[3 * i] - cx) * k; mm[3 * i + 1] = -(pos[3 * i + 2] - cz) * k; mm[3 * i + 2] = (pos[3 * i + 1] - minY) * k; }
  const Mf = await getManifold();
  const toManifold = (tr, scale = 1) => {
    const used = [...new Set(tr)], remap = new Map(used.map((v, j) => [v, j])), c = [0, 0, 0];
    for (const v of used) for (let q = 0; q < 3; q++) c[q] += mm[3 * v + q] / used.length;
    const vp = new Float32Array(used.length * 3);
    used.forEach((v, j) => { for (let q = 0; q < 3; q++) vp[3 * j + q] = c[q] + (mm[3 * v + q] - c[q]) * scale; });
    const mesh = new Mf.Mesh({numProp: 3, vertProperties: vp, triVerts: Uint32Array.from(tr, (v) => remap.get(v))});
    mesh.merge();
    const m = new Mf.Manifold(mesh);
    if (m.status() !== 'NoError') { m.delete?.(); throw new Error(m.status()); }
    return m;
  };
  const bodies = (m) => { const parts = m.decompose(); const c = parts.length; parts.forEach((x) => x.delete?.()); return c; };
  let solid = toManifold(shells[0]);
  const skipped = [], grown = [];
  for (let idx = 1; idx < shells.length; idx++) {
    let joined = null;
    for (const f of [1, 1.03, 1.06, 1.1, 1.15]) {
      let part;
      try { part = toManifold(shells[idx], f); } catch (e) { console.warn('part', idx, 'is not closed:', e.message); break; }
      const u = Mf.Manifold.union(solid, part); part.delete?.();
      if (bodies(u) === bodies(solid)) { joined = u; if (f > 1) grown.push(Math.round((f - 1) * 100)); break; }
      u.delete?.();
    }
    if (joined) { solid.delete?.(); solid = joined; } else skipped.push(idx);
  }
  if (base === 'disc') {
    // a round plinth under the feet: covers the footprint, 2% of the height thick, overlapping the soles by 1 mm
    let r = 0; const ccx = [0, 0]; let cnt = 0;
    for (let i = 0; i < nv; i++) if (mm[3 * i + 2] < 0.06 * heightMM) { ccx[0] += mm[3 * i]; ccx[1] += mm[3 * i + 1]; cnt++; }
    if (cnt) { ccx[0] /= cnt; ccx[1] /= cnt; }
    for (let i = 0; i < nv; i++) if (mm[3 * i + 2] < 0.06 * heightMM) r = Math.max(r, Math.hypot(mm[3 * i] - ccx[0], mm[3 * i + 1] - ccx[1]));
    r = Math.max(r * 1.15 + 0.02 * heightMM, 0.16 * heightMM);
    const th = Math.max(2, 0.025 * heightMM);
    const disc = Mf.Manifold.cylinder(th + 1, r, r, 96).translate([ccx[0], ccx[1], -th]);
    const u = Mf.Manifold.union(solid, disc); disc.delete?.(); solid.delete?.(); solid = u;
  }
  const out = solid.getMesh();
  const bb = solid.boundingBox();
  const info = {genus: solid.genus(), volume: solid.volume(), parts: bodies(solid), skipped, grown, zmin: bb.min[2]};
  solid.delete?.();
  const vp = out.vertProperties, np = out.numProp, tv = out.triVerts, z0 = info.zmin;
  return {tris: tv, X: (i) => vp[i * np], Y: (i) => vp[i * np + 1], Z: (i) => vp[i * np + 2] - z0, info};
}
function writeSTL(mesh) {
  const nt = mesh.tris.length / 3, buf = new ArrayBuffer(84 + 50 * nt), dv = new DataView(buf);
  const head = 'GNM Full Tracker - https://pdaa.github.io/gnm-full-tracker/';
  for (let i = 0; i < 80; i++) dv.setUint8(i, i < head.length ? head.charCodeAt(i) : 32);
  dv.setUint32(80, nt, true);
  let o = 84; const t = mesh.tris;
  for (let f = 0; f < nt; f++) {
    const a = t[3 * f], b = t[3 * f + 1], c = t[3 * f + 2];
    const ax = mesh.X(a), ay = mesh.Y(a), az = mesh.Z(a), bx = mesh.X(b), by = mesh.Y(b), bz = mesh.Z(b), cx = mesh.X(c), cy = mesh.Y(c), cz = mesh.Z(c);
    let nx = (by - ay) * (cz - az) - (bz - az) * (cy - ay), ny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az), nz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
    for (const v of [nx, ny, nz, ax, ay, az, bx, by, bz, cx, cy, cz]) { dv.setFloat32(o, v, true); o += 4; }
    dv.setUint16(o, 0, true); o += 2;
  }
  return buf;
}
async function exportSTL() {
  const opts = {heightMM: Math.max(20, Math.min(2000, Number($('stlHeight').value) || 150)), base: $('stlBase').value, eyes: $('stlEyes').value};
  let mesh;
  try { if (!view.last) draw(false); mesh = await buildPrintMesh(opts); }
  catch (e) { console.error(e); $('stlStatus').textContent = `Export failed: ${e.message}`; return; }
  const blob = new Blob([writeSTL(mesh)], {type: 'model/stl'});
  const a = document.createElement('a');
  a.download = `gnm-full-${opts.heightMM}mm-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.stl`;
  a.href = URL.createObjectURL(blob); a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  const {info} = mesh;
  $('stlStatus').textContent = `Saved ${(mesh.tris.length / 3).toLocaleString()} triangles, ${(blob.size / 1e6).toFixed(1)} MB, figure ${opts.heightMM} mm tall. ` +
    `${info.parts === 1 ? 'One solid' : `${info.parts} separate solids (part of the body doesn't touch the rest or the base)`}, ${(info.volume / 1000).toFixed(0)} cm³ of material.` +
    (info.grown.length ? ` Eyes enlarged ${Math.max(...info.grown)}% so they join.` : '');
  window.__lastSTL = {blob, opts, info};
}
function initSTL() {
  $('btnSTL').onclick = (e) => { e.stopPropagation(); $('stlMenu').hidden = !$('stlMenu').hidden; $('outMenu').hidden = true; };
  $('stlMenu').addEventListener('click', (e) => e.stopPropagation());
  document.addEventListener('click', () => { $('stlMenu').hidden = true; });
  $('stlGo').onclick = () => { $('stlStatus').textContent = 'Building one solid…'; setTimeout(exportSTL, 20); };
}

// --------------------------------------------------------------------------
async function main() {
  setupVersion(import.meta.url, 'gnm-full-tracker');
  try {
    if (!window.isSecureContext) throw new Error('This page must be opened over https (or localhost) to use the webcam.');
    const bufs = {};
    const visionP = (async () => {
      $('loadText').textContent = 'loading MediaPipe…';
      // fetch the wasm with progress, then hand MediaPipe a blob URL
      const wasm = await fetchBuf('lib/mediapipe/wasm/vision_wasm_internal.wasm', 'wasm');
      const url = URL.createObjectURL(new Blob([wasm], {type: 'application/wasm'}));
      mp.vision = {wasmLoaderPath: new URL(`lib/mediapipe/wasm/vision_wasm_internal.js?v=${VERSION}`, location.href).href, wasmBinaryPath: url};
    })();
    await Promise.all([...Object.entries(files).map(async ([k, [url]]) => { bufs[k] = await fetchBuf(url, k); }), visionP]);
    setupBody(bufs);
    renderer.init($('glCanvas'));
    VMC.init();
    $('loadTitle').textContent = 'Starting the pose model…';
    const kind = params.get('model') === 'lite' ? 'lite' : 'full';
    $('modelSelect').value = kind;
    await loadPose(kind);
    if (params.get('hands') === '1') { $('tHands').checked = true; await loadHands(); }
    $('overlay').classList.add('hidden');
    $('btnCam').disabled = false; $('btnFile').disabled = false;
    buildPanel();
    initSTL();
    setupOsc();
    orbit.init();
    applyToggles();
    stage.style.setProperty('--ar', '16/9'); stage.style.setProperty('--arn', String(16 / 9));
    renderer.resize(); renderer.clear(); draw(false);
    const auto = params.get('video');
    if (auto) startSource(auto);
    if (params.get('face') !== '0') loadFace().catch((e) => { console.error(e); $('iFace').textContent = 'failed'; });
    else { $('tFace').checked = false; $('iFace').textContent = 'off'; }
  } catch (e) {
    console.error(e);
    showError(String(e.message || e));
  }
}
addEventListener('resize', () => { if (!state.running && renderer.gl) draw(false); });
main();
