// Face tracking for the GNM Full Tracker: the GNM Face Tracker's pipeline
// (edge_xxs landmarks with LiteRT.js + GNM Head fitting), as a module.
// Taken from https://github.com/Pdaa/gnm-face-tracker (app.js).
import {loadLiteRt, loadAndCompile, Tensor} from './lib/litert.js';

const params = new URLSearchParams(location.search);
const ROI = 448;
const NO_FACE_SIGMA = 0.05;
const EXPAND = 0.2;
export const CALIB_FRAMES = 60;
const ID_KEYS = Number(params.get('idkeys')) || 24, ID_KEY_EVERY = 3, ID_KEY_EVERY_LATER = Number(params.get('idlater')) || 30;
const ID_CALIB_ITERS = Number(params.get('idci')) || 3;
const ID_REFINE_EVERY = Number(params.get('idevery')) || 15, ID_REFINE_KEYS = Number(params.get('idrk')) || 4;   // head shape from keyframes (Google's fitter)
let ID_JOINT = params.get('idjoint') !== '0';
let EXPR_REG = Number(params.get('ereg')) || 1e-5, ID_REG = Number(params.get('ireg')) || 3e-6, COEF_MAX = Number(params.get('cmax')) || 4;
let EXACT_GRAD = params.get('exact') !== '0';   // exact perspective gradient in the shape solve
let GN_ROUNDS = Number(params.get('gn')) || 2, CG_ITERS = Number(params.get('cgi')) || 60;   // solver work per frame
let LM_CONF = params.get('conf') === '1';          // weight landmarks by the landmark model's confidence
let TONGUE_REG = Number(params.get('treg')) || 3e-5;
let COLLIDE_W = Number(params.get('cw')) || 10;     // weight of mouth collisions vs a landmark
let STICKY_GAP = (Number(params.get('sg')) || 1.5) / 1000, STICKY_W = params.has('sw') ? Number(params.get('sw')) : 3;   // sticky lips (GNM's fitter)
let MOUTH_W = params.has('mw') ? Number(params.get('mw')) : 3;   // extra weight on lip & teeth landmarks
let DAMP = Number(params.get('damp')) || 3e-4;
let TG_SIG0 = Number(params.get('ts0')) || 1.0, TG_SIG1 = Number(params.get('ts1')) || 1.6;   // tongue tip uncertainty (x median) that means "out"
let TG_GAP0 = Number(params.get('tgap')) || 0.005, TG_PAST0 = params.has('tp0') ? Number(params.get('tp0')) : 0.0, TG_PAST1 = Number(params.get('tp1')) || 0.02;   // tongue gate
export const hooks = {};
// tracking settings, changeable live (OSC /full/tracking/…)
export const tune = {
  get mouthW() { return MOUTH_W; }, set mouthW(v) { MOUTH_W = v; },
  get stickyGap() { return STICKY_GAP * 1000; }, set stickyGap(v) { STICKY_GAP = v / 1000; },
  get stickyW() { return STICKY_W; }, set stickyW(v) { STICKY_W = v; },
  get collideW() { return COLLIDE_W; }, set collideW(v) { COLLIDE_W = v; },
  get tongueReg() { return TONGUE_REG; }, set tongueReg(v) { TONGUE_REG = v; },
  get damp() { return DAMP; }, set damp(v) { DAMP = v; },
  get tongueGap() { return TG_GAP0; }, set tongueGap(v) { TG_GAP0 = v; },
  get tongueSig0() { return TG_SIG0; }, set tongueSig0(v) { TG_SIG0 = v; },
  get tongueSig1() { return TG_SIG1; }, set tongueSig1(v) { TG_SIG1 = v; },
  get tonguePast0() { return TG_PAST0; }, set tonguePast0(v) { TG_PAST0 = v; },
  get tonguePast1() { return TG_PAST1; }, set tonguePast1(v) { TG_PAST1 = v; },
};

// --------------------------------------------------------------------------
// Landmark model (LiteRT.js) with WebGPU self-test and CPU fallback
// --------------------------------------------------------------------------
let model = null, backendName = '';
async function initModel(tfliteBuf) {
  let threads = false;
  if (self.crossOriginIsolated && params.get('threads') !== '0') {
    try { await loadLiteRt('./lib/wasm/', {threads: true}); threads = true; }
    catch (e) { console.warn('threaded runtime unavailable:', e.message); }
  }
  if (!threads) await loadLiteRt('./lib/wasm/');
  const bytes = new Uint8Array(tfliteBuf);
  const want = params.get('backend');
  if (want !== 'wasm' && 'gpu' in navigator) {
    try {
      const m = await loadAndCompile(bytes.slice(), {accelerator: 'webgpu'});
      if (await selfTest(m)) { model = m; backendName = 'GPU (WebGPU)'; return; }
      console.warn('WebGPU results did not match the reference; using CPU.');
      try { m.delete?.(); } catch {}
    } catch (e) { console.warn('WebGPU unavailable:', e.message); }
  }
  model = await loadAndCompile(bytes, {accelerator: 'wasm'});
  backendName = threads ? `CPU (${navigator.hardwareConcurrency} threads)` : 'CPU (1 thread)';
}
async function selfTest(m) {
  const img = new Image(); img.src = 'selftest/crop.png'; await img.decode();
  const c = new OffscreenCanvas(ROI, ROI); const g = c.getContext('2d');
  g.drawImage(img, 0, 0);
  const rgb = rgbaToRgb(g.getImageData(0, 0, ROI, ROI).data);
  const ref = await (await fetch('selftest/ref.json')).json();
  const {px} = await runModel(m, rgb);
  let maxd = 0;
  for (let i = 0; i < 729; i++) for (let j = 0; j < 2; j++) maxd = Math.max(maxd, Math.abs(px[i * 2 + j] - ref.pixel[i][j]));
  console.log('WebGPU self-test max diff (px):', maxd);
  return maxd < 3;
}
function rgbaToRgb(d) {
  const out = new Uint8Array((d.length / 4) * 3);
  for (let i = 0, j = 0; i < d.length; i += 4) { out[j++] = d[i]; out[j++] = d[i + 1]; out[j++] = d[i + 2]; }
  return out;
}
async function runModel(m, rgb) {
  const input = new Tensor(rgb, [1, ROI, ROI, 3]);
  const outs = await m.run([input]);
  input.delete();
  let px = null, va = null;
  for (const t of outs) {
    const w = await t.moveTo('wasm');
    const a = w.toTypedArray().slice();
    w.delete(); t.delete?.();
    if (a.length === 1458) px = a; else va = a;
  }
  return {px, va};
}


// --------------------------------------------------------------------------
// ROI handling (port of gnm.prediction ROI: square framing + expansion)
// --------------------------------------------------------------------------
function squareRoi(x0, y0, x1, y1, expand) {
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const s = Math.max(x1 - x0, y1 - y0) * (1 + expand);
  return {x: cx - s / 2, y: cy - s / 2, size: s};
}
const roiCanvas = new OffscreenCanvas(ROI, ROI);
const roiCtx = roiCanvas.getContext('2d', {willReadFrequently: true});
function cropRoi(src, roi) {
  const k = ROI / roi.size;
  roiCtx.setTransform(1, 0, 0, 1, 0, 0);
  roiCtx.fillStyle = '#000'; roiCtx.fillRect(0, 0, ROI, ROI);
  roiCtx.imageSmoothingEnabled = true; roiCtx.imageSmoothingQuality = 'high';
  roiCtx.setTransform(k, 0, 0, k, -roi.x * k, -roi.y * k);
  roiCtx.drawImage(src, 0, 0);
  return rgbaToRgb(roiCtx.getImageData(0, 0, ROI, ROI).data);
}
async function predict(src, roi) {
  const {px, va} = await runModel(model, cropRoi(src, roi));
  const k = roi.size / ROI;
  const pts = new Float64Array(1458);
  for (let i = 0; i < 729; i++) { pts[2 * i] = px[2 * i] * k + roi.x; pts[2 * i + 1] = px[2 * i + 1] * k + roi.y; }
  const sig = new Float64Array(729);
  for (let i = 0; i < 729; i++) sig[i] = Math.sqrt(Math.max(va[i], 0)) / ROI;
  const sorted = Array.from(sig).sort((a, b) => a - b);
  return {pts, sig, medSigma: sorted[364]};
}
function bbox(pts) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < 729; i++) {
    const x = pts[2 * i], y = pts[2 * i + 1];
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  return [x0, y0, x1, y1];
}
function iou(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy, ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return ua > 0 ? inter / ua : 0;
}

// Online tracker: detect on the full frame (iteratively), then follow.
const tracker = {
  roi: null,
  async step(src, w, h) {
    if (!this.roi) {
      let roi = squareRoi(0, 0, w, h, 0), prevBox = null, pred = null;
      for (let s = 0; s < 3; s++) {
        pred = await predict(src, roi);
        if (!(pred.medSigma < NO_FACE_SIGMA * 2)) return null;
        const b = bbox(pred.pts);
        if (b[2] - b[0] < 8 || b[3] - b[1] < 8) return null;
        roi = squareRoi(...b, EXPAND);
        if (prevBox && iou(prevBox, b) > 0.95) break;
        prevBox = b;
      }
      pred = await predict(src, roi);
      if (!(pred.medSigma < NO_FACE_SIGMA)) return null;
      this.roi = squareRoi(...bbox(pred.pts), EXPAND);
      return pred;
    }
    const pred = await predict(src, this.roi);
    if (!(pred.medSigma < NO_FACE_SIGMA)) { this.roi = null; return null; }
    const b = bbox(pred.pts);
    if (b[2] - b[0] < 8) { this.roi = null; return null; }
    const next = squareRoi(...b, EXPAND), cur = this.roi;
    // Small ROI moves are mostly landmark noise: damp them so the crop (and
    // with it the landmarks) doesn't shiver; follow big moves immediately.
    const move = Math.hypot(next.x + next.size / 2 - cur.x - cur.size / 2, next.y + next.size / 2 - cur.y - cur.size / 2) / cur.size;
    const grow = Math.abs(next.size / cur.size - 1);
    if (move < 0.06 && grow < 0.08) {
      const k = 0.35;
      next.x = cur.x + (next.x - cur.x) * k; next.y = cur.y + (next.y - cur.y) * k; next.size = cur.size + (next.size - cur.size) * k;
    }
    this.roi = next;
    return pred;
  },
};


// --------------------------------------------------------------------------
// GNM Head data + live fitter
// --------------------------------------------------------------------------
let H = null;       // head data
// Mouth collisions, as in GNM's own fitter (gnm/prediction/fitter/losses/
// convex_hull.py): lip and cheek points must stay outside convex hulls of the
// tongue and of each row of teeth (2 mm skin margin). We test 400 lip/cheek
// points against the hulls, deformed with the current coefficients.
const COLLIDE_PAD = 0.002, LIP0 = 200;          // lower face (lips, jaw) = expression components 200..349
function setupMouthCollisions(meta, {V, NE, NI, NTG, T, exprQ, idQ, seR, siR, B, L, P}) {
  if (!meta.hulls || !meta.mouth_query) return null;
  const sIdx = new Map(), S = [];
  const add = (v) => { if (!sIdx.has(v)) { sIdx.set(v, S.length); S.push(v); } return sIdx.get(v); };
  const query = meta.mouth_query.map(add);
  const hulls = Object.entries(meta.hulls).map(([name, h]) => ({name, verts: h.verts.map(add), tris: h.tris.map((t) => t.map(add))}));
  // sticky lips: 5 x 19 grids on the inside of each lip, with template normals (for the sign)
  const sticky = meta.sticky_upper ? {
    up: meta.sticky_upper.map((r) => r.map(add)), lo: meta.sticky_lower.map((r) => r.map(add)),
    nrm: new Map(Object.entries(meta.sticky_normals).map(([v, n]) => [sIdx.get(Number(v)), n])),
  } : null;
  const nS = S.length, NX = NE + NTG, NP = NX + NI;
  const Ts = new Float64Array(nS * 3), Bs = new Float32Array(NP * nS * 3);
  S.forEach((v, i) => { for (let c = 0; c < 3; c++) Ts[i * 3 + c] = T[v * 3 + c]; });
  for (let p = 0; p < NP; p++) {
    const q = p < NX ? exprQ : idQ, k = p < NX ? p : p - NX, sc = p < NX ? seR[k] : siR[k], off = k * V * 3;
    S.forEach((v, i) => { const o = (p * nS + i) * 3; Bs[o] = q[off + v * 3] * sc; Bs[o + 1] = q[off + v * 3 + 1] * sc; Bs[o + 2] = q[off + v * 3 + 2] * sc; });
  }
  // landmark "stiffness" of the lower-face components: sum over landmarks of B^T B
  // (3D, so it doesn't depend on head pose): how much moving them would cost the fit
  const NM = Math.max(0, Math.min(NE, 350) - LIP0), AL = new Float64Array(NM * NM), n3 = L * 3;
  for (let a = 0; a < NM; a++) for (let b = a; b < NM; b++) {
    const oa = (LIP0 + a) * n3, ob = (LIP0 + b) * n3; let sum = 0;
    for (let i = 0; i < n3; i++) sum += B[oa + i] * B[ob + i];
    AL[a * NM + b] = AL[b * NM + a] = sum;
  }
  return {S, nS, NX, NP, Ts, Bs, query, hulls, sticky, NM, AL, X: new Float64Array(nS * 3)};
}

function setupHead(buf) {
  const meta = JSON.parse(new TextDecoder().decode(buf.meta));
  if (buf.tongue) Object.assign(meta, JSON.parse(new TextDecoder().decode(buf.tongue)));
  const V = meta.num_vertices, NE = meta.num_expr_fit, NI = meta.num_id_fit;   // fitted components
  const NEr = meta.num_expr, NIr = meta.num_id;                                  // rendered components
  const idx = meta.landmark_indices, L = idx.length, P = NE + NI;
  const T = new Float32Array(buf.template);
  const exprQ = new Int8Array(buf.expr), idQ = new Int8Array(buf.id);
  const seR = Float64Array.from(meta.expr_scale), siR = Float64Array.from(meta.id_scale);
  const se = seR.subarray(0, NE), si = siR.subarray(0, NI);
  // Landmark-only bases: B[p][l][c], expression rows first, then identity.
  const B = new Float64Array(P * L * 3);
  for (let p = 0; p < P; p++) {
    const q = p < NE ? exprQ : idQ, k = p < NE ? p : p - NE, sc = p < NE ? se[k] : si[k];
    const off = k * V * 3;
    for (let l = 0; l < L; l++) {
      const v = idx[l] * 3, o = (p * L + l) * 3;
      B[o] = q[off + v] * sc; B[o + 1] = q[off + v + 1] * sc; B[o + 2] = q[off + v + 2] * sc;
    }
  }
  const lmT = new Float64Array(L * 3);
  for (let l = 0; l < L; l++) for (let c = 0; c < 3; c++) lmT[l * 3 + c] = T[idx[l] * 3 + c];
  const cm = [0, 0, 0];
  for (let l = 0; l < L; l++) for (let c = 0; c < 3; c++) cm[c] += lmT[l * 3 + c] / L;
  let xr = [Infinity, -Infinity];
  for (let l = 0; l < L; l++) { xr[0] = Math.min(xr[0], lmT[l * 3]); xr[1] = Math.max(xr[1], lmT[l * 3]); }
  // Tongue: GNM's last 32 expression components (tongue_mean + 31) are fitted
  // separately, to the landmarks that lie on the tongue (66 of the 729).
  const TG0 = NE, NTG = Math.max(0, Math.min(32, NEr - NE));
  const tgL = idx.map((v, l) => (meta.tongue_landmarks ? meta.tongue_landmarks.includes(l) : false) ? l : -1).filter((l) => l >= 0);
  const Bt = new Float64Array(NTG * tgL.length * 3);
  for (let k = 0; k < NTG; k++) {
    const off = (TG0 + k) * V * 3, sc = seR[TG0 + k];
    tgL.forEach((l, j) => { const v = idx[l] * 3, o = (k * tgL.length + j) * 3; Bt[o] = exprQ[off + v] * sc; Bt[o + 1] = exprQ[off + v + 1] * sc; Bt[o + 2] = exprQ[off + v + 2] * sc; });
  }
  const lipU = meta.upper_inner_lip || [], lipL = meta.lower_inner_lip || [], tgTip = meta.tongue_tip || [];
  const mouth = setupMouthCollisions(meta, {V, NE, NI, NTG, T, exprQ, idQ, seR, siR, B, L, P});
  // mouth landmarks: lips and teeth (a box around the mouth in the template, minus the tongue)
  const col0 = new Uint8Array(buf.col), mouthL = [];
  for (let l = 0; l < L; l++) {
    const x = lmT[3 * l], y = lmT[3 * l + 1], z = lmT[3 * l + 2];
    if (Math.abs(x) < 0.03 && y > 0.212 && y < 0.252 && z > 0.105 && col0[idx[l]] !== 6) mouthL.push(l);
  }
  if (mouth) {   // their 3D moments for the lower-face components (like H.M, but mouth only)
    mouth.lm = mouthL;
    const NM = mouth.NM, n3 = L * 3, AMm = Array.from({length: 6}, () => new Float64Array(NM * NM));
    const pairs = [[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]];
    for (let a = 0; a < NM; a++) for (let b = a; b < NM; b++) {
      const oa = (LIP0 + a) * n3, ob = (LIP0 + b) * n3;
      pairs.forEach(([i, j], k) => {
        let sum = 0;
        for (const l of mouthL) sum += B[oa + 3 * l + i] * B[ob + 3 * l + j] + (i !== j ? B[oa + 3 * l + j] * B[ob + 3 * l + i] : 0);
        AMm[k][a * NM + b] = AMm[k][b * NM + a] = sum;
      });
    }
    mouth.AM = AMm;
  }
  H = {meta, V, NE, NI, NEr, NIr, seR, siR, L, P, idx, T, exprQ, idQ, se, si, B, lmT, cm, TG0, NTG, tgL, Bt, lipU, lipL, tgTip, mouth,
       skin: new Uint8Array(buf.skin), col: new Uint8Array(buf.col), o2p: new Float32Array(buf.o2p), parts: new Uint16Array(buf.parts),
       bsNames: JSON.parse(new TextDecoder().decode(buf.bsNames)).names,
       lmWidth: xr[1] - xr[0], M: new Float32Array(buf.fitM),
       tris: new Uint16Array(buf.tris), conn: meta.connectivity};
  // Landmarks on the neck follow GNM's neck joint, not the head (Google's fitter poses
  // neck and head separately). Our head is one rigid transform, so those landmarks
  // would pull the head pose, expression and shape the wrong way: leave them out.
  H.lmMask = new Float64Array(L).fill(1);
  if (params.get('neck') !== '1') {
    const sk = H.skin, Pf = P, PP = Pf * Pf, Mf = H.M, n3 = L * 3, out = [];
    // (also the eyeball landmarks: they follow the eye joints, i.e. the gaze, which we don't fit)
    // (and the tongue landmarks: the tongue is solved on its own; in the main solve they
    //  would bend the jaw and lips towards a tongue that sticks out)
    const tg = new Set(params.get('tglm') === '1' ? [] : (meta.tongue_landmarks || []));
    for (let l = 0; l < L; l++) if (sk[4 * idx[l]] > 2 || tg.has(l) || (params.get('eyelm') !== '1' && (sk[4 * idx[l] + 2] > 2 || sk[4 * idx[l] + 3] > 2))) { H.lmMask[l] = 0; out.push(l); }
    const pairs = [[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]];
    const col = new Float64Array(Pf * 3);
    for (const l of out) {            // remove their share from the precomputed normal matrix
      for (let p = 0; p < Pf; p++) for (let c = 0; c < 3; c++) col[3 * p + c] = B[p * n3 + 3 * l + c];
      pairs.forEach(([i, j], k) => {
        const blk = Mf.subarray(k * PP, (k + 1) * PP);
        for (let p = 0; p < Pf; p++) { const bp = col[3 * p + i], row = p * Pf; if (bp) for (let q = 0; q < Pf; q++) blk[row + q] -= bp * col[3 * q + j]; }
      });
    }
    H.neckLandmarks = out.length;
  }
}

const fit = {
  R: null, t: null, beta: null, alpha: null, tongue: null, calib: 0, K: null,
  collide: params.get('collide') !== '0',   // mouth collision test (teeth & tongue behind the lips)
  sticky: params.get('sticky') !== '0',     // sticky lips (nearly closed lips close)
  reset() { this.R = null; this.t = null; if (this.tongue) this.tongue.fill(0); },
  init() {
    this.beta = new Float64Array(H.NE); this.alpha = new Float64Array(H.NI); this.tongue = new Float64Array(H.NTG);
    this.X = new Float64Array(H.L * 3); this.calib = 0;
  },
  recalibrate() { this.alpha.fill(0); this.calib = 0; this.keys = []; this.nFrames = 0; hooks.onIdentity?.(); },
  keys: [], nFrames: 0, keyTurn: 0,
  addKey(obs, faceScale) {   // keep keyframes spread over the whole session (reservoir)
    const k = {obs: Float64Array.from(obs), fs: faceScale, beta: Float64Array.from(this.beta), R: this.R.slice(), t: this.t.slice()};
    if (this.keys.length < ID_KEYS) this.keys.push(k);
    else this.keys[Math.floor(Math.random() * ID_KEYS)] = k;
  },
  // Identity from all keyframes together (expressions and poses of the keyframes refitted first).
  refineIdentity(iters, keysPerIter = Infinity) {
    const keys = this.keys;
    if (keys.length < 3) return;
    const {L, NE, NI, B, M} = H, Pf = NE + NI, PP = Pf * Pf, n = L * 3;
    const save = {beta: this.beta, R: this.R, t: this.t};
    for (let it = 0; it < iters; it++) {
      const m = Math.min(keys.length, keysPerIter);
      for (let j = 0; j < m; j++) {      // 1) each keyframe's expression and pose with the current shape
        const k = keys[(this.keyTurn++) % keys.length];
        this.beta = k.beta; this.R = k.R; this.t = k.t;
        if (this.solvePose(k.obs, this.points(), 2, k.fs)) { this.solveShape(k.obs, k.fs, false); k.R = this.R; k.t = this.t; }
      }
      const A = new Float64Array(NI * NI), g = new Float64Array(NI);   // 2) the shape from all keyframes
      for (const k of keys) {
        this.beta = k.beta; this.R = k.R; this.t = k.t;
        const {f, cx, cy} = this.K, R = this.R, t = this.t, X = this.points(), wv = new Float64Array(n);
        let zs = 0;
        for (let l = 0; l < L; l++) {
          const X0 = X[3 * l], X1 = X[3 * l + 1], X2 = X[3 * l + 2];
          const xc = R[0] * X0 + R[1] * X1 + R[2] * X2 + t[0], yc = R[3] * X0 + R[4] * X1 + R[5] * X2 + t[1];
          const z = Math.max(R[6] * X0 + R[7] * X1 + R[8] * X2 + t[2], 1e-6);
          zs += z;
          const mk = H.lmMask[l], ru = mk * (k.obs[2 * l] - (f * xc / z + cx)) / k.fs, rv = mk * (k.obs[2 * l + 1] - (f * yc / z + cy)) / k.fs;
          wv[3 * l] = R[0] * ru + R[3] * rv; wv[3 * l + 1] = R[1] * ru + R[4] * rv; wv[3 * l + 2] = R[2] * ru + R[5] * rv;
        }
        const sc = f / (zs / L) / k.fs, s2 = sc * sc;
        for (let q = 0; q < NI; q++) { let acc = 0; const o = (NE + q) * n; for (let i = 0; i < n; i++) acc += B[o + i] * wv[i]; g[q] += sc * acc; }
        const r0 = R[6], r1 = R[7], r2 = R[8];
        const c00 = s2 * (1 - r0 * r0), c11 = s2 * (1 - r1 * r1), c22 = s2 * (1 - r2 * r2), c01 = -s2 * r0 * r1, c02 = -s2 * r0 * r2, c12 = -s2 * r1 * r2;
        for (let a = 0; a < NI; a++) {
          const rp = (NE + a) * Pf;
          for (let b = a; b < NI; b++) {
            const pq = rp + NE + b, qp = (NE + b) * Pf + NE + a;
            A[a * NI + b] += c00 * M[pq] + c11 * M[PP + pq] + c22 * M[2 * PP + pq]
              + c01 * (M[3 * PP + pq] + M[3 * PP + qp]) + c02 * (M[4 * PP + pq] + M[4 * PP + qp]) + c12 * (M[5 * PP + pq] + M[5 * PP + qp]);
          }
        }
      }
      for (let a = 0; a < NI; a++) {
        for (let b = 0; b < a; b++) A[a * NI + b] = A[b * NI + a];
        A[a * NI + a] += ID_REG * keys.length; g[a] -= ID_REG * keys.length * this.alpha[a];
      }
      const d = cg(A, g, NI, 80);
      for (let a = 0; a < NI; a++) this.alpha[a] = Math.max(-4, Math.min(4, this.alpha[a] + Math.max(-1, Math.min(1, d[a]))));
    }
    this.beta = save.beta; this.R = save.R; this.t = save.t;
  },
  setCamera(w, h) { const f = Math.max(w, h); this.K = {f, cx: w / 2, cy: h / 2}; },
  points() {   // current shape at the landmark vertices
    const {L, NE, NI, B, lmT} = H, X = this.X, P = NE + NI;
    X.set(lmT);
    const n = L * 3;
    for (let p = 0; p < P; p++) {
      const c = p < NE ? this.beta[p] : this.alpha[p - NE];
      if (c === 0) continue;
      const o = p * n;
      for (let i = 0; i < n; i++) X[i] += c * B[o + i];
    }
    return X;
  },
  initPose(obs) {
    const {f, cx, cy} = this.K;
    const [x0, y0, x1, y1] = bbox(obs);
    const Z = (f * H.lmWidth) / Math.max(x1 - x0, 1);
    let mx = 0, my = 0;
    for (let i = 0; i < 729; i++) { mx += obs[2 * i] / 729; my += obs[2 * i + 1] / 729; }
    this.R = [1, 0, 0, 0, -1, 0, 0, 0, -1];   // face (+z) towards the camera
    const pc = [((mx - cx) * Z) / f, ((my - cy) * Z) / f, Z];
    const Rc = mat3vec(this.R, H.cm);
    this.t = [pc[0] - Rc[0], pc[1] - Rc[1], pc[2] - Rc[2]];
  },
  solvePose(obs, X, iters, faceScale) {
    const {f, cx, cy} = this.K;
    const delta = 0.02 * faceScale;   // Huber threshold in pixels
    for (let it = 0; it < iters; it++) {
      const A = new Float64Array(36), g = new Float64Array(6);
      const R = this.R, t = this.t;
      for (let l = 0; l < 729; l++) {
        if (!H.lmMask[l]) continue;
        const X0 = X[3 * l], X1 = X[3 * l + 1], X2 = X[3 * l + 2];
        const qx = R[0] * X0 + R[1] * X1 + R[2] * X2;
        const qy = R[3] * X0 + R[4] * X1 + R[5] * X2;
        const qz = R[6] * X0 + R[7] * X1 + R[8] * X2;
        const xc = qx + t[0], yc = qy + t[1], z = Math.max(qz + t[2], 1e-6);
        const ru = obs[2 * l] - (f * xc / z + cx), rv = obs[2 * l + 1] - (f * yc / z + cy);
        const rn = Math.hypot(ru, rv);
        const w = rn > delta ? delta / rn : 1;
        // d(u,v)/dXc
        const a0 = f / z, a2 = -f * xc / (z * z), b1 = f / z, b2 = -f * yc / (z * z);
        // dXc/domega = -[q]x  -> rows: [0, qz, -qy], [-qz, 0, qx], [qy, -qx, 0]
        const ju = [a0 * 0 + a2 * qy, a0 * qz + a2 * -qx, a0 * -qy + a2 * 0, a0, 0, a2];
        const jv = [b1 * -qz + b2 * qy, b1 * 0 + b2 * -qx, b1 * qx + b2 * 0, 0, b1, b2];
        for (let i = 0; i < 6; i++) {
          g[i] += w * (ju[i] * ru + jv[i] * rv);
          for (let j = i; j < 6; j++) A[i * 6 + j] += w * (ju[i] * ju[j] + jv[i] * jv[j]);
        }
      }
      for (let i = 0; i < 6; i++) { for (let j = 0; j < i; j++) A[i * 6 + j] = A[j * 6 + i]; A[i * 7] *= 1.0001; A[i * 7] += 1e-9; }
      const d = solveDense(A, g, 6);
      if (!d) return false;
      this.R = matmul3(rodrigues([d[0], d[1], d[2]]), this.R);
      this.t = [this.t[0] + d[3], this.t[1] + d[4], this.t[2] + d[5]];
      if (!(this.t[2] > 0) || !isFinite(this.t[2])) return false;
    }
    return true;
  },
  solveShape(obs, faceScale, withId) {
    const {L, NE, NI, B, M} = H, Pfull = NE + NI, P = withId ? Pfull : NE;
    const {f, cx, cy} = this.K, R = this.R, t = this.t;
    const X = this.points();
    // residuals in face units, rotated back into model space
    const wv = new Float64Array(L * 3);
    let zs = 0;
    for (let l = 0; l < L; l++) {
      const X0 = X[3 * l], X1 = X[3 * l + 1], X2 = X[3 * l + 2];
      const xc = R[0] * X0 + R[1] * X1 + R[2] * X2 + t[0];
      const yc = R[3] * X0 + R[4] * X1 + R[5] * X2 + t[1];
      const z = Math.max(R[6] * X0 + R[7] * X1 + R[8] * X2 + t[2], 1e-6);
      zs += z;
      const mk = H.lmMask[l] * (LM_CONF && this.lmW ? this.lmW[l] : 1);
      const ru = mk * (obs[2 * l] - (f * xc / z + cx)) / faceScale;
      const rv = mk * (obs[2 * l + 1] - (f * yc / z + cy)) / faceScale;
      if (EXACT_GRAD) {   // exact perspective gradient (each point at its own depth), as Google's fitter
        const k = f / (z * faceScale), ux = xc / z, uy = yc / z;
        wv[3 * l] = k * (ru * (R[0] - ux * R[6]) + rv * (R[3] - uy * R[6]));
        wv[3 * l + 1] = k * (ru * (R[1] - ux * R[7]) + rv * (R[4] - uy * R[7]));
        wv[3 * l + 2] = k * (ru * (R[2] - ux * R[8]) + rv * (R[5] - uy * R[8]));
      } else { wv[3 * l] = R[0] * ru + R[3] * rv; wv[3 * l + 1] = R[1] * ru + R[4] * rv; wv[3 * l + 2] = R[2] * ru + R[5] * rv; }
    }
    const s = f / (zs / L) / faceScale;   // weak-perspective scale, face units (for the step size)
    const g = new Float64Array(P);
    const n = L * 3, gs = EXACT_GRAD ? 1 : s;
    for (let p = 0; p < P; p++) {
      let acc = 0; const o = p * n;
      for (let i = 0; i < n; i++) acc += B[o + i] * wv[i];
      g[p] = gs * acc;
    }
    // H = s^2 * sum_l B_l^T (I - r r^T) B_l, from precomputed M_ij blocks
    const r0 = R[6], r1 = R[7], r2 = R[8], s2 = s * s, PP = Pfull * Pfull;
    const c00 = s2 * (1 - r0 * r0), c11 = s2 * (1 - r1 * r1), c22 = s2 * (1 - r2 * r2);
    const c01 = -s2 * r0 * r1, c02 = -s2 * r0 * r2, c12 = -s2 * r1 * r2;
    const A = new Float64Array(P * P);
    for (let p = 0; p < P; p++) {
      const rp = p * Pfull;
      for (let q = p; q < P; q++) {
        const pq = rp + q, qp = q * Pfull + p;
        const v = c00 * M[pq] + c11 * M[PP + pq] + c22 * M[2 * PP + pq]
          + c01 * (M[3 * PP + pq] + M[3 * PP + qp]) + c02 * (M[4 * PP + pq] + M[4 * PP + qp])
          + c12 * (M[5 * PP + pq] + M[5 * PP + qp]);
        A[p * P + q] = v; A[q * P + p] = v;
      }
    }
    for (let p = 0; p < P; p++) {
      const isE = p < NE, reg = isE ? EXPR_REG : ID_REG, cur = isE ? this.beta[p] : this.alpha[p - NE];
      A[p * P + p] += reg + DAMP;
      g[p] -= reg * cur;
    }
    const d = cg(A, g, P, CG_ITERS);
    for (let p = 0; p < P; p++) {
      const dv = Math.max(-1.5, Math.min(1.5, d[p]));
      if (p < NE) this.beta[p] = Math.max(-COEF_MAX, Math.min(COEF_MAX, this.beta[p] + dv));
      else this.alpha[p - NE] = Math.max(-COEF_MAX, Math.min(COEF_MAX, this.alpha[p - NE] + dv));
    }
  },
  // current shape at the mouth-collision vertices (lip/cheek points + hull vertices)
  mouthPoints() {
    const M = H.mouth, {nS, NX, NP, Ts, Bs} = M, X = M.X, n = nS * 3;
    X.set(Ts);
    for (let p = 0; p < NP; p++) {
      const c = p < H.NE ? this.beta[p] : p < NX ? this.tongue[p - H.NE] : this.alpha[p - NX];
      if (!c) continue;
      const o = p * n;
      for (let i = 0; i < n; i++) X[i] += c * Bs[o + i];
    }
    return X;
  },
  // lip/cheek points inside a hull: [{q, u, n, e}] with e = how far inside the 2 mm margin
  collisions(X, which) {
    const M = H.mouth, out = [];
    for (const h of M.hulls) {
      if (!which(h.name)) continue;
      const nT = h.tris.length, nrm = new Float64Array(nT * 3), off = new Float64Array(nT), sup = new Int32Array(nT);
      let cx = 0, cy = 0, cz = 0;
      for (const v of h.verts) { cx += X[3 * v]; cy += X[3 * v + 1]; cz += X[3 * v + 2]; }
      cx /= h.verts.length; cy /= h.verts.length; cz /= h.verts.length;
      for (let t = 0; t < nT; t++) {
        const [a, b, c] = h.tris[t];
        const e1 = [X[3 * b] - X[3 * a], X[3 * b + 1] - X[3 * a + 1], X[3 * b + 2] - X[3 * a + 2]];
        const e2 = [X[3 * c] - X[3 * a], X[3 * c + 1] - X[3 * a + 1], X[3 * c + 2] - X[3 * a + 2]];
        let nx = e1[1] * e2[2] - e1[2] * e2[1], ny = e1[2] * e2[0] - e1[0] * e2[2], nz = e1[0] * e2[1] - e1[1] * e2[0];
        const l = Math.hypot(nx, ny, nz); if (l < 1e-12) { off[t] = 1e9; continue; }
        nx /= l; ny /= l; nz /= l;
        if (nx * (X[3 * a] - cx) + ny * (X[3 * a + 1] - cy) + nz * (X[3 * a + 2] - cz) < 0) { nx = -nx; ny = -ny; nz = -nz; }
        let best = -Infinity, bu = h.verts[0];
        for (const v of h.verts) { const d = nx * X[3 * v] + ny * X[3 * v + 1] + nz * X[3 * v + 2]; if (d > best) { best = d; bu = v; } }
        nrm[3 * t] = nx; nrm[3 * t + 1] = ny; nrm[3 * t + 2] = nz; off[t] = best; sup[t] = bu;
      }
      for (const q of M.query) {
        let d = -Infinity, bt = 0;
        for (let t = 0; t < nT; t++) {
          if (off[t] > 1e8) continue;
          const s = nrm[3 * t] * X[3 * q] + nrm[3 * t + 1] * X[3 * q + 1] + nrm[3 * t + 2] * X[3 * q + 2] - off[t];
          if (s > d) { d = s; bt = t; }
          if (d >= COLLIDE_PAD) break;                 // clearly outside: stop early
        }
        if (d < COLLIDE_PAD) out.push({q, u: sup[bt], n: [nrm[3 * bt], nrm[3 * bt + 1], nrm[3 * bt + 2]], e: COLLIDE_PAD - d, hull: h.name});
      }
    }
    return out;
  },
  // d(distance)/d(component p) for a collision: n . (dq/dp - du/dp)
  collisionGrad(col, p) {
    const M = H.mouth, o = p * M.nS * 3, Bs = M.Bs, n = col.n;
    return n[0] * (Bs[o + 3 * col.q] - Bs[o + 3 * col.u]) + n[1] * (Bs[o + 3 * col.q + 1] - Bs[o + 3 * col.u + 1]) + n[2] * (Bs[o + 3 * col.q + 2] - Bs[o + 3 * col.u + 2]);
  },
  // Sticky lips, as GNM's fitter: for each column of one lip, the row nearest
  // the other lip, and its distance to the other lip's surface (along that
  // surface's normal). Gaps between 0 and STICKY_GAP are pulled shut.
  stickyPairs(X) {
    const st = H.mouth.sticky, out = [];
    // only when the landmarks say the lips are shut (or nearly): never close a mouth that's open
    const ssg = (a, b, x) => { const v = Math.max(0, Math.min(1, (x - a) / (b - a))); return v * v * (3 - 2 * v); };
    const gate = 1 - ssg(0.004, 0.01, this.lipGap ?? 0);
    if (!st || gate <= 0) return out;
    const nrmAt = (G, h, w) => {        // surface normal of a lip grid from its neighbours
      const R = G.length, W = G[0].length, v = (a, b) => G[Math.max(0, Math.min(R - 1, a))][Math.max(0, Math.min(W - 1, b))];
      const a0 = v(h - 1, w), a1 = v(h + 1, w), b0 = v(h, w - 1), b1 = v(h, w + 1);
      const tx = [X[3 * a1] - X[3 * a0], X[3 * a1 + 1] - X[3 * a0 + 1], X[3 * a1 + 2] - X[3 * a0 + 2]];
      const ty = [X[3 * b1] - X[3 * b0], X[3 * b1 + 1] - X[3 * b0 + 1], X[3 * b1 + 2] - X[3 * b0 + 2]];
      let n = [tx[1] * ty[2] - tx[2] * ty[1], tx[2] * ty[0] - tx[0] * ty[2], tx[0] * ty[1] - tx[1] * ty[0]];
      const ref = st.nrm.get(G[h][w]), l = Math.hypot(...n);
      if (l < 1e-12) return ref;
      const sg = (n[0] * ref[0] + n[1] * ref[1] + n[2] * ref[2]) < 0 ? -1 / l : 1 / l;
      return [n[0] * sg, n[1] * sg, n[2] * sg];
    };
    for (const [A, Bg] of [[st.up, st.lo], [st.lo, st.up]]) {
      const W = A[0].length;
      for (let w = 0; w < W; w++) {
        let best = Infinity, p = 0, bh = 0, bw = 0;
        for (let h = 0; h < A.length; h++) {
          const v = A[h][w], x = X[3 * v], y = X[3 * v + 1], z = X[3 * v + 2];
          for (let i = 0; i < Bg.length; i++) for (let j = 0; j < Bg[i].length; j++) {
            const u = Bg[i][j], d = (x - X[3 * u]) ** 2 + (y - X[3 * u + 1]) ** 2 + (z - X[3 * u + 2]) ** 2;
            if (d < best) { best = d; p = v; bh = i; bw = j; }
          }
        }
        const u = Bg[bh][bw], n = nrmAt(Bg, bh, bw);
        const d = n[0] * (X[3 * p] - X[3 * u]) + n[1] * (X[3 * p + 1] - X[3 * u + 1]) + n[2] * (X[3 * p + 2] - X[3 * u + 2]);
        if (d > 0 && d < STICKY_GAP) out.push({q: p, u, n, e: -d, w: gate * (1 - Math.max(0, (d / STICKY_GAP - 0.5) * 2) ** 2)});
      }
    }
    return out;
  },
  // Teeth through the lips, and lips that should stick together: nudge the
  // lower-face expression just enough, while keeping the landmark fit (its
  // local stiffness, H.mouth.AL).
  solveMouth(faceScale, obs) {
    const M = H.mouth;
    this.mouthHits = 0; this.stickyHits = 0;
    if (!M || !M.NM) return;
    const useCol = this.collide, useSticky = this.sticky && M.sticky && STICKY_W > 0;
    const useLm = obs && MOUTH_W > 0 && M.lm && M.lm.length;
    if (!useCol && !useSticky && !useLm) return;
    const {f, cx, cy} = this.K, R = this.R, t = this.t, NM = M.NM;
    const s = f / Math.max(t[2], 1e-3) / faceScale;    // metres -> face units
    const J = new Float64Array(NM), ju = new Float64Array(NM), jv = new Float64Array(NM);
    for (let it = 0; it < 3; it++) {
      const X = this.mouthPoints();
      const cols = useCol ? this.collisions(X, (n) => !n.startsWith('tongue')) : [];
      const sticks = useSticky ? this.stickyPairs(X) : [];
      if (it === 0) { this.mouthHits = cols.length; this.stickyHits = sticks.length; }
      if (!cols.length && !sticks.length && !useLm) return;
      const A = new Float64Array(NM * NM), g = new Float64Array(NM), wc = (COLLIDE_W * s) ** 2, ws = (STICKY_W * s) ** 2;
      for (let i = 0; i < NM * NM; i++) A[i] = s * s * M.AL[i];
      for (let a = 0; a < NM; a++) A[a * NM + a] += EXPR_REG + DAMP;
      if (useLm) {   // mouth landmarks again, MOUTH_W times more (weak perspective, as solveShape)
        const P = this.points(), n3 = H.L * 3, B = H.B, AM = M.AM;
        const r0 = R[6], r1 = R[7], r2 = R[8], w2 = MOUTH_W * s * s;
        const c = [w2 * (1 - r0 * r0), w2 * (1 - r1 * r1), w2 * (1 - r2 * r2), -w2 * r0 * r1, -w2 * r0 * r2, -w2 * r1 * r2];
        for (let i = 0; i < NM * NM; i++) A[i] += c[0] * AM[0][i] + c[1] * AM[1][i] + c[2] * AM[2][i] + c[3] * AM[3][i] + c[4] * AM[4][i] + c[5] * AM[5][i];
        for (const l of M.lm) {
          const p0 = P[3 * l], p1 = P[3 * l + 1], p2 = P[3 * l + 2];
          const xc = R[0] * p0 + R[1] * p1 + R[2] * p2 + t[0], yc = R[3] * p0 + R[4] * p1 + R[5] * p2 + t[1];
          const z = Math.max(R[6] * p0 + R[7] * p1 + R[8] * p2 + t[2], 1e-6);
          const ru = (obs[2 * l] - (f * xc / z + cx)) / faceScale, rv = (obs[2 * l + 1] - (f * yc / z + cy)) / faceScale;
          const w0 = R[0] * ru + R[3] * rv, w1 = R[1] * ru + R[4] * rv, wz = R[2] * ru + R[5] * rv, k = MOUTH_W * s;
          for (let a = 0; a < NM; a++) { const o = (LIP0 + a) * n3 + 3 * l; g[a] += k * (B[o] * w0 + B[o + 1] * w1 + B[o + 2] * wz); }
        }
      }
      for (const c of cols.concat(sticks)) {
        const wt = c.w === undefined ? wc : ws * c.w;
        for (let a = 0; a < NM; a++) J[a] = this.collisionGrad(c, LIP0 + a);
        for (let a = 0; a < NM; a++) { if (!J[a]) continue; g[a] += wt * J[a] * c.e; for (let b = a; b < NM; b++) A[a * NM + b] += wt * J[a] * J[b]; }
      }
      for (let a = 0; a < NM; a++) for (let b = 0; b < a; b++) A[a * NM + b] = A[b * NM + a];
      const d = solveDense(A, g, NM);
      if (!d) return;
      for (let a = 0; a < NM; a++) this.beta[LIP0 + a] = Math.max(-4, Math.min(4, this.beta[LIP0 + a] + Math.max(-1, Math.min(1, d[a]))));
      if (!cols.length && !sticks.length && it >= 1) return;   // landmarks only: two passes are enough
    }
  },
  // all fitted expression coefficients: the first NE, then the tongue
  full() { const e = new Float64Array(H.NE + H.NTG); e.set(this.beta); e.set(this.tongue, H.NE); return e; },
  // Tongue components, Gauss-Newton on the tongue landmarks (perspective),
  // weighted by the model's confidence (inverse variance, as GNM's fitter does)
  solveTongue(obs, sig, faceScale) {
    const {NTG, tgL, Bt} = H, n = tgL.length;
    if (!NTG || !n) return;
    const {f, cx, cy} = this.K, R = this.R, t = this.t, X = this.points();
    const sorted = Array.from(sig).sort((a, b) => a - b), sref = sorted[sorted.length >> 1] || 1e-3;
    // The tongue only comes out when the landmarks say so clearly: the lips are
    // apart AND the tongue tip reaches past the lower lip (down the face). Seen
    // from the front a tongue behind the teeth and one that's out look alike,
    // so without this the fit tends to push a hidden tongue out.
    let open = 1;
    if (H.lipU.length && H.lipL.length && H.tgTip.length) {
      const mean = (ids) => ids.reduce((a, l) => [a[0] + obs[2 * l] / ids.length, a[1] + obs[2 * l + 1] / ids.length], [0, 0]);
      const u = mean(H.lipU), lo = mean(H.lipL), tip = mean(H.tgTip);
      const gap = Math.hypot(lo[0] - u[0], lo[1] - u[1]) / faceScale;
      const dx = -R[1], dy = -R[4], dn = Math.hypot(dx, dy) || 1;      // the face's "down" in the image
      const past = ((tip[0] - lo[0]) * dx + (tip[1] - lo[1]) * dy) / dn / faceScale;
      const ss = (a, b, x) => { const v = Math.max(0, Math.min(1, (x - a) / (b - a))); return v * v * (3 - 2 * v); };
      // a tongue out over the lower lip keeps the lips only a little apart: the tip decides
      // Google's landmark model is much less sure of the tongue tip when the tongue is out
      // (hidden ~0.7 x the median uncertainty, out 1.5-5x), also when it points at the camera
      const tipSig = H.tgTip.reduce((a, l) => a + sig[l], 0) / H.tgTip.length / sref;
      open = ss(TG_GAP0, TG_GAP0 * 3, gap) * Math.max(ss(TG_PAST0, TG_PAST1, past), ss(TG_SIG0, TG_SIG1, tipSig));
      this.tongueSig = tipSig;
      this.mouthOpen = open; this.tonguePast = past; this.lipGap = gap;
    }
    const regScale = 1 + 400 * (1 - open);
    for (let it = 0; it < 2; it++) {
      const A = new Float64Array(NTG * NTG), g = new Float64Array(NTG);
      for (let j = 0; j < n; j++) {
        const l = tgL[j];
        let p0 = X[3 * l], p1 = X[3 * l + 1], p2 = X[3 * l + 2];
        for (let k = 0; k < NTG; k++) { const c = this.tongue[k]; if (c) { const o = (k * n + j) * 3; p0 += c * Bt[o]; p1 += c * Bt[o + 1]; p2 += c * Bt[o + 2]; } }
        const xc = R[0] * p0 + R[1] * p1 + R[2] * p2 + t[0], yc = R[3] * p0 + R[4] * p1 + R[5] * p2 + t[1];
        const z = Math.max(R[6] * p0 + R[7] * p1 + R[8] * p2 + t[2], 1e-6);
        const ru = (obs[2 * l] - (f * xc / z + cx)) / faceScale, rv = (obs[2 * l + 1] - (f * yc / z + cy)) / faceScale;
        const w0 = Math.max(0.05, Math.min(2, (sref / Math.max(sig[l], 1e-6)) ** 2)), w = w0 + (1 - w0) * open * (w0 < 1);   // an out tongue's points count fully
        const ju = new Float64Array(NTG), jv = new Float64Array(NTG);
        for (let k = 0; k < NTG; k++) {
          const o = (k * n + j) * 3, b0 = Bt[o], b1 = Bt[o + 1], b2 = Bt[o + 2];
          const dx = R[0] * b0 + R[1] * b1 + R[2] * b2, dy = R[3] * b0 + R[4] * b1 + R[5] * b2, dz = R[6] * b0 + R[7] * b1 + R[8] * b2;
          ju[k] = (f / z * dx - f * xc / (z * z) * dz) / faceScale; jv[k] = (f / z * dy - f * yc / (z * z) * dz) / faceScale;
        }
        for (let a = 0; a < NTG; a++) {
          g[a] += w * (ju[a] * ru + jv[a] * rv);
          for (let b = a; b < NTG; b++) A[a * NTG + b] += w * (ju[a] * ju[b] + jv[a] * jv[b]);
        }
      }
      if (H.mouth && this.collide) {   // lips/cheeks must stay outside the tongue: push the tongue back
        const s = f / Math.max(t[2], 1e-3) / faceScale, wc = (COLLIDE_W * s) ** 2;
        const cols = this.collisions(this.mouthPoints(), (n) => n.startsWith('tongue'));
        this.tongueHits = cols.length;
        const J = new Float64Array(NTG);
        for (const c of cols) {
          for (let k = 0; k < NTG; k++) J[k] = this.collisionGrad(c, H.NE + k);
          for (let a = 0; a < NTG; a++) { g[a] += wc * J[a] * c.e; for (let b = a; b < NTG; b++) A[a * NTG + b] += wc * J[a] * J[b]; }
        }
      }
      for (let a = 0; a < NTG; a++) {
        for (let b = 0; b < a; b++) A[a * NTG + b] = A[b * NTG + a];
        const reg = TONGUE_REG * (1 + a) * regScale;   // finer tongue components get a stronger prior
        A[a * NTG + a] += reg + DAMP; g[a] -= reg * this.tongue[a];
      }
      const d = solveDense(A, g, NTG);
      if (!d) return;
      for (let k = 0; k < NTG; k++) this.tongue[k] = Math.max(-3, Math.min(3, this.tongue[k] + Math.max(-1.5, Math.min(1.5, d[k]))));
    }
  },
  step(obs, doExpr, sig) {
    const [x0, y0, x1, y1] = bbox(obs);
    const faceScale = Math.max(Math.hypot(x1 - x0, y1 - y0), 1);
    let iters = 3;
    if (!this.R) { this.initPose(obs); iters = 15; }
    if (!this.solvePose(obs, this.points(), iters, faceScale)) { this.reset(); return false; }
    if (doExpr) {
      const calibrating = this.calib < CALIB_FRAMES;
      if (sig && LM_CONF) {   // inverse-variance weights, normalised to the median landmark
        const srt = Array.from(sig).sort((a, b) => a - b), sm = srt[srt.length >> 1];
        this.lmW = this.lmW || new Float64Array(sig.length);
        for (let l = 0; l < sig.length; l++) this.lmW[l] = Math.max(0.1, Math.min(2, (sm / Math.max(sig[l], 1e-9)) ** 2));
      }
      this.solveShape(obs, faceScale, calibrating);   // quick per-frame shape while learning; keyframes correct it
      for (let r = 1; r < GN_ROUNDS; r++) {             // more pose + expression rounds: follows fast changes
        if (!this.solvePose(obs, this.points(), 1, faceScale)) break;
        this.solveShape(obs, faceScale, false);
      }
      if (sig) this.solveTongue(obs, sig, faceScale);
      this.solveMouth(faceScale, obs);
      if (ID_JOINT) {
        this.nFrames++;
        if (calibrating ? this.nFrames % ID_KEY_EVERY === 0 : this.nFrames % ID_KEY_EVERY_LATER === 0) this.addKey(obs, faceScale);
        if (calibrating) {
          this.calib++;
          if (this.calib % 2 === 0) hooks.onIdentity?.();
          if (this.calib === CALIB_FRAMES) { this.refineIdentity(ID_CALIB_ITERS); hooks.onIdentity?.(); this.solveShape(obs, faceScale, false); }
        } else if (this.nFrames % ID_REFINE_EVERY === 0) {   // keep refining in small steps: a few keyframes refitted, then the shape
          this.refineIdentity(1, ID_REFINE_KEYS); hooks.onIdentity?.();
        }
      } else if (calibrating) {
        this.calib++;
        if (this.calib % 2 === 0 || this.calib === CALIB_FRAMES) hooks.onIdentity?.();
      }
      this.solvePose(obs, this.points(), 2, faceScale);
    }
    return true;
  },
  rms(obs) {
    const {f, cx, cy} = this.K, R = this.R, t = this.t, X = this.points();
    let s = 0;
    for (let l = 0; l < 729; l++) {
      const p = mat3vec(R, [X[3 * l], X[3 * l + 1], X[3 * l + 2]]);
      const z = p[2] + t[2];
      const du = obs[2 * l] - (f * (p[0] + t[0]) / z + cx), dv = obs[2 * l + 1] - (f * (p[1] + t[1]) / z + cy);
      s += du * du + dv * dv;
    }
    return Math.sqrt(s / 729);
  },
};

// small linear algebra helpers
function mat3vec(R, v) { return [R[0] * v[0] + R[1] * v[1] + R[2] * v[2], R[3] * v[0] + R[4] * v[1] + R[5] * v[2], R[6] * v[0] + R[7] * v[1] + R[8] * v[2]]; }
function matmul3(a, b) {
  const o = new Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
  return o;
}
function rodrigues(w) {
  const th = Math.hypot(w[0], w[1], w[2]);
  if (th < 1e-12) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const k = [w[0] / th, w[1] / th, w[2] / th], s = Math.sin(th), c = 1 - Math.cos(th);
  const K = [0, -k[2], k[1], k[2], 0, -k[0], -k[1], k[0], 0];
  const K2 = matmul3(K, K);
  return [0, 1, 2, 3, 4, 5, 6, 7, 8].map((i) => (i % 4 === 0 ? 1 : 0) + s * K[i] + c * K2[i]);
}
function solveDense(A, b, n) {
  const M = Float64Array.from(A), x = Float64Array.from(b);
  for (let i = 0; i < n; i++) {
    let piv = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(M[r * n + i]) > Math.abs(M[piv * n + i])) piv = r;
    if (Math.abs(M[piv * n + i]) < 1e-15) return null;
    if (piv !== i) {
      for (let c = 0; c < n; c++) { const tmp = M[i * n + c]; M[i * n + c] = M[piv * n + c]; M[piv * n + c] = tmp; }
      const tmp = x[i]; x[i] = x[piv]; x[piv] = tmp;
    }
    for (let r = i + 1; r < n; r++) {
      const fct = M[r * n + i] / M[i * n + i];
      if (!fct) continue;
      for (let c = i; c < n; c++) M[r * n + c] -= fct * M[i * n + c];
      x[r] -= fct * x[i];
    }
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = x[i];
    for (let c = i + 1; c < n; c++) s -= M[i * n + c] * x[c];
    x[i] = s / M[i * n + i];
  }
  return x;
}
function cg(A, b, n, iters) {   // Jacobi-preconditioned conjugate gradient
  const x = new Float64Array(n), r = Float64Array.from(b), z = new Float64Array(n), p = new Float64Array(n), Ap = new Float64Array(n);
  const dinv = new Float64Array(n);
  for (let i = 0; i < n; i++) dinv[i] = 1 / A[i * n + i];
  for (let i = 0; i < n; i++) { z[i] = r[i] * dinv[i]; p[i] = z[i]; }
  let rz = 0; for (let i = 0; i < n; i++) rz += r[i] * z[i];
  const tol = 1e-10 * Math.max(rz, 1e-30);
  for (let k = 0; k < iters; k++) {
    for (let i = 0; i < n; i++) { let s = 0; const o = i * n; for (let j = 0; j < n; j++) s += A[o + j] * p[j]; Ap[i] = s; }
    let pAp = 0; for (let i = 0; i < n; i++) pAp += p[i] * Ap[i];
    if (!(pAp > 0)) break;
    const al = rz / pAp;
    for (let i = 0; i < n; i++) { x[i] += al * p[i]; r[i] -= al * Ap[i]; }
    let rz2 = 0; for (let i = 0; i < n; i++) { z[i] = r[i] * dinv[i]; rz2 += r[i] * z[i]; }
    if (rz2 < tol) break;
    const be = rz2 / rz; rz = rz2;
    for (let i = 0; i < n; i++) p[i] = z[i] + be * p[i];
  }
  return x;
}
function eulerDeg(R) {
  // flip camera axes (x right, y down, z fwd) to (x right, y up, z back)
  const r = [R[0], R[1], R[2], -R[3], -R[4], -R[5], -R[6], -R[7], -R[8]];
  const sy = Math.hypot(r[0], r[3]);
  return {yaw: (Math.atan2(-r[6], sy) * 180) / Math.PI, pitch: (Math.atan2(r[7], r[8]) * 180) / Math.PI,
          roll: (Math.atan2(r[3], r[0]) * 180) / Math.PI};
}

// Rotation <-> unit quaternion [w, x, y, z]. Smoothing rotations as axis-angle
// breaks for a face looking at the camera (a ~180 deg rotation): the vector
// flips sign between frames and averaging it spins the head around.
function rotToQuat(R) {
  const t = R[0] + R[4] + R[8];
  let w, x, y, z;
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; w = s / 4; x = (R[7] - R[5]) / s; y = (R[2] - R[6]) / s; z = (R[3] - R[1]) / s; }
  else if (R[0] > R[4] && R[0] > R[8]) { const s = Math.sqrt(1 + R[0] - R[4] - R[8]) * 2; w = (R[7] - R[5]) / s; x = s / 4; y = (R[1] + R[3]) / s; z = (R[2] + R[6]) / s; }
  else if (R[4] > R[8]) { const s = Math.sqrt(1 + R[4] - R[0] - R[8]) * 2; w = (R[2] - R[6]) / s; x = (R[1] + R[3]) / s; y = s / 4; z = (R[5] + R[7]) / s; }
  else { const s = Math.sqrt(1 + R[8] - R[0] - R[4]) * 2; w = (R[3] - R[1]) / s; x = (R[2] + R[6]) / s; y = (R[5] + R[7]) / s; z = s / 4; }
  return [w, x, y, z];
}
function quatToRot([w, x, y, z]) {
  const n = Math.hypot(w, x, y, z) || 1; w /= n; x /= n; y /= n; z /= n;
  return [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
          2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
          2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
}
function quatToVec([w, x, y, z]) {   // stable axis-angle (for sending)
  const s = Math.hypot(x, y, z);
  if (s < 1e-12) return [0, 0, 0];
  const a = 2 * Math.atan2(s, w);
  return [x / s * a, y / s * a, z / s * a];
}
class RotSmoother {
  constructor(minCutoff, beta) { this.f = new OneEuro(minCutoff, beta); this.prev = null; }
  reset() { this.f.reset(); this.prev = null; }
  filter(R, dt) {
    let q = rotToQuat(R);
    if (this.prev && q[0] * this.prev[0] + q[1] * this.prev[1] + q[2] * this.prev[2] + q[3] * this.prev[3] < 0) q = q.map((v) => -v);
    const out = Array.from(this.f.filter(q, dt));
    const n = Math.hypot(...out); this.prev = out.map((v) => v / n);
    return quatToRot(this.prev);
  }
}

class OneEuro {   // smooth when still, responsive when moving
  constructor(minCutoff, beta) { this.mc = minCutoff; this.beta = beta; this.x = null; }
  reset() { this.x = null; }
  static a(cut, dt) { const tau = 1 / (2 * Math.PI * cut); return 1 / (1 + tau / dt); }
  filter(x, dt) {
    if (!this.x) { this.x = Float64Array.from(x); this.dx = new Float64Array(x.length); return this.x; }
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


// OpenXR blendshapes (68) from GNM expression coefficients, for sending
export const mapper = {
  m: null, names: null, inDim: 0,
  async load(buf, namesJson) {
    this.m = await loadAndCompile(new Uint8Array(buf), {accelerator: 'wasm'});
    const n = JSON.parse(namesJson); this.names = n.names; this.inDim = n.input_dimension;
  },
  async blendshapes(expr) {
    const x = new Float32Array(this.inDim);
    for (let i = 0; i < expr.length && i < x.length; i++) x[i] = expr[i];
    const input = new Tensor(x, [1, this.inDim]);
    const outs = await this.m.run([input]);
    input.delete();
    const w = await outs[0].moveTo('wasm');
    const y = w.toTypedArray().slice();
    w.delete(); outs[0].delete?.();
    const bs = {};
    this.names.forEach((n, i) => { bs[n] = Math.round(Math.max(0, Math.min(1, y[i])) * 1e4) / 1e4; });
    return bs;
  },
};

export {H, fit, tracker, squareRoi, initModel, setupHead, eulerDeg, rotToQuat as faceRotToQuat, quatToVec, OneEuro as FaceOneEuro, RotSmoother, bbox, mat3vec, matmul3, rodrigues};
export const backend = () => backendName;
