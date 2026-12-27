// GNM Body kinematics: forward kinematics, the 88-joint swing-twist rig and
// CPU skinning. Plain ES module so the same code runs in the page and in tests.
// Rotations are 3x3 row-major arrays (length 9), world-aligned, local to the
// parent joint (GNM's world-aligned frame: r_world = B r_bone).

export const I3 = () => [1, 0, 0, 0, 1, 0, 0, 0, 1];
export function mul3(a, b) {
  const r = new Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
    r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
  return r;
}
export const tr3 = (a) => [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]];
export const mv3 = (R, v) => [R[0] * v[0] + R[1] * v[1] + R[2] * v[2], R[3] * v[0] + R[4] * v[1] + R[5] * v[2], R[6] * v[0] + R[7] * v[1] + R[8] * v[2]];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const scl = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a) => Math.hypot(a[0], a[1], a[2]);
export const unit = (a) => { const n = norm(a) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };

export function axisAngle(w) {          // Rodrigues
  const th = norm(w);
  if (th < 1e-12) return I3();
  const [x, y, z] = scl(w, 1 / th), c = Math.cos(th), s = Math.sin(th), C = 1 - c;
  return [c + x * x * C, x * y * C - z * s, x * z * C + y * s,
          y * x * C + z * s, c + y * y * C, y * z * C - x * s,
          z * x * C - y * s, z * y * C + x * s, c + z * z * C];
}
export function rotToQuat(R) {          // [w,x,y,z], w >= 0
  const t = R[0] + R[4] + R[8];
  let q;
  if (t > 0) { const s = Math.sqrt(t + 1) * 2; q = [0.25 * s, (R[7] - R[5]) / s, (R[2] - R[6]) / s, (R[3] - R[1]) / s]; }
  else if (R[0] > R[4] && R[0] > R[8]) { const s = Math.sqrt(1 + R[0] - R[4] - R[8]) * 2; q = [(R[7] - R[5]) / s, 0.25 * s, (R[1] + R[3]) / s, (R[2] + R[6]) / s]; }
  else if (R[4] > R[8]) { const s = Math.sqrt(1 + R[4] - R[0] - R[8]) * 2; q = [(R[2] - R[6]) / s, (R[1] + R[3]) / s, 0.25 * s, (R[5] + R[7]) / s]; }
  else { const s = Math.sqrt(1 + R[8] - R[0] - R[4]) * 2; q = [(R[3] - R[1]) / s, (R[2] + R[6]) / s, (R[5] + R[7]) / s, 0.25 * s]; }
  if (q[0] < 0) q = q.map((v) => -v);
  const n = Math.hypot(...q); return q.map((v) => v / n);
}
export function quatToRot([w, x, y, z]) {
  return [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
          2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
          2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
}
export function rotToVec(R) {           // axis-angle
  const [w, x, y, z] = rotToQuat(R), s = Math.hypot(x, y, z);
  if (s < 1e-12) return [0, 0, 0];
  const a = 2 * Math.atan2(s, w) / s; return [x * a, y * a, z * a];
}
export function slerp(a, b, t) {        // quaternions
  let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  if (d < 0) { b = b.map((v) => -v); d = -d; }
  if (d > 0.9995) { const r = a.map((v, i) => v + (b[i] - v) * t), n = Math.hypot(...r); return r.map((v) => v / n); }
  const th = Math.acos(d), s = Math.sin(th), wa = Math.sin((1 - t) * th) / s, wb = Math.sin(t * th) / s;
  return a.map((v, i) => wa * v + wb * b[i]);
}
// shortest rotation taking unit vector a to unit vector b
export function rotBetween(a, b) {
  const c = dot(a, b), v = cross(a, b), s = norm(v);
  if (s < 1e-9) {
    if (c > 0) return I3();
    const p = Math.abs(a[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    return axisAngle(scl(unit(cross(a, p)), Math.PI));
  }
  return axisAngle(scl(v, Math.atan2(s, c) / s));
}
// rotation whose columns map frame (a1, a2) onto (b1, b2): first axes exact, second as close as possible
export function frameAlign(a1, a2, b1, b2) {
  const fa = basis(a1, a2), fb = basis(b1, b2);
  return mul3(fb, tr3(fa));
}
function basis(u, v) {                  // columns: u, w, u x w with w = v orthogonalised
  const x = unit(u), w = unit(sub(v, scl(x, dot(v, x)))), z = cross(x, w);
  return [x[0], w[0], z[0], x[1], w[1], z[1], x[2], w[2], z[2]];
}

export class Body {
  constructor(meta) {
    this.meta = meta;
    this.nJ = meta.joints.length;
    this.parents = meta.parents;
    this.J0 = meta.joint_pos;
    this.B = meta.bone_orient.map((m) => m.flat());
    this.boneAxis = this.B.map((b) => [b[2], b[5], b[8]]);
    this.rig = meta.rig;
    this.nD = meta.rig.names.length;
    this.index = Object.fromEntries(meta.joints.map((n, i) => [n, i]));
    this.setIdentity(new Float32Array(meta.id.names.length));
  }
  setIdentity(c) {                       // joint positions follow identity linearly
    this.idCoeffs = c;
    const jb = this.meta.id.joint_basis;
    this.J = this.J0.map((p, j) => {
      const q = p.slice();
      for (let k = 0; k < c.length; k++) if (c[k]) for (let a = 0; a < 3; a++) q[a] += c[k] * jb[k][j][a];
      return q;
    });
  }
  // rot: array of nJ local world-aligned 3x3; trans: root translation
  fk(rot, trans = [0, 0, 0]) {
    const G = new Array(this.nJ), P = new Array(this.nJ), J = this.J;
    for (let j = 0; j < this.nJ; j++) {
      const p = this.parents[j];
      if (p < 0) { G[j] = rot[j]; P[j] = add(J[j], trans); }
      else { G[j] = mul3(G[p], rot[j]); P[j] = add(P[p], mv3(G[p], sub(J[j], J[p]))); }
    }
    return { G, P };
  }
  // 88 deformation transforms as {R, t} with v' = R v + t (bind-pose vertices)
  rigTransforms(rot, G, P) {
    const { control, driver, fraction } = this.rig, out = new Array(this.nD);
    for (let d = 0; d < this.nD; d++) {
      const c = control[d];
      let R = G[c];
      if (driver[d] >= 0) {
        const k = driver[d], ax = this.boneAxis[c], q = rotToQuat(rot[k]);
        const tw = 2 * Math.atan2(q[1] * ax[0] + q[2] * ax[1] + q[3] * ax[2], q[0]);
        const s = fraction[d] - (k === c ? 1 : 0);
        R = mul3(G[c], axisAngle(scl(ax, s * tw)));
      }
      out[d] = { R, t: sub(P[c], mv3(R, this.J[c])) };
    }
    return out;
  }
  // CPU skinning (for STL export and tests). bind: Float32Array V*3, skinIdx Uint8 V*8, skinW Float32 V*8
  skin(bind, skinIdx, skinW, X) {
    const V = bind.length / 3, out = new Float32Array(V * 3);
    for (let v = 0; v < V; v++) {
      const x = bind[3 * v], y = bind[3 * v + 1], z = bind[3 * v + 2];
      let ox = 0, oy = 0, oz = 0;
      for (let i = 0; i < 8; i++) {
        const w = skinW[8 * v + i]; if (!w) continue;
        const { R, t } = X[skinIdx[8 * v + i]];
        ox += w * (R[0] * x + R[1] * y + R[2] * z + t[0]);
        oy += w * (R[3] * x + R[4] * y + R[5] * z + t[1]);
        oz += w * (R[6] * x + R[7] * y + R[8] * z + t[2]);
      }
      out[3 * v] = ox; out[3 * v + 1] = oy; out[3 * v + 2] = oz;
    }
    return out;
  }
  boneToWorld(j, rBone) { return mv3(this.B[j], rBone); }
  worldToBone(j, rWorld) { return mv3(tr3(this.B[j]), rWorld); }
}
