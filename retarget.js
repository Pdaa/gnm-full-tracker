// Retargeting: MediaPipe pose (33 world landmarks) and hand (21 landmarks)
// -> local joint rotations of GNM Body (world-aligned, see kin.js).
// Landmarks must already be in GNM axes: x = the person's left, y = up,
// z = forward (out of the chest). MediaPipe's camera axes map as (x, -y, -z).
import {I3, mul3, tr3, mv3, sub, add, scl, dot, cross, norm, unit, rotBetween, frameAlign,
        rotToQuat, quatToRot, slerp} from './kin.js';

export const LM = {nose: 0, leye: 2, reye: 5, lear: 7, rear: 8, lsh: 11, rsh: 12, lel: 13, rel: 14,
  lwr: 15, rwr: 16, lpinky: 17, rpinky: 18, lindex: 19, rindex: 20, lthumb: 21, rthumb: 22,
  lhip: 23, rhip: 24, lknee: 25, rknee: 26, lank: 27, rank: 28, lheel: 29, rheel: 30, lfoot: 31, rfoot: 32};
export const POSE_CONNECTIONS = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28], [27, 29], [29, 31], [27, 31], [28, 30], [30, 32], [28, 32],
  [15, 17], [15, 19], [17, 19], [15, 21], [16, 18], [16, 20], [18, 20], [16, 22], [0, 2], [0, 5], [2, 7], [5, 8], [9, 10]];
export const HAND_CONNECTIONS = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
const FINGERS = [['thumb', [1, 2, 3, 4]], ['index', [5, 6, 7, 8]], ['middle', [9, 10, 11, 12]], ['ring', [13, 14, 15, 16]], ['pinky', [17, 18, 19, 20]]];

const mid = (a, b) => scl(add(a, b), 0.5);
const smooth = (a, b, x) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const qpow = (R, t) => quatToRot(slerp([1, 0, 0, 0], rotToQuat(R), t));   // fraction of a rotation
const orth = (v, axis) => sub(v, scl(axis, dot(v, axis)));

export class Retargeter {
  constructor(body, bind) {
    this.body = body; this.bind = bind;
    this.j = body.index;
    this.update();
  }
  vert(i) { return [this.bind[3 * i], this.bind[3 * i + 1], this.bind[3 * i + 2]]; }
  // rest-pose reference vectors; call again after the body shape changes
  update() {
    const J = this.body.J, j = this.j, lv = this.body.meta.lm_vertices;
    this.hipX0 = sub(J[j.left_leg], J[j.right_leg]);
    this.chestX0 = sub(J[j.left_arm], J[j.right_arm]);
    this.up0 = sub(mid(J[j.left_arm], J[j.right_arm]), mid(J[j.left_leg], J[j.right_leg]));
    const earL = this.vert(lv.ear_l), earR = this.vert(lv.ear_r), nose = this.vert(lv.nose);
    this.headX0 = sub(earL, earR); this.headF0 = sub(nose, mid(earL, earR));
    this.limb = {};
    for (const s of ['left', 'right']) {
      const arm = [j[`${s}_arm`], j[`${s}_elbow`], j[`${s}_hand`]], leg = [j[`${s}_leg`], j[`${s}_knee`], j[`${s}_foot`]];
      const au = sub(J[arm[1]], J[arm[0]]), af = sub(J[arm[2]], J[arm[1]]);
      const lu = sub(J[leg[1]], J[leg[0]]), lf = sub(J[leg[2]], J[leg[1]]);
      const h = j[`${s}_hand`];
      this.limb[s] = {
        arm, leg, au, af, an: unit(cross(au, [0, 0, 1])),       // elbow bends the hand forward
        lu, lf, ln: [1, 0, 0],                                    // knee bends the shin back
        foot: sub(J[j[`${s}_toe_base`]], J[j[`${s}_foot`]]),
        handDir: sub(mid(J[j[`${s}_hand_index_1`]], J[j[`${s}_hand_pinky_1`]]), J[h]),
        handDirMid: sub(J[j[`${s}_hand_middle_1`]], J[h]),
        handSide: sub(J[j[`${s}_hand_index_1`]], J[j[`${s}_hand_pinky_1`]]),
      };
    }
  }
  // W: 33 landmarks [x,y,z] in GNM axes; vis: 33 visibilities;
  // hands: {left: 21x[x,y,z] | null, right: ...}; opts: {legs: bool}
  solve(W, vis, hands = {}, opts = {}) {
    const B = this.body, j = this.j, nJ = B.nJ;
    const L = Array.from({length: nJ}, I3), G = new Array(nJ);
    const v = (i) => vis[i] ?? 1;
    const P = (i) => W[i];
    const conf = {};
    // --- hips: hip line + half of the torso lean (the spine takes the rest)
    const upO = sub(mid(P(LM.lsh), P(LM.rsh)), mid(P(LM.lhip), P(LM.rhip)));
    const upW = [0, norm(upO), 0];
    const upHip = dot(unit(upO), [0, 1, 0]) > -0.2 ? add(upO, upW) : upO;
    G[0] = frameAlign(this.hipX0, this.up0, sub(P(LM.lhip), P(LM.rhip)), upHip);
    L[0] = G[0];
    // --- spine: shoulder line + torso up, spread over 3 joints
    const Gc = frameAlign(this.chestX0, this.up0, sub(P(LM.lsh), P(LM.rsh)), upO);
    const Ls = qpow(mul3(tr3(G[0]), Gc), 1 / 3);
    L[j.spine_1] = Ls; L[j.spine_2] = Ls; L[j.spine_3] = Ls;
    G[j.spine_1] = mul3(G[0], Ls); G[j.spine_2] = mul3(G[j.spine_1], Ls); G[j.spine_3] = mul3(G[j.spine_2], Ls);
    const Gch = G[j.spine_3];
    // --- neck + head: ears and nose
    const earM = mid(P(LM.lear), P(LM.rear));
    // head orientation: from the face tracker when it has the face (much more precise), else ears + nose
    const Gh = opts.headG || frameAlign(this.headX0, this.headF0, sub(P(LM.lear), P(LM.rear)), sub(P(LM.nose), earM));
    const Qh = mul3(tr3(Gch), Gh);
    conf.head = opts.headG ? 1 : Math.min(v(LM.nose), Math.max(v(LM.lear), v(LM.rear)));
    const Ln = qpow(Qh, 0.4 * smooth(0.2, 0.6, conf.head)), Lh = qpow(Qh, 0.6 * smooth(0.2, 0.6, conf.head));
    L[j.neck] = Ln; L[j.head] = Lh; G[j.neck] = mul3(Gch, Ln); G[j.head] = mul3(G[j.neck], Lh);
    G[j.left_eye] = G[j.head]; G[j.right_eye] = G[j.head];
    // --- arms and legs
    for (const s of ['left', 'right']) {
      const S = s[0], lm = this.limb[s];
      // arm: clavicle takes a little of the arm's swing
      const sh = P(LM[`${S}sh`]), el = P(LM[`${S}el`]), wr = P(LM[`${S}wr`]);
      const cArm = smooth(0.25, 0.6, Math.min(v(LM[`${S}el`]), v(LM[`${S}wr`])));
      conf[`${s}Arm`] = cArm;
      const jc = j[`${s}_shoulder`];
      const swing = rotBetween(unit(mv3(Gch, lm.au)), unit(sub(el, sh)));
      L[jc] = qpow(mul3(mul3(tr3(Gch), swing), Gch), 0.2 * cArm);
      G[jc] = mul3(Gch, L[jc]);
      this.limbChain(L, G, jc, lm.arm, lm.au, lm.af, lm.an, sh, el, wr, cArm, null);
      // hand: from the hand model if present, else the pose's wrist/index/pinky points
      const jh = lm.arm[2], je = lm.arm[1];
      const hand = hands[s];
      if (hand) {
        const Ght = frameAlign(lm.handDirMid, lm.handSide, sub(hand[9], hand[0]), sub(hand[5], hand[17]));
        L[jh] = mul3(tr3(G[je]), Ght); G[jh] = Ght;
        this.fingers(L, G, s, hand);
        conf[`${s}Hand`] = 1;
      } else {
        const ix = P(LM[`${S}index`]), pk = P(LM[`${S}pinky`]);
        const cH = cArm * smooth(0.3, 0.7, Math.min(v(LM[`${S}index`]), v(LM[`${S}pinky`])));
        const Ght = frameAlign(lm.handDir, lm.handSide, sub(mid(ix, pk), wr), sub(ix, pk));
        L[jh] = qpow(mul3(tr3(G[je]), Ght), 0.8 * cH); G[jh] = mul3(G[je], L[jh]);
        conf[`${s}Hand`] = cH;
        this.fingersRest(G, s);
      }
      // leg + foot
      const hp = P(LM[`${S}hip`]), kn = P(LM[`${S}knee`]), an = P(LM[`${S}ank`]), ft = P(LM[`${S}foot`]);
      const cLeg = opts.legs === false ? 0 : smooth(0.3, 0.65, Math.min(v(LM[`${S}knee`]), v(LM[`${S}ank`])));
      conf[`${s}Leg`] = cLeg;
      const footDir = sub(ft, an);
      const nFoot = v(LM[`${S}foot`]) > 0.5 ? cross(footDir, sub(an, kn)) : null;
      this.limbChain(L, G, 0, lm.leg, lm.lu, lm.lf, lm.ln, hp, kn, an, cLeg, nFoot);
      const jk = lm.leg[1], jf = lm.leg[2], jt = j[`${s}_toe_base`];
      const cF = cLeg * smooth(0.3, 0.7, v(LM[`${S}foot`]));
      const Rf = rotBetween(unit(mv3(G[jk], lm.foot)), unit(footDir));
      L[jf] = qpow(mul3(mul3(tr3(G[jk]), Rf), G[jk]), cF); G[jf] = mul3(G[jk], L[jf]);
      G[jt] = G[jf];
    }
    this.conf = conf;
    return L;
  }
  // upper bone + lower bone of a limb. parent: joint whose G is the chain's parent.
  limbChain(L, G, parent, [j0, j1], u0, f0, n0, a, b, c, conf, nHint) {
    const Gp = G[parent];
    const u = unit(sub(b, a)), f = unit(sub(c, b));
    // bend plane normal: measured when the limb is bent, else a fallback
    const nObs = cross(u, f), bend = norm(nObs);
    const Rmin = mul3(rotBetween(unit(mv3(Gp, u0)), u), Gp);
    let nFb = mv3(Rmin, n0);
    if (nHint && norm(nHint) > 1e-6) nFb = add(scl(unit(orth(nHint, u)), 0.7), scl(unit(orth(nFb, u)), 0.3));
    const w = smooth(0.12, 0.35, bend);
    let n = add(scl(bend > 1e-9 ? scl(nObs, 1 / bend) : [0, 0, 0], w), scl(unit(orth(nFb, u)), 1 - w));
    n = orth(n, u);
    if (norm(n) < 1e-6) n = orth(nFb, u);
    const G0 = frameAlign(u0, n0, u, n);
    let L0 = mul3(tr3(Gp), G0);
    L0 = conf < 1 ? qpow(L0, conf) : L0;
    L[j0] = L0; G[j0] = mul3(Gp, L0);
    const R1 = rotBetween(unit(mv3(G[j0], f0)), f);
    let L1 = mul3(mul3(tr3(G[j0]), R1), G[j0]);
    L1 = conf < 1 ? qpow(L1, conf) : L1;
    L[j1] = L1; G[j1] = mul3(G[j0], L1);
  }
  fingers(L, G, s, hand) {
    const J = this.body.J, j = this.j;
    for (const [name, ids] of FINGERS) {
      let parent = j[`${s}_hand`];
      for (let k = 1; k <= 3; k++) {
        const jk = j[`${s}_hand_${name}_${k}`], jn = j[`${s}_hand_${name}_${k + 1}`];
        const d0 = sub(J[jn], J[jk]), d = sub(hand[ids[k]], hand[ids[k - 1]]);
        const R = rotBetween(unit(mv3(G[parent], d0)), unit(d));
        L[jk] = mul3(mul3(tr3(G[parent]), R), G[parent]); G[jk] = mul3(G[parent], L[jk]);
        parent = jk;
      }
      G[j[`${s}_hand_${name}_4`]] = G[parent];
    }
  }
  fingersRest(G, s) {
    const j = this.j;
    for (const [name] of FINGERS) for (let k = 1; k <= 4; k++) G[j[`${s}_hand_${name}_${k}`]] = G[j[`${s}_hand`]];
  }
}

// Mirror a pose left <-> right (world-aligned local rotations): R' = M R M, M = diag(-1, 1, 1)
export function mirrorPose(L, mirrorJoints) {
  return L.map((_, i) => { const R = L[mirrorJoints[i]]; return [R[0], -R[1], -R[2], -R[3], R[4], R[5], -R[6], R[7], R[8]]; });
}
