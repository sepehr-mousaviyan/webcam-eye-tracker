// Features and calibration, ported from eye_tracker/features.py and eye_tracker/calibration.py.
// Pure functions: no DOM, no MediaPipe, so they run (and are tested) under Node too.

const R_OUTER = 33, R_INNER = 133, L_INNER = 362, L_OUTER = 263, R_IRIS = 468, L_IRIS = 473;
const R_UPPER = 159, R_LOWER = 145, L_UPPER = 386, L_LOWER = 374;

export const FEATURES = [
  'iris_r_u', 'iris_r_v', 'iris_l_u', 'iris_l_v', 'look_h', 'look_v',
  'head_yaw', 'head_pitch', 'head_roll', 'head_tx', 'head_ty', 'head_tz',
];
export const LAMBDAS = [0.01, 0.1, 1, 10, 100];

function irisPosition(a, b, iris) {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const cx = iris[0] - a[0], cy = iris[1] - a[1];
  const w2 = dx * dx + dy * dy;
  if (w2 < 1e-9) return [NaN, NaN];
  return [(cx * dx + cy * dy) / w2, (dx * cy - dy * cx) / w2];
}

// MediaPipe's 4x4 face->camera matrix as rows. The flat array may be row- or column-major;
// the translation (tz is tens of cm, negative) tells which.
export function matrixRows(data) {
  const colMajor = Math.abs(data[14]) > Math.abs(data[11]);
  return [0, 1, 2, 3].map((r) => [0, 1, 2, 3].map((c) => (colMajor ? data[c * 4 + r] : data[r * 4 + c])));
}

export function headPose(m) {
  const n = [0, 1, 2].map((c) => Math.hypot(m[0][c], m[1][c], m[2][c]) || 1);
  const r = (i, j) => m[i][j] / n[j];
  const deg = 180 / Math.PI;
  return {
    head_yaw: Math.asin(Math.max(-1, Math.min(1, -r(2, 0)))) * deg,
    head_pitch: Math.atan2(r(2, 1), r(2, 2)) * deg,
    head_roll: Math.atan2(r(1, 0), r(0, 0)) * deg,
    head_tx: m[0][3], head_ty: m[1][3], head_tz: m[2][3],
  };
}

// landmarks: [{x, y, z}] normalised; blend: {name: score}; matrix: flat 16 numbers; w, h: frame size.
export function landmarkFeatures(landmarks, blend, matrix, w, h) {
  const p = (i) => [landmarks[i].x * w, landmarks[i].y * h];
  const g = (k) => blend[k] ?? 0;
  const [iris_r_u, iris_r_v] = irisPosition(p(R_OUTER), p(R_INNER), p(R_IRIS));
  const [iris_l_u, iris_l_v] = irisPosition(p(L_INNER), p(L_OUTER), p(L_IRIS));
  return {
    iris_r_u, iris_r_v, iris_l_u, iris_l_v,
    look_h: 0.5 * (g('eyeLookOutLeft') + g('eyeLookInRight') - g('eyeLookInLeft') - g('eyeLookOutRight')),
    look_v: 0.5 * (g('eyeLookUpLeft') + g('eyeLookUpRight') - g('eyeLookDownLeft') - g('eyeLookDownRight')),
    ...headPose(matrixRows(matrix)),
    blink: Math.max(g('eyeBlinkLeft'), g('eyeBlinkRight')),
  };
}

// ---- ridge regression ------------------------------------------------------------------------
function solve(a, b) {
  // Gaussian elimination with partial pivoting; a: n x n, b: n x k. Returns n x k.
  const n = a.length, k = b[0].length;
  const m = a.map((row, i) => [...row, ...b[i]]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(m[r][c]) > Math.abs(m[piv][c])) piv = r;
    [m[c], m[piv]] = [m[piv], m[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = m[r][c] / m[c][c];
      for (let j = c; j < n + k; j++) m[r][j] -= f * m[c][j];
    }
  }
  return m.map((row, i) => row.slice(n).map((v) => v / m[i][i]));
}

function ridge(x, y, lam) {
  const n = x.length, f = x[0].length;
  const mean = Array(f).fill(0), scale = Array(f).fill(0);
  for (const row of x) row.forEach((v, j) => (mean[j] += v / n));
  for (const row of x) row.forEach((v, j) => (scale[j] += (v - mean[j]) ** 2 / n));
  for (let j = 0; j < f; j++) scale[j] = Math.sqrt(scale[j]) > 1e-8 ? Math.sqrt(scale[j]) : 1;
  const z = x.map((row) => row.map((v, j) => (v - mean[j]) / scale[j]));
  const intercept = [0, 1].map((d) => y.reduce((s, t) => s + t[d], 0) / n);
  const a = Array.from({ length: f }, (_, i) => Array.from({ length: f }, (_, j) => z.reduce((s, r) => s + r[i] * r[j], 0) + (i === j ? lam * n : 0)));
  const b = Array.from({ length: f }, (_, i) => [0, 1].map((d) => z.reduce((s, r, k) => s + r[i] * (y[k][d] - intercept[d]), 0)));
  return { mean, scale, weights: solve(a, b), intercept };
}

export function predict(model, row) {
  const out = [...model.intercept];
  row.forEach((v, j) => {
    const zv = (v - model.mean[j]) / model.scale[j];
    out[0] += zv * model.weights[j][0];
    out[1] += zv * model.weights[j][1];
  });
  return out;
}

const errPx = (p, t, screen) => Math.hypot((p[0] - t[0]) * screen[0], (p[1] - t[1]) * screen[1]);
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const median = (a) => { const s = [...a].sort((p, q) => p - q); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

function lotoErrors(x, y, groups, lam, screen) {
  const err = Array(x.length);
  for (const g of new Set(groups)) {
    const tr = [], te = [];
    groups.forEach((gi, i) => (gi === g ? te : tr).push(i));
    const m = ridge(tr.map((i) => x[i]), tr.map((i) => y[i]), lam);
    for (const i of te) err[i] = errPx(predict(m, x[i]), y[i], screen);
  }
  return err;
}

// x: samples x features, y: [[fx, fy]] viewport fractions, groups: target id per sample, screen: [w, h] px.
export function fitCalibration(x, y, groups, screen, lambdas = LAMBDAS) {
  const nTargets = new Set(groups).size;
  if (nTargets < 5) throw new Error(`need samples from at least 5 targets, got ${nTargets}`);
  if (x.length < x[0].length + 2) throw new Error(`too few usable samples: ${x.length}`);
  const choose = () => lambdas.map((l) => [mean(lotoErrors(x, y, groups, l, screen)), l]).sort((a, b) => a[0] - b[0])[0][1];
  let lam = choose();
  const nStart = x.length;
  for (let pass = 0; pass < 6; pass++) {
    const e = lotoErrors(x, y, groups, lam, screen);
    const med = median(e);
    const mad = median(e.map((v) => Math.abs(v - med))) || 1e-9;
    const keep = e.map((v) => v <= med + 4 * 1.4826 * mad);
    const kept = keep.filter(Boolean).length;
    if (kept === x.length) break;
    if (kept < Math.max(x[0].length + 2, 0.75 * nStart) || new Set(groups.filter((_, i) => keep[i])).size < nTargets) break;
    [x, y, groups] = [x, y, groups].map((a) => a.filter((_, i) => keep[i]));
    lam = choose();
  }
  const cv = lotoErrors(x, y, groups, lam, screen);
  return { ...ridge(x, y, lam), lam, cvErrorPx: mean(cv), nSamples: x.length, nDropped: nStart - x.length };
}

export function evaluate(model, x, y, screen) {
  if (!x.length) return null;
  return mean(x.map((row, i) => errPx(predict(model, row), y[i], screen)));
}

// ---- head-free mode: 3D gaze ray -> screen plane ---------------------------------------------
// Camera frame as MediaPipe reports it (OpenGL: x right, y up, face at negative z, cm). The eye
// sits at E; the gaze leaves it along R * d(theta, phi), where R is the head rotation and theta/phi
// are eye-in-head angles from the iris position. The ray meets the screen plane (z = 0, the camera
// sits in it) at P, and an affine map takes P (cm) to screen pixels. Head translation and rotation
// enter through E and R, so the fitted mapping holds when the head moves.

const FOCAL_FOVY = 63; // MediaPipe's face geometry camera

export function geoFeatures(landmarks, blend, matrix, w, h) {
  const m = matrixRows(matrix);
  const n = [0, 1, 2].map((c) => Math.hypot(m[0][c], m[1][c], m[2][c]) || 1);
  const R = [0, 1, 2].map((i) => [0, 1, 2].map((j) => m[i][j] / n[j]));
  const f = h / 2 / Math.tan((FOCAL_FOVY / 2) * Math.PI / 180);
  const depth = Math.abs(m[2][3]);
  const ix = ((landmarks[R_IRIS].x + landmarks[L_IRIS].x) / 2) * w, iy = ((landmarks[R_IRIS].y + landmarks[L_IRIS].y) / 2) * h;
  const base = landmarkFeatures(landmarks, blend, matrix, w, h);
  const p = (i) => [landmarks[i].x * w, landmarks[i].y * h];
  const dist = (a, b) => Math.hypot(p(a)[0] - p(b)[0], p(a)[1] - p(b)[1]);
  // Eyelid opening per eye width: the lids follow vertical gaze, which the iris alone shows poorly.
  const lid = 0.5 * (dist(R_UPPER, R_LOWER) / dist(R_OUTER, R_INNER) + dist(L_UPPER, L_LOWER) / dist(L_INNER, L_OUTER));
  return {
    E: [((ix - w / 2) / f) * depth, (-(iy - h / 2) / f) * depth, m[2][3]],
    R,
    u: (base.iris_r_u + base.iris_l_u) / 2,
    v: (base.iris_r_v + base.iris_l_v) / 2,
    lookH: base.look_h,
    lookV: base.look_v,
    lid,
    blink: base.blink,
  };
}

// Eye-in-head angles (radians) from p: [h0, h1, h2, v0, v1, v2, v3, ax, ay, cx, cy].
export function eyeAngles(p, g) {
  return [p[0] * g.u + p[1] * g.lookH + p[2], p[3] * g.v + p[4] * g.lookV + p[5] * (g.lid ?? 0) + p[6]];
}

// Returns screen pixels.
function project(p, g) {
  const [th, ph] = eyeAngles(p, g);
  const d = [Math.sin(th) * Math.cos(ph), Math.sin(ph), Math.cos(th) * Math.cos(ph)];
  const r = g.R.map((row) => row[0] * d[0] + row[1] * d[1] + row[2] * d[2]);
  if (r[2] < 0.1) return [NaN, NaN]; // ray almost parallel to the screen
  const s = -g.E[2] / r[2];
  return [p[7] * (g.E[0] + s * r[0]) + p[9], p[8] * (g.E[1] + s * r[1]) + p[10]];
}

function lstsq(rows, rhs) {
  const k = rows[0].length;
  const a = Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => rows.reduce((s, r) => s + r[i] * r[j], 0) + (i === j ? 1e-9 : 0)));
  const b = Array.from({ length: k }, (_, i) => [rows.reduce((s, r, n) => s + r[i] * rhs[n], 0)]);
  return solve(a, b).map((v) => v[0]);
}

const ROBUST = 200;

// Levenberg-Marquardt on pixel residuals plus a soft prior on the cm -> px scale.
function levenberg(p, gs, ys, prior) {
  const res = (q) => {
    const out = [];
    gs.forEach((g, i) => {
      const s = project(q, g).map((v) => (Number.isFinite(v) ? v : 1e5));
      // Eyes don't rotate past ~45 deg in the head; without this a weak signal can fit nonsense angles.
      const over = eyeAngles(q, g).reduce((t, a) => t + Math.max(0, Math.abs(a) - 0.8), 0);
      // Robust: residuals beyond ~200 px count less, so a few bad frames can't drag the fit.
      out.push(ROBUST * Math.asinh((s[0] - ys[i][0]) / ROBUST), ROBUST * Math.asinh((s[1] - ys[i][1]) / ROBUST), 2000 * over);
    });
    out.push(prior.w * (q[7] - prior.ax), prior.w * (q[8] - prior.ay));
    return out;
  };
  let r = res(p), cost = r.reduce((s, v) => s + v * v, 0), lam = 1e-3;
  for (let it = 0; it < 100; it++) {
    const J = p.map((_, k) => {
      const q = [...p];
      const step = 1e-6 * Math.max(1, Math.abs(p[k]));
      q[k] += step;
      return res(q).map((v, i) => (v - r[i]) / step);
    });
    const A = J.map((ji) => J.map((jj) => ji.reduce((s, v, i) => s + v * jj[i], 0)));
    const b = J.map((ji) => [-ji.reduce((s, v, i) => s + v * r[i], 0)]);
    let improved = false;
    for (let tries = 0; tries < 10 && !improved; tries++) {
      const delta = solve(A.map((row, i) => row.map((v, j) => v + (i === j ? lam * (A[i][i] || 1) : 0))), b).map((v) => v[0]);
      const q = p.map((v, k) => v + delta[k]);
      const rq = res(q), cq = rq.reduce((s, v) => s + v * v, 0);
      if (Number.isFinite(cq) && cq < cost) {
        const rel = (cost - cq) / cost;
        [p, r, cost, lam, improved] = [q, rq, cq, lam / 3, true];
        if (rel < 1e-9) return p;
      } else lam *= 4;
    }
    if (!improved) break;
  }
  return p;
}

// gs: geoFeatures per sample, y: [[fx, fy]] viewport fractions, screen: [w, h] px, pxPerCm: px per cm guess.
export function fitGeometric(gs, y, groups, screen, pxPerCm = 40, scaleKnown = false) {
  const nTargets = new Set(groups).size;
  if (nTargets < 5) throw new Error(`need samples from at least 5 targets, got ${nTargets}`);
  const ys = y.map((t) => [t[0] * screen[0], t[1] * screen[1]]);
  // Screen right is the camera's -x and screen down its -y (camera above the screen, facing the user).
  const ax = -pxPerCm, ay = -pxPerCm;
  // Linear start: small angles, head direction from R's third column.
  const init = (axis) => {
    const a = axis ? ay : ax;
    const rows = [], rhs = [];
    gs.forEach((g, i) => {
      const D = Math.abs(g.E[2]);
      const head = g.R[axis][2] / g.R[2][2];
      const fs = axis ? [g.v, g.lookV, g.lid ?? 0] : [g.u, g.lookH];
      rows.push([...fs.map((f) => a * D * f), a * D, 1]);
      rhs.push(ys[i][axis] - a * (g.E[axis] + D * head));
    });
    return lstsq(rows, rhs);
  };
  const [h0, h1, h2, cx] = init(0), [v0, v1, v2, v3, cy] = init(1);
  // The scale may drift ~15% (screen size given) or ~50% (guessed) before it costs a 50 px residual.
  const prior = { ax, ay, w: 50 / ((scaleKnown ? 0.15 : 0.5) * pxPerCm) };
  let p = levenberg([h0, h1, h2, v0, v1, v2, v3, ax, ay, cx, cy], gs, ys, prior);
  // One outlier pass, as in the head-fixed fit.
  const err = gs.map((g, i) => errPx(project(p, g).map((v, k) => v / screen[k]), y[i], screen));
  const med = median(err), mad = median(err.map((e) => Math.abs(e - med))) || 1e-9;
  const keep = err.map((e) => e <= med + 4 * 1.4826 * mad);
  let nDropped = 0;
  if (keep.filter(Boolean).length >= 0.75 * gs.length && keep.some((k) => !k)) {
    nDropped = keep.filter((k) => !k).length;
    p = levenberg(p, gs.filter((_, i) => keep[i]), ys.filter((_, i) => keep[i]), prior);
  }
  const fit = gs.map((g, i) => errPx(project(p, g).map((v, k) => v / screen[k]), y[i], screen)).filter((_, i) => keep[i]);
  return { type: 'geometric', p, screen, fitErrorPx: mean(fit), nSamples: gs.length - nDropped, nDropped, pxPerCm: -p[7] };
}

// Viewport fractions, or null when the geometry gives nothing sensible (ray parallel to the
// screen, or a point far off it).
export function predictGeometric(model, g) {
  const s = project(model.p, g);
  const f = [s[0] / model.screen[0], s[1] / model.screen[1]];
  return f.every((v) => Number.isFinite(v) && v > -0.5 && v < 1.5) ? f : null;
}

export function evaluateGeometric(model, gs, y) {
  if (!gs.length) return null;
  const clip = (v) => Math.min(1.5, Math.max(-0.5, Number.isFinite(v) ? v : 0.5));
  return mean(gs.map((g, i) => errPx(project(model.p, g).map((v, k) => clip(v / model.screen[k])), y[i], model.screen)));
}

// ---- when to trust a frame -------------------------------------------------------------------
// Measured on real frames (README, "Limits"): with a quarter of the face out of the picture
// MediaPipe still reports a face, but the iris position is off by ~4 deg of gaze, so frames whose
// landmarks reach the image border are dropped. Head angles beyond these are not trusted: the far
// eye's iris starts to hide behind the nose and lids.
export const LIMITS = { edge: 0.01, yaw: 35, pitch: 30 };

export function untrackable(landmarks, f) {
  if (!landmarks || !f) return 'no face';
  const e = LIMITS.edge;
  if (landmarks.some((p) => p.x < e || p.x > 1 - e || p.y < e || p.y > 1 - e)) return 'edge';
  if (Math.abs(f.head_yaw) > LIMITS.yaw || Math.abs(f.head_pitch) > LIMITS.pitch) return 'turned';
  return null;
}
