// Simulated head movement: the head-free model should hold up where the head-fixed regression fails.
import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluate, evaluateGeometric, fitCalibration, fitGeometric, headPose } from '../../docs/tracker.js';

const W = 1440, H = 900, PXCM = 45, CY = -30; // camera ~0.7 cm above the top edge
const rad = Math.PI / 180;
let seed = 11;
const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) - 0.5;
const gauss = () => rand() + rand() + rand();

function rotation(yaw, pitch, roll) {
  const [cy, sy, cp, sp, cr, sr] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch), Math.cos(roll), Math.sin(roll)];
  const rz = [[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], rx = [[1, 0, 0], [0, cp, -sp], [0, sp, cp]];
  const mul = (a, b) => a.map((row) => b[0].map((_, j) => row.reduce((s, v, k) => s + v * b[k][j], 0)));
  return mul(mul(rz, ry), rx);
}

// One observation of a person at head pose `pose` looking at screen point (fx, fy).
function observe(pose, fx, fy) {
  const R = rotation(pose.yaw * rad, pose.pitch * rad, pose.roll * rad);
  const off = [0, 3, 7]; // eye midpoint in the head frame, cm
  const E = [0, 1, 2].map((i) => pose.t[i] + R[i][0] * off[0] + R[i][1] * off[1] + R[i][2] * off[2]);
  const P = [(fx * W - W / 2) / -PXCM, (fy * H - CY) / -PXCM, 0];
  let g = P.map((v, i) => v - E[i]);
  const n = Math.hypot(...g);
  g = g.map((v) => v / n);
  const dh = [0, 1, 2].map((j) => R[0][j] * g[0] + R[1][j] * g[1] + R[2][j] * g[2]); // R^T g
  const th = Math.atan2(dh[0], dh[2]), ph = Math.asin(dh[1]);
  const u = 0.5 + 0.22 * Math.sin(th) + 0.02 * Math.sin(pose.yaw * rad) + 0.004 * gauss();
  const v = 0.12 * Math.sin(ph) + 0.004 * gauss();
  const matrix = [R[0][0], R[0][1], R[0][2], pose.t[0], R[1][0], R[1][1], R[1][2], pose.t[1], R[2][0], R[2][1], R[2][2], pose.t[2], 0, 0, 0, 1];
  const geo = { E, R, u, v, lookH: 1.5 * th + 0.05 * gauss(), lookV: 1.2 * ph + 0.05 * gauss(), lid: 0.3 + 0.25 * Math.sin(ph) + 0.01 * gauss(), blink: 0 };
  const hp = headPose([[R[0][0], R[0][1], R[0][2], pose.t[0]], [R[1][0], R[1][1], R[1][2], pose.t[1]], [R[2][0], R[2][1], R[2][2], pose.t[2]]]);
  const flat = [u, 0, u, 0, geo.lookH, geo.lookV, hp.head_yaw, hp.head_pitch, hp.head_roll, hp.head_tx, hp.head_ty, hp.head_tz];
  flat[1] = flat[3] = v;
  return { geo, flat, matrix };
}

const GRID = [[0.1, 0.1], [0.5, 0.1], [0.9, 0.1], [0.1, 0.5], [0.5, 0.5], [0.9, 0.5], [0.1, 0.9], [0.5, 0.9], [0.9, 0.9]];
const POSES = [
  { t: [0, -4, -55], yaw: 0, pitch: -5, roll: 0 },
  { t: [-6, -3, -52], yaw: 8, pitch: -4, roll: 3 },
  { t: [5, -6, -45], yaw: -7, pitch: -8, roll: -2 },
];
const NEW_POSES = [
  { t: [8, -1, -60], yaw: -10, pitch: 0, roll: 4 },
  { t: [-4, -8, -48], yaw: 5, pitch: -11, roll: -3 },
];

function session(poses, points, idOffset) {
  const out = { geo: [], flat: [], y: [], g: [] };
  poses.forEach((pose, r) => points.forEach((pt, i) => {
    for (let k = 0; k < 8; k++) {
      const jitter = { ...pose, t: pose.t.map((v) => v + 0.3 * gauss()), yaw: pose.yaw + 0.5 * gauss(), pitch: pose.pitch + 0.5 * gauss() };
      const o = observe(jitter, pt[0], pt[1]);
      out.geo.push(o.geo); out.flat.push(o.flat); out.y.push(pt); out.g.push(idOffset + r * 100 + i);
    }
  }));
  return out;
}

test('head-free model holds under head movement; head-fixed regression does not', () => {
  const screen = [W, H];
  const cal = session(POSES, GRID, 0);
  const val = session(NEW_POSES, [[0.25, 0.25], [0.75, 0.25], [0.5, 0.6], [0.25, 0.8], [0.75, 0.8]], 1000);

  const geo = fitGeometric(cal.geo, cal.y, cal.g, screen, 38); // deliberately wrong px/cm guess
  const geoErr = evaluateGeometric(geo, val.geo, val.y);

  const first = cal.g.map((g) => g < 100);
  const pick = (a) => a.filter((_, i) => first[i]);
  const fixed = fitCalibration(pick(cal.flat), pick(cal.y), pick(cal.g), screen);
  const fixedErr = evaluate(fixed, val.flat, val.y, screen);
  const ridgeAll = fitCalibration(cal.flat, cal.y, cal.g, screen);
  const ridgeAllErr = evaluate(ridgeAll, val.flat, val.y, screen);

  console.log(`held-out error on new head poses: head-free ${geoErr.toFixed(0)} px, head-fixed ${fixedErr.toFixed(0)} px, ` +
    `head-fixed fitted on all poses ${ridgeAllErr.toFixed(0)} px; fitted px/cm ${geo.pxPerCm.toFixed(1)} (true ${PXCM})`);
  assert.ok(geoErr < 60, `head-free error ${geoErr}`);
  assert.ok(geoErr < 0.5 * fixedErr);
  assert.ok(geoErr < ridgeAllErr);
});
