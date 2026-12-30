// Simulated head movement: the head-free model should hold up where the head-fixed regression fails.
import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluate, evaluateGeometric, fitCalibration, fitGeometric, predictGeometric } from '../../docs/tracker.js';
import { GRID, NEW_POSES, POSES, PXCM, W, H, observe, session } from './sim.mjs';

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

// How far the head-free model holds when the head goes beyond the calibration positions.
test('head-free error vs head pose (limits table)', () => {
  const screen = [W, H];
  const cal = session(POSES, GRID, 0);
  const model = fitGeometric(cal.geo, cal.y, cal.g, screen, PXCM, true);
  const dots = [[0.2, 0.2], [0.8, 0.2], [0.5, 0.5], [0.2, 0.8], [0.8, 0.8]];
  const err = (pose) => {
    let s = 0;
    for (const d of dots) for (let k = 0; k < 6; k++) {
      const o = observe(pose, d[0], d[1]);
      const p = predictGeometric(model, o.geo);
      s += Math.hypot((p[0] - d[0]) * W, (p[1] - d[1]) * H);
    }
    return s / (dots.length * 6);
  };
  const base = { t: [0, -4, -55], yaw: 0, pitch: -5, roll: 0 };
  const rows = [];
  for (const yaw of [-30, -20, -10, 0, 10, 20, 30]) rows.push([`yaw ${yaw}`, err({ ...base, yaw })]);
  for (const pitch of [-25, -15, 5, 15]) rows.push([`pitch ${pitch}`, err({ ...base, pitch })]);
  for (const roll of [-30, -15, 15, 30]) rows.push([`roll ${roll}`, err({ ...base, roll })]);
  for (const x of [-15, -10, 10, 15]) rows.push([`x ${x} cm`, err({ ...base, t: [x, -4, -55] })]);
  for (const y of [-12, 4]) rows.push([`y ${y} cm`, err({ ...base, t: [0, y, -55] })]);
  for (const z of [-35, -45, -70, -85]) rows.push([`distance ${-z} cm`, err({ ...base, t: [0, -4, z] })]);
  console.log(rows.map(([k, v]) => `${k}: ${v.toFixed(0)} px`).join(' | '));
  for (const [k, v] of rows) assert.ok(v < 150, `${k}: ${v}`);
});
