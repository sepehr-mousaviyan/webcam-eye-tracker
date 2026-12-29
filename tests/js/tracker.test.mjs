import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluate, fitCalibration, headPose, matrixRows, predict } from '../../docs/tracker.js';

test('matrix layout is detected from the translation', () => {
  const rows = [[1, 0, 0, 1.5], [0, 1, 0, -4], [0, 0, 1, -50], [0, 0, 0, 1]];
  const rowMajor = rows.flat();
  const colMajor = [0, 1, 2, 3].flatMap((c) => rows.map((r) => r[c]));
  assert.deepEqual(matrixRows(rowMajor), rows);
  assert.deepEqual(matrixRows(colMajor), rows);
  const pose = headPose(rows);
  assert.equal(pose.head_tz, -50);
  assert.ok(Math.abs(pose.head_yaw) < 1e-9 && Math.abs(pose.head_pitch) < 1e-9);
});

test('calibration recovers a known mapping and reports held-out error', () => {
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) - 0.5;
  const screen = [1600, 900];
  const make = (targets, offset) => {
    const x = [], y = [], g = [];
    targets.forEach((t, i) => {
      for (let k = 0; k < 8; k++) {
        x.push([t[0] * 2 + 0.01 * rand(), t[1] - 0.5 + 0.01 * rand(), rand(), rand()]);
        y.push(t);
        g.push(offset + i);
      }
    });
    return [x, y, g];
  };
  const cal = [[0.1, 0.1], [0.5, 0.1], [0.9, 0.1], [0.1, 0.5], [0.5, 0.5], [0.9, 0.5], [0.1, 0.9], [0.5, 0.9], [0.9, 0.9]];
  const [x, y, g] = make(cal, 0);
  const model = fitCalibration(x, y, g, screen);
  assert.ok(model.cvErrorPx < 25, `cv error ${model.cvErrorPx}`);
  const [xv, yv] = make([[0.3, 0.3], [0.7, 0.7]], 100);
  assert.ok(evaluate(model, xv, yv, screen) < 25);
  const p = predict(model, [1.4, 0.2, 0, 0]);
  assert.ok(Math.abs(p[0] - 0.7) < 0.03 && Math.abs(p[1] - 0.7) < 0.03);
});
