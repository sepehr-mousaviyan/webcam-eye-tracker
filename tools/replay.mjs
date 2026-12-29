// Refit both modes from a session log saved by the web app ("Download session log").
// usage: node tools/replay.mjs eye-tracker-log-....json
import { readFileSync } from 'node:fs';
import { FEATURES, evaluate, evaluateGeometric, fitCalibration, fitGeometric, predict, predictGeometric } from '../docs/tracker.js';

const { meta, rows } = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const screen = meta.viewport;
const pxPerCm = meta.diagonal_in ? Math.hypot(...meta.screen) / (meta.diagonal_in * 2.54) : 40;
const runs = [];
rows.forEach((r, i) => {
  if (r.phase !== 'calibration') return;
  if (i === 0 || rows[i - 1].phase !== 'calibration') runs.push({ mode: r.mode, rows: [] });
  runs.at(-1).rows.push(r);
});
const live = rows.filter((r) => r.phase === 'live' && r.f);
const range = (k) => { const v = live.map((r) => r.f[k]); return v.length ? `${Math.min(...v).toFixed(1)}..${Math.max(...v).toFixed(1)}` : '-'; };
console.log(`viewport ${screen.join('x')}, ${runs.length} calibration run(s), ${live.length} live frames`);
if (live.length) console.log(`live head range: yaw ${range('head_yaw')} deg, pitch ${range('head_pitch')} deg, x ${range('head_tx')} y ${range('head_ty')} z ${range('head_tz')} cm`);

const px = (v) => (v == null ? 'n/a' : `${v.toFixed(0)} px`);
runs.forEach((run, k) => {
  const s = run.rows.filter((r) => r.target && r.f && r.g && r.f.blink <= 0.5);
  const cal = s.filter((r) => r.target.kind === 'calibration'), val = s.filter((r) => r.target.kind === 'validation');
  const X = (a) => a.map((r) => FEATURES.map((f) => r.f[f])), Y = (a) => a.map((r) => r.target.p), G = (a) => a.map((r) => r.target.id);
  console.log(`\nrun ${k + 1} (${run.mode}): ${cal.length} calibration and ${val.length} held-out samples`);
  const fixed = fitCalibration(X(cal), Y(cal), G(cal), screen);
  const free = fitGeometric(cal.map((r) => r.g), Y(cal), G(cal), screen, pxPerCm, !!meta.diagonal_in);
  console.log(`  head-fixed model: cv ${px(fixed.cvErrorPx)}, held-out ${px(evaluate(fixed, X(val), Y(val), screen))}`);
  console.log(`  head-free model:  fit ${px(free.fitErrorPx)}, held-out ${px(evaluateGeometric(free, val.map((r) => r.g), Y(val)))}, px/cm ${free.pxPerCm.toFixed(1)}`);
  const rounds = [...new Set(cal.map((r) => Math.floor(r.target.id / 100)))];
  if (rounds.length > 1) {
    for (const out of rounds) {
      const tr = cal.filter((r) => Math.floor(r.target.id / 100) !== out), te = cal.filter((r) => Math.floor(r.target.id / 100) === out);
      const a = fitCalibration(X(tr), Y(tr), G(tr), screen), b = fitGeometric(tr.map((r) => r.g), Y(tr), G(tr), screen, pxPerCm, !!meta.diagonal_in);
      console.log(`  leave head position ${out + 1} out: head-fixed ${px(evaluate(a, X(te), Y(te), screen))}, head-free ${px(evaluateGeometric(b, te.map((r) => r.g), Y(te)))}`);
    }
  }
  const err = (m, r, pred) => Math.hypot((pred[0] - r.target.p[0]) * screen[0], (pred[1] - r.target.p[1]) * screen[1]);
  const worst = val.map((r) => [r.target.id, err(free, r, predictGeometric(free, r.g)), err(fixed, r, predict(fixed, FEATURES.map((f) => r.f[f])))]);
  const byDot = {};
  worst.forEach(([id, a, b]) => { (byDot[id] ??= []).push([a, b]); });
  for (const [id, v] of Object.entries(byDot)) {
    const m = (i) => v.reduce((t, x) => t + x[i], 0) / v.length;
    console.log(`  held-out dot ${id}: head-free ${px(m(0))}, head-fixed ${px(m(1))}`);
  }
});
