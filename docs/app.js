// In-browser webcam eye tracker: MediaPipe Face Landmarker -> features -> per-user ridge calibration.
// Frames never leave the browser.
import { FEATURES, evaluate, evaluateGeometric, fitCalibration, fitGeometric, geoFeatures, landmarkFeatures, predict, predictGeometric } from './tracker.js';

const MP_VERSION = '1.5.0';
const local = new URLSearchParams(location.search).has('vendor'); // tests: serve MediaPipe from ./vendor/
const MP_BASE = local ? './vendor' : `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
const MODEL = local
  ? './vendor/face_landmarker.task'
  : 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

const CALIBRATION = [[0.08, 0.1], [0.5, 0.1], [0.92, 0.1], [0.08, 0.5], [0.5, 0.5], [0.92, 0.5], [0.08, 0.9], [0.5, 0.9], [0.92, 0.9],
  [0.29, 0.3], [0.71, 0.3], [0.29, 0.7], [0.71, 0.7]];
const VALIDATION = [[0.2, 0.2], [0.8, 0.2], [0.5, 0.65], [0.2, 0.85], [0.8, 0.85]];
const SETTLE_MS = 900, SAMPLE_MS = 1100, BLINK = 0.5;
// Head-free mode: the 3x3 grid in three head positions, then held-out dots in a fourth.
const GRID = CALIBRATION.slice(0, 9);
const ROUNDS = [
  'Sit centred, as you normally would.',
  'Now move your head about a hand-width to the left, and keep it there.',
  'Now move to the right and a little closer to the screen.',
];
const FREE_CHECK = 'Last round: sit however feels natural. These dots only measure accuracy.';

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const now = () => performance.timeOrigin + performance.now();
const state = { landmarker: null, onFrame: null, faceRun: 0, model: null, log: [], phase: 'setup', showDot: true };
window.tracker = state;

function show(name) {
  for (const el of document.querySelectorAll('.screen')) el.hidden = el.id !== `screen-${name}`;
}
function status(el, text, kind = '') {
  el.textContent = text;
  el.className = `status ${kind}`.trim();
}

async function loadLandmarker() {
  const { FaceLandmarker, FilesetResolver } = await import(`${MP_BASE}/vision_bundle.mjs`);
  const fileset = await FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL, delegate },
    runningMode: 'VIDEO', numFaces: 1,
    outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
  });
  try {
    return await FaceLandmarker.createFromOptions(fileset, options('GPU'));
  } catch (_) {
    return FaceLandmarker.createFromOptions(fileset, options('CPU'));
  }
}

// One detection per new video frame; the current screen decides what to do with it.
function frameLoop() {
  const video = $('video');
  let last = -1;
  const tick = () => {
    if (video.readyState >= 2 && video.currentTime !== last) {
      last = video.currentTime;
      const t = now();
      const res = state.landmarker.detectForVideo(video, performance.now());
      let f = null, lm = null, g = null;
      if (res.faceLandmarks.length) {
        lm = res.faceLandmarks[0];
        const blend = Object.fromEntries((res.faceBlendshapes[0]?.categories ?? []).map((c) => [c.categoryName, c.score]));
        const matrix = res.facialTransformationMatrixes[0].data;
        f = landmarkFeatures(lm, blend, matrix, video.videoWidth, video.videoHeight);
        g = geoFeatures(lm, blend, matrix, video.videoWidth, video.videoHeight);
        if (!FEATURES.every((k) => Number.isFinite(f[k]))) f = g = null;
      }
      state.onFrame?.(t, f, lm, g);
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function logRow(t, f, gaze = null, target = null) {
  state.log.push({ t, phase: state.phase, mode: state.mode, f, gaze, target });
}

// ---- 1. setup ------------------------------------------------------------------------------
function drawPreview(lm) {
  const video = $('video'), canvas = $('preview');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(-1, 0, 0, 1, canvas.width, 0); // mirrored, like a mirror
  ctx.drawImage(video, 0, 0);
  if (!lm) return;
  for (const [i, color, r] of [[468, '#ffb000', 3], [473, '#ffb000', 3], [33, '#00d060', 2], [133, '#00d060', 2], [362, '#00d060', 2], [263, '#00d060', 2]]) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(lm[i].x * canvas.width, lm[i].y * canvas.height, r, 0, 2 * Math.PI);
    ctx.fill();
  }
}

function setup() {
  show('setup');
  state.phase = 'setup';
  let good = 0;
  state.onFrame = (t, f, lm) => {
    drawPreview(lm);
    good = f ? good + 1 : 0;
    if (f) status($('setup-status'), f.blink > BLINK ? 'Face found (eyes closed)' : 'Face found', 'good');
    else status($('setup-status'), 'No face found. Check lighting and that your whole face is in view.', 'bad');
    $('btn-start').disabled = good < 10;
  };
}

// ---- 2. calibration ---------------------------------------------------------------------------
async function enterFullscreen() {
  if (!document.fullscreenElement) {
    try { await document.documentElement.requestFullscreen(); } catch (_) { /* windowed is fine */ }
    await sleep(400);
  }
}

const shuffle = (a) => a.map((v) => [Math.random(), v]).sort((p, q) => p[0] - q[0]).map((v) => v[1]);

function sequence() {
  if (state.mode === 'free') {
    return [...ROUNDS.map((text, r) => ({ text, items: shuffle(GRID.map((p, i) => ({ kind: 'calibration', id: r * 100 + i, p }))) })),
      { text: FREE_CHECK, items: shuffle(VALIDATION.map((p, i) => ({ kind: 'validation', id: 1000 + i, p }))) }];
  }
  return [{ text: 'Look at each dot until it disappears.',
    items: shuffle([...CALIBRATION.map((p, i) => ({ kind: 'calibration', id: i, p })), ...VALIDATION.map((p, i) => ({ kind: 'validation', id: 1000 + i, p }))]) }];
}

async function calibrate() {
  state.mode = document.querySelector('input[name=mode]:checked').value;
  show('calibration');
  state.phase = 'calibration';
  await enterFullscreen();
  const screen = [innerWidth, innerHeight];
  const samples = [];
  let current = null;
  state.onFrame = (t, f, lm, g) => {
    logRow(t, f, null, current);
    if (current && f && f.blink <= BLINK) samples.push({ ...current, x: FEATURES.map((k) => f[k]), g });
  };
  const dot = $('target');
  for (const round of sequence()) {
    dot.hidden = true;
    $('calibration-hint').textContent = round.text;
    $('calibration-hint').hidden = false;
    await sleep(state.mode === 'free' ? 3500 : 1500);
    $('calibration-hint').hidden = true;
    await calibrateRound(round.items, screen, dot, (item) => { current = item; });
  }
  await finishCalibration(samples, screen);
}

async function calibrateRound(seq, screen, dot, setCurrent) {
  for (const item of seq) {
    dot.classList.remove('sampling');
    dot.style.left = `${item.p[0] * screen[0]}px`;
    dot.style.top = `${item.p[1] * screen[1]}px`;
    dot.hidden = false;
    await sleep(SETTLE_MS);
    dot.classList.add('sampling');
    setCurrent(item);
    await sleep(SAMPLE_MS);
    setCurrent(null);
  }
}

async function finishCalibration(samples, screen) {
  $('target').hidden = true;
  state.onFrame = null;
  show('result');
  $('btn-live').disabled = true;
  $('result-body').innerHTML = '';
  if (innerWidth !== screen[0] || innerHeight !== screen[1]) {
    status($('result-status'), 'The window size changed during calibration. Calibrate again.', 'bad');
    return;
  }
  const cal = samples.filter((s) => s.kind === 'calibration'), val = samples.filter((s) => s.kind === 'validation');
  const free = state.mode === 'free';
  try {
    if (free) {
      const diagonal = parseFloat($('diagonal').value);
      const pxPerCm = diagonal > 0 ? Math.hypot(window.screen.width, window.screen.height) / (diagonal * 2.54) : 40;
      state.model = fitGeometric(cal.map((s) => s.g), cal.map((s) => s.p), cal.map((s) => s.id), screen, pxPerCm);
    } else {
      state.model = fitCalibration(cal.map((s) => s.x), cal.map((s) => s.p), cal.map((s) => s.id), screen);
    }
  } catch (err) {
    status($('result-status'), `Calibration failed: ${err.message}. Calibrate again.`, 'bad');
    return;
  }
  state.model.screen = screen;
  const heldOut = free
    ? evaluateGeometric(state.model, val.map((s) => s.g), val.map((s) => s.p))
    : evaluate(state.model, val.map((s) => s.x), val.map((s) => s.p), screen);
  const fitPx = free ? state.model.fitErrorPx : state.model.cvErrorPx;
  const headline = heldOut ?? fitPx;
  const share = (100 * headline) / Math.hypot(...screen);
  state.result = { mode: state.mode, heldOutPx: heldOut, fitPx, sharePct: share, nSamples: state.model.nSamples };
  status($('result-status'), `Typical error ${headline.toFixed(0)} px, ${share.toFixed(1)}% of the screen diagonal.` +
    (share >= 12 ? ` That is coarse: improve lighting, sit closer${free ? '' : ', keep your head still'}, then calibrate again.` : ''),
  share < 6 ? 'good' : share < 12 ? '' : 'bad');
  $('result-body').innerHTML = `<table>
    <tr><th>Held-out dots (${VALIDATION.length}${free ? ', new head position' : ''})</th><td>${heldOut == null ? 'n/a' : `${heldOut.toFixed(0)} px`}</td></tr>
    <tr><th>${free ? 'Fit (27 dots, 3 head positions)' : `Cross-validated (${CALIBRATION.length} dots)`}</th><td>${fitPx.toFixed(0)} px</td></tr>
    <tr><th>Samples used</th><td>${state.model.nSamples} (${state.model.nDropped} dropped as outliers)</td></tr></table>`;
  $('btn-live').disabled = false;
}

// ---- 3. live --------------------------------------------------------------------------------
async function live() {
  show('live');
  state.phase = 'live';
  await enterFullscreen();
  const dot = $('gaze-dot');
  let sx = null, sy = null, n = 0, t0 = performance.now();
  state.live = true;
  state.onFrame = (t, f, lm, geo) => {
    const g = !f ? null : state.mode === 'free' ? predictGeometric(state.model, geo) : predict(state.model, FEATURES.map((k) => f[k]));
    logRow(t, f, g);
    n++;
    if (g && f.blink <= BLINK) {
      sx = sx == null ? g[0] : 0.6 * sx + 0.4 * g[0]; // display smoothing only; the log is raw
      sy = sy == null ? g[1] : 0.6 * sy + 0.4 * g[1];
      dot.style.left = `${Math.min(1, Math.max(0, sx)) * innerWidth}px`;
      dot.style.top = `${Math.min(1, Math.max(0, sy)) * innerHeight}px`;
    }
    dot.classList.toggle('lost', !f);
    dot.hidden = !state.showDot || sx == null;
    $('hud-text').textContent = `${(n / ((performance.now() - t0) / 1000)).toFixed(0)} fps${f ? '' : ' · no face'}`;
  };
  while (state.live) await sleep(100);
  state.onFrame = null;
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  show('result');
  status($('result-status'), `Stopped. ${state.log.filter((r) => r.phase === 'live').length} live frames recorded.`);
  $('btn-download').hidden = false;
}

document.addEventListener('keydown', (e) => {
  if (state.phase !== 'live') return;
  const k = e.key.toLowerCase();
  if (k === 'q' || k === 'escape') state.live = false;
  if (k === 'd') state.showDot = !state.showDot;
});

function download() {
  const w = state.model?.screen?.[0] ?? innerWidth, h = state.model?.screen?.[1] ?? innerHeight;
  const cell = (v) => (v == null || !Number.isFinite(v) ? '' : +v.toPrecision(6));
  const head = ['t_ms', 'mode', 'phase', 'face_found', 'blink', 'gaze_x', 'gaze_y', 'gaze_x_px', 'gaze_y_px', 'target_x_px', 'target_y_px', ...FEATURES];
  const rows = state.log.map((r) => [r.t.toFixed(1), r.mode, r.phase, r.f ? 1 : 0, r.f ? +(r.f.blink > BLINK) : '',
    cell(r.gaze?.[0]), cell(r.gaze?.[1]), cell(r.gaze && r.gaze[0] * w), cell(r.gaze && r.gaze[1] * h),
    cell(r.target && r.target.p[0] * w), cell(r.target && r.target.p[1] * h), ...FEATURES.map((k) => cell(r.f?.[k]))].join(','));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([[head.join(','), ...rows].join('\n')], { type: 'text/csv' }));
  a.download = `gaze-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.csv`;
  a.click();
}

$('btn-start').addEventListener('click', calibrate);
$('btn-recalibrate').addEventListener('click', calibrate);
$('btn-live').addEventListener('click', live);
$('btn-stop').addEventListener('click', () => { state.live = false; });
$('btn-download').addEventListener('click', download);

(async () => {
  try {
    status($('setup-status'), 'Loading the face model…');
    state.landmarker = await loadLandmarker();
    status($('setup-status'), 'Waiting for camera permission…');
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    $('video').srcObject = stream;
    await $('video').play();
    frameLoop();
    setup();
  } catch (err) {
    status($('setup-status'), `Cannot start: ${err.message}`, 'bad');
  }
})();
