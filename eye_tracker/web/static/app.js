// Webcam eye tracker front end: camera check -> calibration -> live tracking -> save.
// All timestamps are client clock, epoch milliseconds: performance.timeOrigin + performance.now().

const $ = (id) => document.getElementById(id);
const now = () => performance.timeOrigin + performance.now();
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const esc = (text) => String(text).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

const state = {
  cfg: null,
  sid: null,
  stream: null,
  canvas: document.createElement('canvas'),
  frameIdx: 0,
  run: 0,
  checking: false,
  live: false,
  showDot: true,
  stats: { captured: 0, stored: 0, dropped: 0, failed: 0 },
};

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `${response.status} ${response.statusText}`);
  return body;
}
const postJson = (path, data) =>
  api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });

function show(name) {
  for (const el of document.querySelectorAll('.screen')) el.hidden = el.id !== `screen-${name}`;
}
function setStatus(el, text, kind = '') {
  el.textContent = text;
  el.className = `status ${kind}`.trim();
}
function shuffle(items) {
  const a = items.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}
async function enterFullscreen() {
  if (!document.fullscreenElement) {
    try { await document.documentElement.requestFullscreen(); } catch (_) { /* windowed is fine */ }
    await sleep(400); // let the viewport settle before anything is positioned
  }
}

// ---- camera ---------------------------------------------------------------------------------
async function startCamera() {
  const { capture_width: width, capture_height: height } = state.cfg;
  state.stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: width }, height: { ideal: height }, frameRate: { ideal: 30 } },
    audio: false,
  });
  // #capture stays in the page for the whole session (frames are drawn from it); #video is the
  // mirrored preview on the setup screen.
  for (const id of ['capture', 'video']) {
    $(id).srcObject = state.stream;
    await $(id).play();
  }
}
function stopCamera() {
  if (state.stream) for (const track of state.stream.getTracks()) track.stop();
  state.stream = null;
}
function grab() {
  // Returns {blob, t}: one JPEG frame and the time it was taken from the video element.
  const video = $('capture');
  const canvas = state.canvas;
  canvas.width = video.videoWidth || state.cfg.capture_width;
  canvas.height = video.videoHeight || state.cfg.capture_height;
  const t = now();
  canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => canvas.toBlob((blob) => resolve({ blob, t }), 'image/jpeg', state.cfg.jpeg_quality));
}
function postFrame(blob, t, phase, live) {
  const i = state.frameIdx++;
  state.stats.captured++;
  const query = `i=${i}&t=${t.toFixed(3)}&phase=${phase}&live=${live ? 1 : 0}`;
  return api(`/api/sessions/${state.sid}/frames?${query}`, {
    method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: blob,
  });
}

// Capture at a fixed rate and upload for storage (used during calibration). The server extracts
// features in the background. Frames are only taken while loop.active is true.
function startStoreLoop(phase, fps) {
  const pending = new Set();
  let inFlight = 0;
  const loop = { active: false };
  const timer = setInterval(async () => {
    if (!loop.active) return;
    if (inFlight >= 6) { state.stats.dropped++; return; } // server or disk is behind: skip, never queue
    inFlight++;
    const job = (async () => {
      try {
        const { blob, t } = await grab();
        await postFrame(blob, t, phase, false);
        state.stats.stored++;
      } catch (_) {
        state.stats.failed++;
      } finally {
        inFlight--;
      }
    })();
    pending.add(job);
    job.finally(() => pending.delete(job));
  }, 1000 / fps);
  loop.stop = async () => { clearInterval(timer); await Promise.allSettled([...pending]); };
  return loop;
}

// ---- 1. setup ------------------------------------------------------------------------------
async function checkLoop() {
  state.checking = true;
  let good = 0;
  while (state.checking) {
    try {
      const { blob } = await grab();
      const result = await api('/api/check', { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: blob });
      if (!state.checking) break;
      $('check-image').src = result.image;
      const f = result.features;
      if (f.face_found) {
        good++;
        const small = f.face_h < 0.25 ? ' · face is small in the frame, move closer' : '';
        setStatus($('check-status'), `Face found${small}`, 'good');
      } else {
        good = 0;
        setStatus($('check-status'), 'No face found. Check lighting and that your whole face is in view.', 'bad');
      }
      $('btn-start').disabled = good < 2;
    } catch (err) {
      setStatus($('check-status'), `Tracker error: ${err.message}`, 'bad');
    }
    await sleep(500);
  }
}

async function init() {
  show('setup');
  try {
    const info = await api('/api/config');
    state.cfg = info.config;
    $('model-info').textContent = `Gaze model: ${info.models.gaze_model}`;
  } catch (err) {
    setStatus($('check-status'), `Cannot reach the server: ${err.message}`, 'bad');
    return;
  }
  try {
    await startCamera();
  } catch (err) {
    setStatus($('check-status'), `Camera not available: ${err.message}`, 'bad');
    return;
  }
  checkLoop();
}

// ---- 2. calibration ---------------------------------------------------------------------------
async function runCalibration() {
  state.checking = false;
  if (!state.sid) {
    const diagonal = parseFloat($('diagonal').value);
    const distance = parseFloat($('distance').value);
    const created = await postJson('/api/sessions', {
      participant: $('participant').value,
      screen: { w: screen.width, h: screen.height },
      viewport: { w: innerWidth, h: innerHeight },
      device_pixel_ratio: devicePixelRatio,
      screen_diagonal_in: Number.isFinite(diagonal) ? diagonal : null,
      viewing_distance_cm: Number.isFinite(distance) ? distance : null,
    });
    state.sid = created.session_id;
  }
  state.run++;
  show('calibration');
  await enterFullscreen();
  const viewport = { w: innerWidth, h: innerHeight };
  const { calibration_points, validation_points, settle_ms, sample_ms, calibration_fps } = state.cfg;
  const sequence = shuffle([
    ...calibration_points.map((p, idx) => ({ kind: 'calibration', idx, x: p[0], y: p[1] })),
    ...validation_points.map((p, idx) => ({ kind: 'validation', idx: 1000 + idx, x: p[0], y: p[1] })),
  ]);
  const target = $('target');
  target.style.setProperty('--sample-ms', `${sample_ms}ms`);
  $('calibration-hint').hidden = false;
  await sleep(1500);
  $('calibration-hint').hidden = true;

  const loop = startStoreLoop('calibration', calibration_fps);
  const events = [];
  for (const item of sequence) {
    target.classList.remove('sampling');
    target.style.left = `${item.x * viewport.w}px`;
    target.style.top = `${item.y * viewport.h}px`;
    target.hidden = false;
    const t_on = now();
    await sleep(settle_ms);
    target.classList.add('sampling');
    const t_start = now();
    loop.active = true; // frames are recorded only while the eyes should be resting on the dot
    await sleep(sample_ms);
    loop.active = false;
    const t_end = now();
    events.push({ type: 'target', run: state.run, ...item, t_on, t_start, t_end, viewport });
  }
  target.hidden = true;
  target.classList.remove('sampling');
  await loop.stop();

  show('result');
  $('btn-live').disabled = true;
  $('result-body').innerHTML = '';
  if (innerWidth !== viewport.w || innerHeight !== viewport.h) {
    setStatus($('result-progress'), 'The window size changed during calibration, so the dot positions are not reliable. Calibrate again.', 'bad');
    return;
  }
  try {
    await postJson(`/api/sessions/${state.sid}/events`, { events });
    await postJson(`/api/sessions/${state.sid}/calibrate`, {});
    let status;
    for (;;) {
      status = await api(`/api/sessions/${state.sid}/status`);
      if (status.job.state !== 'running') break;
      setStatus($('result-progress'), `Processing calibration frames: ${status.job.done} / ${status.job.total}`);
      await sleep(400);
    }
    if (status.job.state === 'error') throw new Error(status.job.error);
    renderCalibration(status.calibration);
    $('btn-live').disabled = false;
  } catch (err) {
    setStatus($('result-progress'), `Calibration failed: ${err.message}`, 'bad');
  }
}

function renderCalibration(m) {
  const val = m.validation || {};
  const px = (v) => (v == null ? 'n/a' : `${v.toFixed(0)} px`);
  const deg = (v) => (v == null ? '' : ` (${v.toFixed(1)}° of visual angle)`);
  const pct = (v) => (v == null ? '' : `${v.toFixed(1)}% of the diagonal`);
  const heldOut = val.n_samples ? val.error_px_mean : null;
  const headline = heldOut ?? m.cv_error_px_mean;
  const diag = Math.hypot(...m.screen_px);
  const share = (100 * headline) / diag;
  const kind = share < 6 ? 'good' : share < 12 ? '' : 'bad';
  setStatus($('result-progress'),
    `Typical error ${px(headline)}${deg(val.error_deg ?? m.cv_error_deg)}, ${pct(share)}.` +
    (share >= 12 ? ' That is coarse: improve lighting, sit closer, keep your head still, then calibrate again.' : ''), kind);
  $('result-body').innerHTML = `
    <table>
      <tr><th>Held-out targets (${val.n_targets ?? 0})</th><td class="num">${px(heldOut)}</td><td>${pct(val.error_pct_diagonal)}</td></tr>
      <tr><th>Cross-validated (${m.n_targets} targets)</th><td class="num">${px(m.cv_error_px_mean)}</td><td>${pct(m.cv_error_pct_diagonal)}</td></tr>
      <tr><th>Samples used</th><td class="num">${m.n_samples}</td><td>${m.n_outliers_dropped} dropped as outliers</td></tr>
      <tr><th>Viewport</th><td class="num">${m.screen_px[0]} × ${m.screen_px[1]} px</td><td></td></tr>
    </table>`;
}

// ---- 3. live tracking -------------------------------------------------------------------------
async function runLive() {
  show('live');
  await enterFullscreen();
  state.live = true;
  const dot = $('gaze-dot');
  const events = [{ type: 'live_start', t_ms: now(), viewport: { w: innerWidth, h: innerHeight } }];
  const period = 1000 / state.cfg.live_fps;
  let sx = null, sy = null, rate = 0, last = performance.now(), n = 0;

  const onKey = (e) => {
    const key = e.key.toLowerCase();
    if (key === 'q') state.live = false;
    if (key === 'd') state.showDot = !state.showDot;
    if (key === 'm') events.push({ type: 'marker', t_ms: now(), label: 'M' });
  };
  document.addEventListener('keydown', onKey);

  while (state.live) {
    const started = performance.now();
    try {
      const { blob, t } = await grab();
      const result = await postFrame(blob, t, 'live', true);
      n++;
      if (result.gaze && !result.blink) {
        // Light exponential smoothing for display only; saved data is unsmoothed.
        sx = sx == null ? result.gaze.x : 0.6 * sx + 0.4 * result.gaze.x;
        sy = sy == null ? result.gaze.y : 0.6 * sy + 0.4 * result.gaze.y;
        dot.style.left = `${Math.min(1, Math.max(0, sx)) * innerWidth}px`;
        dot.style.top = `${Math.min(1, Math.max(0, sy)) * innerHeight}px`;
      }
      dot.classList.toggle('lost', !result.face_found);
      dot.hidden = !state.showDot || sx == null;
      const t1 = performance.now();
      rate = rate ? 0.9 * rate + 0.1 * (1000 / (t1 - last)) : 1000 / (t1 - last);
      last = t1;
      $('hud-text').textContent = `${rate.toFixed(1)} fps · ${n} frames${result.face_found ? '' : ' · no face'}`;
    } catch (err) {
      state.stats.failed++;
      $('hud-text').textContent = `error: ${err.message}`;
      await sleep(300);
    }
    await sleep(Math.max(0, period - (performance.now() - started)));
  }
  document.removeEventListener('keydown', onKey);
  events.push({ type: 'live_stop', t_ms: now() });
  await finish(events);
}

// ---- 4. finish --------------------------------------------------------------------------------
async function finish(events) {
  show('done');
  $('done-body').textContent = 'Saving…';
  $('done-report').removeAttribute('src');
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  try {
    await postJson(`/api/sessions/${state.sid}/events`, { events });
    const { summary, files, directory } = await postJson(`/api/sessions/${state.sid}/finish`, { client_stats: state.stats });
    const base = `/api/sessions/${state.sid}/files/`;
    const fmt = (v, digits = 1) => (v == null ? 'n/a' : Number(v).toFixed(digits));
    $('done-body').innerHTML = `
      <table>
        <tr><th>Session</th><td>${esc(summary.session_id)}</td></tr>
        <tr><th>Frames</th><td class="num">${summary.n_frames} (${Object.entries(summary.n_frames_by_phase).map(([k, v]) => `${k}: ${v}`).join(', ')})</td></tr>
        <tr><th>Face found</th><td class="num">${fmt(100 * summary.face_found_rate)}% of frames</td></tr>
        <tr><th>Live rate</th><td class="num">${fmt(summary.live_fps_median)} fps over ${fmt(summary.live_duration_s)} s</td></tr>
        <tr><th>Frames skipped by the browser</th><td class="num">${state.stats.dropped} skipped, ${state.stats.failed} failed</td></tr>
        <tr><th>Saved to</th><td><code>${esc(directory)}</code></td></tr>
        <tr><th>Files</th><td>${files.map((f) => `<a href="${base}${f}">${f}</a>`).join(' · ')}</td></tr>
      </table>`;
    if (files.includes('report.png')) $('done-report').src = `${base}report.png?${Date.now()}`;
  } catch (err) {
    $('done-body').textContent = `Saving failed: ${err.message}`;
  }
  stopCamera();
}

$('btn-start').addEventListener('click', () => runCalibration().catch((e) => { show('result'); setStatus($('result-progress'), e.message, 'bad'); }));
$('btn-recalibrate').addEventListener('click', () => runCalibration().catch((e) => setStatus($('result-progress'), e.message, 'bad')));
$('btn-live').addEventListener('click', runLive);
$('btn-stop').addEventListener('click', () => { state.live = false; });
$('btn-new').addEventListener('click', () => location.reload());
init();
