# webcam-eye-tracker

[![tests](https://github.com/sepehr-mousaviyan/webcam-eye-tracker/actions/workflows/tests.yml/badge.svg)](https://github.com/sepehr-mousaviyan/webcam-eye-tracker/actions/workflows/tests.yml)

Estimates where on the screen a person is looking, using an ordinary webcam.

A browser page shows calibration dots and streams webcam frames to a local Python server. The server extracts gaze features from each frame (MediaPipe face landmarks plus the L2CS-Net gaze network), fits a per-person mapping from those features to screen position, then reports the gaze point live and saves everything with timestamps.

Started 2026-12-07 as a clean rewrite of [Video_based_eye_tracking](https://github.com/sepehr-mousaviyan/Video_based_eye_tracking). Only the eye tracker was carried over; the Stroop task and emotion recognition were left out.

## Online version (no install)

`docs/` holds a version that runs entirely in the browser: MediaPipe Face Landmarker (WebAssembly) for the landmark features and the same ridge calibration, ported to JavaScript. Webcam frames never leave the page. It is meant to be served by GitHub Pages at https://sepehr-mousaviyan.github.io/webcam-eye-tracker/.

Two modes, picked on the setup page:

- **Head fixed** (chin rest): the same session as the Python app below (13 calibration dots plus 5 held-out dots), ridge regression from landmark features to the screen. Most accurate while the head does not move.
- **Head free**: models the geometry instead of regressing it. The eye position (3D, from the iris and MediaPipe's head transform) and the gaze direction (head rotation times eye-in-head angles from the iris and eye-look scores) give a ray; it meets the screen plane, and an affine map turns that point into pixels. Calibration is the 3×3 grid in three head positions (centred, left, right and closer), and the 5 held-out dots come from a fourth, free position, so the reported error is for a head position the fit never saw. Ten parameters, fitted by Levenberg-Marquardt. Entering the screen diagonal gives it the right px/cm to start from. On simulated head movement (`tests/js/headfree.test.mjs`) it keeps a 36 px error on new head poses where the head-fixed regression reaches 121 px. TODO: measure on real people.

After calibrating you can download a CSV (gaze per frame) or a session log (JSON: raw per-frame features, dot positions and timings, fitted models; no images). `node tools/replay.mjs <log>.json` refits both modes from a log and reports held-out error per dot and per left-out head position, so a real session can be debugged offline. In live tracking, G shows head pose, 3D eye position and eye-in-head angles.

A CSV download is available at the end. Differences from the Python app:

- Landmark features only, like `serve --no-l2cs`. TODO: L2CS-Net in the browser via ONNX Runtime Web (the 96 MB network needs quantizing first).
- Nothing is saved unless you press Download CSV.
- Run it locally with `python -m http.server -d docs` and open http://127.0.0.1:8000 (the camera needs localhost or https).

The JavaScript features and calibration match the Python ones to within 1e-6 on real frames (`tests/js/` covers the calibration).

### Limits of the online version

When the face leaves the camera view, reaches its edge, or turns too far, the dot disappears and a banner says why. Nothing stale is shown. When the face comes back, tracking resumes after a few frames with the same calibration. During calibration, frames like that are skipped, and any dot that ends up with too few samples is shown again.

Measured on real webcam frames (MediaPipe Face Landmarker, 640×480):

| Movement | What happens |
| --- | --- |
| Roll (head tilt) | Tracked to 60°; iris position shifts by under 0.01 eye widths (about 1.5° of gaze) |
| Distance | Tracked to about 90 cm; lost beyond about 120 cm. Iris noise grows with distance (about 1 to 2° extra at 60 to 90 cm) |
| Leaving the frame | With a quarter of the face out, MediaPipe still finds it but the iris is off by about 4°; at 40% out the face is lost. Frames whose landmarks touch the image border are dropped |
| Yaw / pitch | Frames beyond 35° yaw or 30° pitch are dropped (a conservative gate, not measured: the far eye's iris starts to hide) |

Simulated head-free error on head poses outside the three calibration positions (`tests/js/headfree.test.mjs`, 1440×900 screen, 25 px at the calibration pose): yaw ±20° about 35 px, ±30° 50 to 60 px; pitch 15° up 30 px, 25° down about 95 px; roll ±30° about 55 px; sideways ±15 cm about 55 px; distance 35 to 85 cm 25 to 50 px. The simulation leaves out landmark noise at extreme poses, so real errors grow faster near the gates.

Not covered: glasses glare, dim or uneven light, motion blur from fast movement, and more than one face in view (the tracker follows one).

## Quick start

```bash
git clone https://github.com/sepehr-mousaviyan/webcam-eye-tracker
cd webcam-eye-tracker
python -m venv .venv && source .venv/bin/activate    # Python 3.10+
pip install -r requirements.txt
python -m eye_tracker fetch-models                   # downloads the 96 MB gaze network once
python -m eye_tracker check                          # loads the models and runs them once
python -m eye_tracker serve                          # then open http://127.0.0.1:5000
```

Use Chrome, Edge or Firefox on the same machine. The page needs camera permission.

On a headless Linux box MediaPipe also needs the EGL libraries: `sudo apt install libegl1 libgles2`. Desktop Linux, macOS and Windows already have them.

If `fetch-models` cannot download, copy `L2CSNet_gaze360.pkl` into `models/` yourself; `check` verifies its checksum.

No GPU? Add `--no-l2cs` to `serve` to run on face landmarks alone. That is much faster on a CPU (see Speed) and needs no model download.

## What a session looks like

1. **Setup.** Live camera preview next to what the tracker sees (eye contours, irises, gaze arrow). The start button unlocks once a face is found.
2. **Calibration.** 13 dots, one at a time, plus 5 held-out validation dots mixed in at random. Each dot is shown for 0.9 s to let the eyes land, then frames are recorded for 1.1 s.
3. **Result.** Error on the held-out dots and the cross-validated error, in pixels and as a share of the screen diagonal. If you entered the screen diagonal and viewing distance, also in degrees of visual angle. You can calibrate again.
4. **Live tracking.** A dot follows the estimated gaze point. `D` hides the dot (to record without feedback), `M` drops a marker event, `Q` stops.
5. **Saved.** Summary, a report image, and links to the data files.

## Output

Each session gets a folder `data/<date>-<time>_<label>_<id>/`:

| File | Contents |
| --- | --- |
| `gaze.csv` | One row per frame: the final result (columns below) |
| `frames/000123.jpg` | Raw webcam frames, unmirrored |
| `frames.csv` | Frame index, client timestamp, server timestamp, phase |
| `features.csv` | Raw per-frame features before calibration |
| `events.jsonl` | Calibration targets (position, on/sample-start/sample-end times), markers, live start/stop |
| `calibration.json` | Fitted weights and accuracy metrics, per target |
| `summary.json` | Frame counts, face-found rate, live frame rate, calibration metrics |
| `report.png` | Targets vs predictions, and the live gaze trace |
| `meta.json` | Participant label, screen and viewport size, browser, model used |

Main `gaze.csv` columns:

| Column | Meaning |
| --- | --- |
| `frame_idx`, `t_ms` | Frame number; time the browser took the frame, epoch milliseconds on the client clock |
| `phase` | `calibration` or `live` |
| `face_found`, `blink` | 0/1. Gaze is empty when no face was found |
| `gaze_x`, `gaze_y` | Gaze point as a fraction of the viewport (0,0 = top left). Not clipped, so off-screen estimates stay visible |
| `gaze_x_px`, `gaze_y_px` | The same in CSS pixels |
| `target_kind`, `target_idx`, `target_x_px`, `target_y_px`, `in_sample_window` | The calibration or validation dot on screen at that moment, if any |
| `gaze_yaw`, `gaze_pitch` | L2CS-Net gaze direction, degrees, image frame |
| `iris_*`, `look_h`, `look_v`, `head_*`, `blink_r`, `blink_l`, `face_*` | Landmark-based features (defined in `eye_tracker/features.py`) |

Every timestamp, for frames and events alike, comes from the same browser clock, so aligning gaze to your own stimuli is a matter of logging stimulus times with `performance.timeOrigin + performance.now()` and posting them to `/api/sessions/<id>/events`.

`data/` is git-ignored. It contains faces: do not commit it.

## How it works

**Features per frame** (`features.py`)

- MediaPipe Face Landmarker gives 478 landmarks, eye blendshapes and a head transform. From these: iris position inside each eye, combined eye-look scores, head rotation and position, blink scores.
- L2CS-Net (ResNet-50, Gaze360 weights) gives gaze yaw and pitch from the face crop. The network is rebuilt on torchvision here, so the upstream package and its extra face detector are not needed.

**Calibration** (`calibration.py`)

- Ridge regression from the feature vector to the dot position.
- Regularisation strength is picked by leave-one-target-out cross-validation, so the reported CV error is for screen positions the model was not fitted on.
- Samples with outlying cross-validated error (eyes still moving, half-blinks) are dropped and the fit repeated. Blink frames are excluded up front.
- Validation dots are never used for fitting. Their error is the number to trust.

**Data path** (`web/app.py`)

- Calibration frames are stored on arrival and processed by a background worker while the dots are still being shown.
- Live frames are sent one at a time; the browser waits for each answer before sending the next, so the server is never flooded and no frame is silently dropped.
- Models are loaded once at startup.

## Accuracy

What to expect in general: appearance-based webcam tracking resolves which region of the screen is being looked at, not which word. Errors of a few degrees are normal, and it degrades with head movement, poor lighting, and glasses glare.

What has been verified in this repository:

- The gaze network matches the reference L2CS implementation: about 0.1° apart on the same face crop, and about 1° mean difference end to end on 25 real webcam frames (the remainder comes from using a different face detector for the crop).
- The whole chain (upload, features, calibration, live prediction, export) is tested against known targets with a stand-in for the models, and recovers them to within 25 px on a 1600×900 viewport.
- A full session was run in headless Chrome with a pre-recorded video as the webcam and the real models. Everything ran and saved correctly. The reported error was 395 px on a 1280×800 viewport, as it should be: a recording does not look at the dots, and the cross-validated metrics said so instead of flattering the fit.

What has **not** been verified: accuracy on a live person. That needs someone at a webcam. The result screen gives you the held-out error for every session, so the first run answers it.

## Speed

Measured on a 2-core cloud CPU with no GPU, 640×480 frames:

| Mode | Live rate | Wait after calibration |
| --- | --- | --- |
| L2CS-Net + landmarks (default) | 3 to 4 frames/s | 30 to 50 s |
| Landmarks only (`--no-l2cs`) | 30 frames/s (camera limit) | none |

The gaze network uses CUDA or Apple MPS automatically when available (`--device` overrides); GPU timings were not measured.

## Configuration

Defaults are in `eye_tracker/config.py`. Override any of them with a JSON file:

```bash
python -m eye_tracker serve --config my_config.json
```

```json
{
  "calibration_fps": 10,
  "settle_ms": 900,
  "sample_ms": 1100,
  "save_live_frames": false,
  "calibration_points": [[0.1, 0.1], [0.5, 0.1], [0.9, 0.1], [0.1, 0.5], [0.5, 0.5], [0.9, 0.5], [0.1, 0.9], [0.5, 0.9], [0.9, 0.9]]
}
```

Environment variables `EYE_TRACKER_DATA` and `EYE_TRACKER_MODELS` move the data and model folders.

## Commands

| Command | Purpose |
| --- | --- |
| `python -m eye_tracker fetch-models` | Download and checksum the model files |
| `python -m eye_tracker check [--image face.jpg]` | Load the models and run them once |
| `python -m eye_tracker serve [--port 5000] [--no-l2cs] [--device cuda]` | Start the web app |
| `python -m eye_tracker process data/<session> [--recompute]` | Rebuild features, calibration and `gaze.csv` from stored frames |

## Tests

```bash
pytest                                                    # no camera or model download needed
EYE_TRACKER_TEST_IMAGE=/path/to/face.jpg pytest           # also runs the real models on that photo
```

## Limits and TODO

- TODO: measure accuracy on real people (several participants, with and without glasses) and record it here.
- TODO: the mapping assumes the head stays roughly where it was during calibration. Head pose is a regressor, but there is no explicit 3D head-movement compensation.
- TODO: no fixation or saccade detection; `gaze.csv` is raw per-frame estimates. The on-screen dot is smoothed, the saved data is not.
- TODO: camera latency is not measured. `t_ms` is when the browser read the frame, which is typically tens of milliseconds after the light hit the sensor.
- Coordinates are relative to the browser viewport. Keep the page fullscreen and do not resize it mid-session; a resize during calibration is detected and rejected.
- The server is Flask's built-in one, bound to localhost. It is a single-user lab tool, not something to expose on a network.
- MediaPipe prints `INFO:`, `W0000` and an `E0000 ... Failed to register engine` line at startup; they are harmless.
- TODO: pick a license and add a `LICENSE` file.

## Credits

- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) (Apache-2.0). The model file is included in `models/`.
- [L2CS-Net](https://github.com/Ahmednull/L2CS-Net): Abdelrahman, Hempel, Khalifa, Al-Hamadi, "L2CS-Net: Fine-Grained Gaze Estimation in Unconstrained Environments" (MIT). Weights are downloaded by `fetch-models`.
