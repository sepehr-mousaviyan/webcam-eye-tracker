"""Flask app: serves the page, stores frames/events, runs calibration and live gaze prediction."""

from __future__ import annotations

import base64
import queue
import threading
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from .. import __version__
from ..config import Config
from ..features import FrameProcessor, annotate
from ..processing import calibrate, finalize, process_pending
from ..session import PHASES, SessionStore

DOWNLOADABLE = {"gaze.csv", "features.csv", "frames.csv", "events.jsonl", "calibration.json", "summary.json", "report.png"}
MAX_FRAME_BYTES = 4 * 1024 * 1024


def _decode(jpeg: bytes) -> np.ndarray | None:
    if not jpeg:
        return None
    return cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)


def create_app(cfg: Config, processor: FrameProcessor | None = None) -> Flask:
    """processor can be injected (tests); otherwise the real models are loaded on first use."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
    store = SessionStore(cfg.data_dir)
    state = {"processor": processor}
    load_lock = threading.Lock()

    def get_processor() -> FrameProcessor:
        with load_lock:
            if state["processor"] is None:
                state["processor"] = FrameProcessor(cfg)
            return state["processor"]

    # One background worker handles all deferred work, in order: features for stored
    # (calibration) frames as they arrive, then the calibration fit when it is requested.
    tasks: queue.Queue = queue.Queue()

    def worker():
        while True:
            kind, session = tasks.get()
            try:
                if kind == "frames":
                    process_pending(session, get_processor(), cfg.batch_size)
                elif kind == "calibrate":
                    job, base = session.job, session.job["total"]
                    process_pending(
                        session,
                        get_processor(),
                        cfg.batch_size,
                        lambda done, total, job=job, base=base: job.update(done=base - total + done),
                    )
                    calibrate(session, cfg)
                    job.update(state="done", done=base)
            except Exception as exc:
                if kind == "calibrate":
                    session.job.update(state="error", error=str(exc))
                else:
                    app.logger.exception("background feature extraction failed")
            finally:
                tasks.task_done()

    threading.Thread(target=worker, daemon=True, name="eye-tracker-worker").start()
    app.extensions["eye_tracker"] = {"store": store, "get_processor": get_processor, "cfg": cfg, "tasks": tasks}

    def session_or_404(sid: str):
        try:
            return store.get(sid)
        except KeyError:
            abort(404, description="unknown session")

    @app.errorhandler(400)
    @app.errorhandler(404)
    @app.errorhandler(409)
    @app.errorhandler(413)
    def json_error(err):
        return jsonify(error=err.description), err.code

    @app.get("/")
    def index():
        return render_template("index.html", version=__version__)

    @app.get("/api/config")
    def api_config():
        return jsonify(config=cfg.client_dict(), models=get_processor().describe(), version=__version__)

    @app.post("/api/check")
    def api_check():
        """Setup screen: run the tracker on one frame and return what it sees."""
        frame = _decode(request.get_data(cache=False))
        if frame is None:
            abort(400, description="body must be a JPEG image")
        row, obs = get_processor().process(frame)
        ok, jpeg = cv2.imencode(".jpg", annotate(frame, row, obs), [cv2.IMWRITE_JPEG_QUALITY, 80])
        clean = {k: (None if v != v else round(v, 4)) for k, v in row.items()}
        return jsonify(features=clean, image="data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode())

    @app.post("/api/sessions")
    def api_create_session():
        body = request.get_json(silent=True) or {}
        meta = {
            "participant": str(body.get("participant", ""))[:80],
            "screen": body.get("screen"),
            "viewport": body.get("viewport"),
            "device_pixel_ratio": body.get("device_pixel_ratio"),
            "screen_diagonal_in": body.get("screen_diagonal_in"),
            "viewing_distance_cm": body.get("viewing_distance_cm"),
            "user_agent": request.headers.get("User-Agent", ""),
            "capture": {"width": cfg.capture_width, "height": cfg.capture_height},
            "gaze_model": get_processor().describe()["gaze_model"],
            "software_version": __version__,
        }
        session = store.create(meta)
        return jsonify(session_id=session.id)

    @app.post("/api/sessions/<sid>/frames")
    def api_frame(sid):
        """Store one frame. With live=1 it is processed right away and the gaze point returned."""
        session = session_or_404(sid)
        try:
            frame_idx = int(request.args["i"])
            t_ms = float(request.args["t"])
        except (KeyError, ValueError):
            abort(400, description="query needs i (frame index) and t (client time in ms)")
        phase = request.args.get("phase", "live")
        if phase not in PHASES or frame_idx < 0:
            abort(400, description="bad phase or frame index")
        jpeg = request.get_data(cache=False)
        if not jpeg or len(jpeg) > MAX_FRAME_BYTES:
            abort(413 if jpeg else 400, description="frame body missing or too large")
        live = request.args.get("live") == "1"
        keep = (not live) or cfg.save_live_frames
        try:
            session.add_frame(frame_idx, t_ms, phase, jpeg if keep else None)
        except KeyError:
            abort(409, description="frame index already stored")
        if not live:
            tasks.put(("frames", session))
            return jsonify(ok=True)
        frame = _decode(jpeg)
        if frame is None:
            abort(400, description="body must be a JPEG image")
        row, _obs = get_processor().process(frame)
        session.add_features(frame_idx, t_ms, row)
        gaze = session.calibration.predict_row(row) if session.calibration is not None else None
        return jsonify(
            ok=True,
            face_found=row["face_found"] == 1.0,
            blink=bool(max(row["blink_r"], row["blink_l"]) > cfg.blink_threshold) if row["face_found"] == 1.0 else False,
            gaze=None if gaze is None else {"x": gaze[0], "y": gaze[1]},
        )

    @app.post("/api/sessions/<sid>/events")
    def api_events(sid):
        session = session_or_404(sid)
        body = request.get_json(silent=True)
        events = body.get("events") if isinstance(body, dict) else None
        if not isinstance(events, list):
            abort(400, description='body must be {"events": [...]}')
        try:
            return jsonify(ok=True, stored=session.add_events(events))
        except ValueError as exc:
            abort(400, description=str(exc))

    @app.post("/api/sessions/<sid>/calibrate")
    def api_calibrate(sid):
        """Finish processing the calibration frames, then fit the mapping (background worker)."""
        session = session_or_404(sid)
        with session.lock:
            if session.job["state"] == "running":
                abort(409, description="calibration already running")
            session.job = {"state": "running", "done": 0, "total": len(session.pending_frames()), "error": None}
        tasks.put(("calibrate", session))
        return jsonify(ok=True), 202

    @app.get("/api/sessions/<sid>/status")
    def api_status(sid):
        session = session_or_404(sid)
        cal = session.calibration
        return jsonify(job=session.job, calibrated=cal is not None, calibration=cal.metrics if cal else None)

    @app.post("/api/sessions/<sid>/finish")
    def api_finish(sid):
        session = session_or_404(sid)
        body = request.get_json(silent=True) or {}
        if isinstance(body.get("client_stats"), dict):
            session.update_meta(client_stats=body["client_stats"])
        summary = finalize(session, get_processor(), cfg)
        files = sorted(name for name in DOWNLOADABLE if (session.dir / name).exists())
        return jsonify(summary=summary, files=files, directory=str(session.dir))

    @app.get("/api/sessions/<sid>/files/<name>")
    def api_file(sid, name):
        session = session_or_404(sid)
        if name not in DOWNLOADABLE or not (session.dir / name).exists():
            abort(404, description="no such file")
        return send_from_directory(Path(session.dir).resolve(), name, as_attachment=name.endswith((".csv", ".jsonl")))

    return app
