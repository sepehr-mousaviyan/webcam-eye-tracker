"""Full session through the HTTP API with a stand-in for the models.

The stand-in reads the "gaze direction" from the colour of the uploaded frame, so the test can
check the whole chain (upload -> features -> calibration -> live prediction -> export) against
known targets without needing a camera, a face or model files.
"""

import csv
import json
import threading
import time

import cv2
import numpy as np
import pytest

from eye_tracker.config import load_config
from eye_tracker.features import empty_features
from eye_tracker.web.app import create_app

W, H = 1600, 900


class ColourProcessor:
    """blue channel encodes horizontal gaze, green vertical; a black frame means 'no face'."""

    lock = threading.Lock()

    def describe(self):
        return {"l2cs": False, "gaze_model": "test stand-in"}

    def process_many(self, frames):
        out = []
        for frame in frames:
            b, g, r = frame.reshape(-1, 3).mean(axis=0)
            row = empty_features()
            if r > 50:
                row.update(
                    face_found=1.0,
                    gaze_yaw=20 - 40 * b / 255,
                    gaze_pitch=12 - 24 * g / 255,
                    iris_r_u=0.5,
                    iris_r_v=0.0,
                    iris_l_u=0.5,
                    iris_l_v=0.0,
                    look_h=0.0,
                    look_v=0.0,
                    head_yaw=0.0,
                    head_pitch=0.0,
                    head_roll=0.0,
                    head_tx=0.0,
                    head_ty=0.0,
                    head_tz=-55.0,
                    blink_r=0.0,
                    blink_l=1.0 if r > 250 else 0.0,
                    face_cx=0.5,
                    face_cy=0.5,
                    face_w=0.3,
                    face_h=0.4,
                )
            out.append((row, None))
        return out

    def process(self, frame):
        return self.process_many([frame])[0]


def jpeg(x=None, y=None, *, face=True, blink=False, rng=None):
    colour = np.zeros(3)
    if face:
        jitter = rng.normal(0, 1.0, 2) if rng is not None else (0, 0)
        colour = np.array([255 * x + jitter[0], 255 * y + jitter[1], 255 if blink else 128])
    img = np.tile(np.clip(colour, 0, 255).astype(np.uint8), (48, 64, 1))
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


@pytest.fixture
def client(tmp_path):
    cfg = load_config(data_dir=str(tmp_path))
    app = create_app(cfg, processor=ColourProcessor())
    return app.test_client(), cfg, tmp_path


def post_frame(c, sid, i, t, body, phase, live):
    return c.post(f"/api/sessions/{sid}/frames?i={i}&t={t}&phase={phase}&live={int(live)}", data=body, content_type="image/jpeg")


def test_full_session(client):
    c, cfg, data_dir = client
    rng = np.random.default_rng(0)
    assert c.get("/").status_code == 200
    assert c.get("/api/config").get_json()["config"]["calibration_points"] == cfg.calibration_points

    sid = c.post(
        "/api/sessions",
        json={
            "participant": "P01",
            "screen": {"w": W, "h": H},
            "viewport": {"w": W, "h": H},
            "screen_diagonal_in": 24,
            "viewing_distance_cm": 60,
        },
    ).get_json()["session_id"]

    # Calibration: 6 frames per target, the first one taken before the sampling window opens.
    targets = [("calibration", i, p) for i, p in enumerate(cfg.calibration_points)]
    targets += [("validation", 1000 + i, p) for i, p in enumerate(cfg.validation_points)]
    events, i, t = [], 0, 1_000_000.0
    for kind, idx, (x, y) in targets:
        t_on = t
        assert (
            post_frame(c, sid, i, t + 100, jpeg(0.5, 0.5, rng=rng), "calibration", False).status_code == 200
        )  # still travelling
        i += 1
        t_start = t + 900
        for k in range(5):
            body = jpeg(x, y, rng=rng, blink=(k == 2 and idx == 3))
            assert post_frame(c, sid, i, t_start + 50 + 200 * k, body, "calibration", False).status_code == 200
            i += 1
        t_end = t_start + 1100
        events.append(
            {
                "type": "target",
                "run": 1,
                "kind": kind,
                "idx": idx,
                "x": x,
                "y": y,
                "t_on": t_on,
                "t_start": t_start,
                "t_end": t_end,
                "viewport": {"w": W, "h": H},
            }
        )
        t = t_end
    assert post_frame(c, sid, 0, t, jpeg(0.1, 0.1), "calibration", False).status_code == 409  # duplicate index
    assert c.post(f"/api/sessions/{sid}/events", json={"events": events}).get_json()["stored"] == len(events)

    assert c.post(f"/api/sessions/{sid}/calibrate", json={}).status_code == 202
    for _ in range(200):
        status = c.get(f"/api/sessions/{sid}/status").get_json()
        if status["job"]["state"] != "running":
            break
        time.sleep(0.05)
    assert status["job"]["state"] == "done", status
    metrics = status["calibration"]
    assert metrics["n_targets"] == len(cfg.calibration_points)
    assert metrics["cv_error_px_mean"] < 25
    assert metrics["validation"]["n_targets"] == len(cfg.validation_points)
    assert metrics["validation"]["error_px_mean"] < 25
    assert 0 < metrics["validation"]["error_deg"] < 1.0
    assert metrics["n_samples"] == len(cfg.calibration_points) * 5 - 1 - metrics["n_outliers_dropped"]  # one blink frame excluded

    # Live: the prediction returned for each frame should land on the point encoded in it.
    for k, (x, y) in enumerate([(0.25, 0.25), (0.75, 0.6), (0.5, 0.9)]):
        result = post_frame(c, sid, i, t + 1000 + 100 * k, jpeg(x, y), "live", True).get_json()
        i += 1
        assert result["face_found"] and abs(result["gaze"]["x"] - x) < 0.02 and abs(result["gaze"]["y"] - y) < 0.02
    lost = post_frame(c, sid, i, t + 2000, jpeg(face=False), "live", True).get_json()
    assert lost["face_found"] is False and lost["gaze"] is None
    c.post(f"/api/sessions/{sid}/events", json={"events": [{"type": "marker", "t_ms": t + 1500, "label": "M"}]})

    done = c.post(f"/api/sessions/{sid}/finish", json={"client_stats": {"dropped": 0}}).get_json()
    summary = done["summary"]
    assert summary["n_frames"] == i + 1 and summary["n_frames_by_phase"]["live"] == 4
    assert summary["calibrated"] and {"gaze.csv", "summary.json", "report.png", "calibration.json"} <= set(done["files"])

    rows = list(csv.DictReader(open(data_dir / sid / "gaze.csv")))
    assert len(rows) == i + 1
    live = [r for r in rows if r["phase"] == "live"]
    assert abs(float(live[0]["gaze_x_px"]) - 0.25 * W) < 0.02 * W and live[-1]["gaze_x"] == "" and live[-1]["face_found"] == "0"
    sampled = [r for r in rows if r["in_sample_window"] == "1" and r["target_kind"] == "validation"]
    assert len(sampled) == 5 * len(cfg.validation_points)
    errors = [
        np.hypot(float(r["gaze_x_px"]) - float(r["target_x_px"]), float(r["gaze_y_px"]) - float(r["target_y_px"]))
        for r in sampled
    ]
    assert np.mean(errors) < 25
    assert sum(r["blink"] == "1" for r in rows) == 1
    assert json.loads((data_dir / sid / "meta.json").read_text())["client_stats"] == {"dropped": 0}
    assert c.get(f"/api/sessions/{sid}/files/gaze.csv").status_code == 200
    assert c.get(f"/api/sessions/{sid}/files/meta.json").status_code == 404  # not on the download list


def test_errors_are_reported_not_crashes(client):
    c, _cfg, _ = client
    assert c.get("/api/sessions/20260101-000000_x_0000/status").status_code == 404
    assert c.post("/api/sessions/..%2F..%2Fetc/frames?i=0&t=0", data=b"x").status_code == 404
    sid = c.post("/api/sessions", json={}).get_json()["session_id"]
    assert c.post(f"/api/sessions/{sid}/frames?i=0", data=b"x").status_code == 400  # no timestamp
    assert c.post(f"/api/sessions/{sid}/frames?i=0&t=1&phase=live&live=1", data=b"not a jpeg").status_code == 400
    assert c.post(f"/api/sessions/{sid}/events", json={"events": "nope"}).status_code == 400
    assert c.post("/api/check", data=b"").status_code == 400
    # Calibrating with nothing recorded must fail cleanly, and finishing must still work.
    assert c.post(f"/api/sessions/{sid}/calibrate", json={}).status_code == 202
    for _ in range(100):
        job = c.get(f"/api/sessions/{sid}/status").get_json()["job"]
        if job["state"] != "running":
            break
        time.sleep(0.05)
    assert job["state"] == "error" and "no calibration targets" in job["error"]
    assert c.post(f"/api/sessions/{sid}/finish", json={}).get_json()["summary"]["calibrated"] is False
