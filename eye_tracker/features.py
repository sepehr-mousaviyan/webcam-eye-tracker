"""Per-frame features: everything the calibration regression can use to predict the gaze point."""

from __future__ import annotations

import math
import threading

import cv2
import numpy as np

from . import models
from .config import Config
from .landmarks import (
    FACE_OVAL,
    LEFT_EYE_CONTOUR,
    LEFT_EYE_INNER,
    LEFT_EYE_OUTER,
    LEFT_IRIS_CENTER,
    LEFT_IRIS_RING,
    RIGHT_EYE_CONTOUR,
    RIGHT_EYE_INNER,
    RIGHT_EYE_OUTER,
    RIGHT_IRIS_CENTER,
    RIGHT_IRIS_RING,
    FaceLandmarker,
    FaceObservation,
)

# Columns written to features.csv, in order. NaN when no face was found (or the model is off).
FEATURE_COLUMNS = [
    "face_found",
    "gaze_yaw", "gaze_pitch",                 # L2CS-Net, degrees, image frame
    "iris_r_u", "iris_r_v", "iris_l_u", "iris_l_v",  # iris centre inside each eye, see iris_position()
    "look_h", "look_v",                       # eye-look blendshapes combined, roughly [-1, 1]
    "head_yaw", "head_pitch", "head_roll",    # degrees
    "head_tx", "head_ty", "head_tz",          # cm in camera space (approximate)
    "blink_r", "blink_l",                     # blendshape scores in [0, 1]
    "face_cx", "face_cy", "face_w", "face_h", # landmark bounding box, fractions of the image
]  # fmt: skip

# Columns the calibration may use as regressors (those that are finite for the session).
REGRESSORS = [
    "gaze_yaw", "gaze_pitch",
    "iris_r_u", "iris_r_v", "iris_l_u", "iris_l_v",
    "look_h", "look_v",
    "head_yaw", "head_pitch", "head_roll",
    "head_tx", "head_ty", "head_tz",
]  # fmt: skip

# Adjustment of the landmark box before it goes to L2CS, as fractions of box width/height
# (left, top, right, bottom; negative shrinks). Fitted so the crop matches the RetinaFace boxes
# used by the reference L2CS pipeline (median offsets over sample frames).
CROP_PAD = (-0.02, 0.085, -0.005, -0.035)


def head_pose(transform: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """(yaw, pitch, roll) in degrees and (tx, ty, tz) from a 4x4 face->camera matrix.

    Rotation is decomposed as R = Rz(roll) @ Ry(yaw) @ Rx(pitch).
    """
    r = np.asarray(transform, dtype=np.float64)[:3, :3]
    norms = np.linalg.norm(r, axis=0)
    r = r / np.where(norms > 1e-9, norms, 1.0)
    yaw = math.degrees(math.asin(float(np.clip(-r[2, 0], -1.0, 1.0))))
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    t = np.asarray(transform, dtype=np.float64)[:3, 3]
    return yaw, pitch, roll, float(t[0]), float(t[1]), float(t[2])


def iris_position(corner_a: np.ndarray, corner_b: np.ndarray, iris: np.ndarray) -> tuple[float, float]:
    """Iris centre relative to the eye, in units of eye width.

    corner_a is the eye corner on the image-left side, corner_b the one on the image-right side.
    u: 0 at corner_a, 1 at corner_b. v: signed distance from the corner-to-corner line,
    positive when the iris is below it in the image.
    """
    d = corner_b - corner_a
    c = iris - corner_a
    width_sq = float(d @ d)
    if width_sq < 1e-9:
        return float("nan"), float("nan")
    u = float(c @ d) / width_sq
    v = float(d[0] * c[1] - d[1] * c[0]) / width_sq
    return u, v


def landmark_features(obs: FaceObservation) -> dict[str, float]:
    px = obs.pixels()
    w, h = obs.image_size
    b = obs.blendshapes
    out: dict[str, float] = {"face_found": 1.0}
    out["iris_r_u"], out["iris_r_v"] = iris_position(px[RIGHT_EYE_OUTER], px[RIGHT_EYE_INNER], px[RIGHT_IRIS_CENTER])
    out["iris_l_u"], out["iris_l_v"] = iris_position(px[LEFT_EYE_INNER], px[LEFT_EYE_OUTER], px[LEFT_IRIS_CENTER])
    g = b.get
    out["look_h"] = 0.5 * (
        g("eyeLookOutLeft", 0.0) + g("eyeLookInRight", 0.0) - g("eyeLookInLeft", 0.0) - g("eyeLookOutRight", 0.0)
    )
    out["look_v"] = 0.5 * (
        g("eyeLookUpLeft", 0.0) + g("eyeLookUpRight", 0.0) - g("eyeLookDownLeft", 0.0) - g("eyeLookDownRight", 0.0)
    )
    yaw, pitch, roll, tx, ty, tz = head_pose(obs.transform)
    out.update(head_yaw=yaw, head_pitch=pitch, head_roll=roll, head_tx=tx, head_ty=ty, head_tz=tz)
    out["blink_r"] = g("eyeBlinkRight", 0.0)
    out["blink_l"] = g("eyeBlinkLeft", 0.0)
    x0, y0, x1, y1 = obs.bbox()
    out.update(face_cx=(x0 + x1) / 2 / w, face_cy=(y0 + y1) / 2 / h, face_w=(x1 - x0) / w, face_h=(y1 - y0) / h)
    out["gaze_yaw"] = float("nan")
    out["gaze_pitch"] = float("nan")
    return out


def face_crop(bgr: np.ndarray, obs: FaceObservation) -> np.ndarray | None:
    """Padded face crop in RGB for the gaze network, or None if the box is degenerate."""
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = obs.bbox()
    bw, bh = x1 - x0, y1 - y0
    pl, pt, pr, pb = CROP_PAD
    xa, ya = int(max(0, round(x0 - pl * bw))), int(max(0, round(y0 - pt * bh)))
    xb, yb = int(min(w, round(x1 + pr * bw))), int(min(h, round(y1 + pb * bh)))
    if xb - xa < 8 or yb - ya < 8:
        return None
    return cv2.cvtColor(bgr[ya:yb, xa:xb], cv2.COLOR_BGR2RGB)


def empty_features() -> dict[str, float]:
    row = {c: float("nan") for c in FEATURE_COLUMNS}
    row["face_found"] = 0.0
    return row


class FrameProcessor:
    """Loads the models once and turns frames into feature rows. Calls are serialised by a lock."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.landmarker = FaceLandmarker(models.model_path("face_landmarker", cfg.models_dir))
        self.gaze = None
        self.gaze_status = "disabled (use_l2cs=false)"
        if cfg.use_l2cs:
            weights = models.model_path("l2cs", cfg.models_dir)
            if weights.is_file():
                from .gaze import L2CSGaze

                self.gaze = L2CSGaze(weights, cfg.device)
                self.gaze_status = f"L2CS-Net on {self.gaze.device}"
            else:
                self.gaze_status = f"L2CS weights not found at {weights}; run `python -m eye_tracker fetch-models`"

    def describe(self) -> dict:
        return {"l2cs": self.gaze is not None, "gaze_model": self.gaze_status}

    def process_many(self, frames: list[np.ndarray]) -> list[tuple[dict[str, float], FaceObservation | None]]:
        """BGR frames -> [(feature row, observation or None)], one entry per frame."""
        with self.lock:
            results: list[tuple[dict[str, float], FaceObservation | None]] = []
            crops, crop_owner = [], []
            for i, frame in enumerate(frames):
                obs = self.landmarker.detect(frame)
                if obs is None:
                    results.append((empty_features(), None))
                    continue
                results.append((landmark_features(obs), obs))
                if self.gaze is not None:
                    crop = face_crop(frame, obs)
                    if crop is not None:
                        crops.append(crop)
                        crop_owner.append(i)
            if crops:
                angles = self.gaze.predict(crops)
                for i, (yaw, pitch) in zip(crop_owner, angles, strict=True):
                    results[i][0]["gaze_yaw"] = float(yaw)
                    results[i][0]["gaze_pitch"] = float(pitch)
            return results

    def process(self, frame: np.ndarray) -> tuple[dict[str, float], FaceObservation | None]:
        return self.process_many([frame])[0]

    def close(self) -> None:
        self.landmarker.close()


def annotate(bgr: np.ndarray, row: dict[str, float], obs: FaceObservation | None) -> np.ndarray:
    """Debug overlay: face oval, eye contours, irises and the gaze-direction arrow."""
    out = bgr.copy()
    if obs is None:
        return out
    px = obs.pixels()

    def poly(indices, color, closed=True):
        pts = px[list(indices)].round().astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], closed, color, 1, cv2.LINE_AA)

    poly(FACE_OVAL, (200, 200, 200))
    poly(RIGHT_EYE_CONTOUR, (0, 220, 0))
    poly(LEFT_EYE_CONTOUR, (0, 220, 0))
    for centre, ring in ((RIGHT_IRIS_CENTER, RIGHT_IRIS_RING), (LEFT_IRIS_CENTER, LEFT_IRIS_RING)):
        radius = float(np.linalg.norm(px[list(ring)] - px[centre], axis=1).mean())
        c = tuple(int(v) for v in px[centre].round())
        cv2.circle(out, c, max(1, int(round(radius))), (0, 200, 255), 1, cv2.LINE_AA)
        cv2.circle(out, c, 1, (0, 0, 255), -1, cv2.LINE_AA)
    yaw, pitch = row.get("gaze_yaw", float("nan")), row.get("gaze_pitch", float("nan"))
    if math.isfinite(yaw) and math.isfinite(pitch):
        origin = (px[RIGHT_IRIS_CENTER] + px[LEFT_IRIS_CENTER]) / 2
        length = (obs.bbox()[2] - obs.bbox()[0]) * 0.9
        dx = -length * math.sin(math.radians(yaw)) * math.cos(math.radians(pitch))
        dy = -length * math.sin(math.radians(pitch))
        p0 = tuple(int(v) for v in origin.round())
        p1 = (int(round(origin[0] + dx)), int(round(origin[1] + dy)))
        cv2.arrowedLine(out, p0, p1, (0, 0, 255), 2, cv2.LINE_AA, tipLength=0.18)
    return out
