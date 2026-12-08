"""Configuration: defaults live here, a JSON file can override any field."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _grid(xs: list[float], ys: list[float]) -> list[list[float]]:
    return [[x, y] for y in ys for x in xs]


# 3x3 grid plus the four quadrant centres: 13 targets, positions as fractions of the viewport.
DEFAULT_CALIBRATION_POINTS = _grid([0.08, 0.5, 0.92], [0.1, 0.5, 0.9]) + _grid([0.29, 0.71], [0.3, 0.7])
# Held-out targets, never used for fitting; they give the accuracy number to trust.
DEFAULT_VALIDATION_POINTS = [[0.2, 0.2], [0.8, 0.2], [0.5, 0.65], [0.2, 0.85], [0.8, 0.85]]


@dataclass
class Config:
    data_dir: Path = REPO_ROOT / "data"
    models_dir: Path = REPO_ROOT / "models"

    # Gaze model. With use_l2cs=False the tracker runs on MediaPipe landmarks only (fast on CPU).
    use_l2cs: bool = True
    device: str = "auto"  # auto | cpu | cuda | mps
    batch_size: int = 8

    # Capture (browser side).
    capture_width: int = 640
    capture_height: int = 480
    jpeg_quality: float = 0.9
    calibration_fps: float = 10.0  # frames per second recorded while a calibration dot is being sampled
    live_fps: float = 30.0  # upper bound; live mode sends one frame at a time
    save_live_frames: bool = True

    # Calibration procedure.
    calibration_points: list[list[float]] = field(default_factory=lambda: [list(p) for p in DEFAULT_CALIBRATION_POINTS])
    validation_points: list[list[float]] = field(default_factory=lambda: [list(p) for p in DEFAULT_VALIDATION_POINTS])
    settle_ms: int = 900  # time for the eyes to land on a new target before sampling
    sample_ms: int = 1100  # sampling window per target
    blink_threshold: float = 0.5
    ridge_lambdas: list[float] = field(default_factory=lambda: [0.01, 0.1, 1.0, 10.0, 100.0])

    def client_dict(self) -> dict:
        """The subset the browser needs."""
        keys = (
            "capture_width capture_height jpeg_quality calibration_fps live_fps "
            "calibration_points validation_points settle_ms sample_ms"
        ).split()
        return {k: getattr(self, k) for k in keys}

    def to_json_dict(self) -> dict:
        d = asdict(self)
        d["data_dir"] = str(self.data_dir)
        d["models_dir"] = str(self.models_dir)
        return d


def load_config(path: str | os.PathLike | None = None, **overrides) -> Config:
    cfg = Config()
    values: dict = {}
    if path:
        values.update(json.loads(Path(path).read_text()))
    if os.environ.get("EYE_TRACKER_MODELS"):
        values.setdefault("models_dir", os.environ["EYE_TRACKER_MODELS"])
    if os.environ.get("EYE_TRACKER_DATA"):
        values.setdefault("data_dir", os.environ["EYE_TRACKER_DATA"])
    values.update({k: v for k, v in overrides.items() if v is not None})
    known = {f.name for f in fields(Config)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    for key, value in values.items():
        if key in ("data_dir", "models_dir"):
            value = Path(value).expanduser().resolve()
        setattr(cfg, key, value)
    return cfg
