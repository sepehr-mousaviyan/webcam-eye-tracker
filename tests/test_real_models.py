"""Runs the real models on an image of a face. Skipped unless you point it at one:

EYE_TRACKER_TEST_IMAGE=/path/to/face.jpg pytest tests/test_real_models.py
"""

import math
import os

import pytest

from eye_tracker import models
from eye_tracker.config import load_config

IMAGE = os.environ.get("EYE_TRACKER_TEST_IMAGE")
pytestmark = pytest.mark.skipif(not IMAGE, reason="set EYE_TRACKER_TEST_IMAGE to a photo of a face")


def test_real_pipeline_on_a_face():
    import cv2

    from eye_tracker.features import FrameProcessor, annotate

    cfg = load_config()
    assert models.is_valid("face_landmarker", cfg.models_dir)
    processor = FrameProcessor(cfg)
    frame = cv2.imread(IMAGE)
    row, obs = processor.process(frame)
    assert row["face_found"] == 1.0 and obs.landmarks.shape == (478, 3)
    assert 0.0 < row["iris_r_u"] < 1.0 and 0.0 < row["iris_l_u"] < 1.0
    assert abs(row["head_yaw"]) < 60 and row["head_tz"] < 0
    if processor.gaze is not None:
        assert math.isfinite(row["gaze_yaw"]) and abs(row["gaze_yaw"]) < 60 and abs(row["gaze_pitch"]) < 60
    assert annotate(frame, row, obs).shape == frame.shape
    batch = processor.process_many([frame, frame * 0])
    assert batch[0][0]["face_found"] == 1.0 and batch[1][0]["face_found"] == 0.0
    assert batch[0][0]["gaze_yaw"] == pytest.approx(row["gaze_yaw"], abs=1e-3) or processor.gaze is None
    processor.close()
