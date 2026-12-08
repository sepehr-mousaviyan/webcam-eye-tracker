import math

import numpy as np

from eye_tracker.features import FEATURE_COLUMNS, REGRESSORS, empty_features, head_pose, iris_position, landmark_features
from eye_tracker.landmarks import (
    LEFT_EYE_INNER,
    LEFT_EYE_OUTER,
    LEFT_IRIS_CENTER,
    N_LANDMARKS,
    RIGHT_EYE_INNER,
    RIGHT_EYE_OUTER,
    RIGHT_IRIS_CENTER,
    FaceObservation,
)


def rot(yaw=0.0, pitch=0.0, roll=0.0):
    y, p, r = (math.radians(a) for a in (yaw, pitch, roll))
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    return rz @ ry @ rx


def test_head_pose_recovers_euler_angles_and_translation():
    m = np.eye(4)
    m[:3, :3] = rot(yaw=12, pitch=-7, roll=4) * 1.03  # a uniform scale must not change the angles
    m[:3, 3] = [1.5, -2.0, -55.0]
    yaw, pitch, roll, tx, ty, tz = head_pose(m)
    assert (round(yaw, 4), round(pitch, 4), round(roll, 4)) == (12.0, -7.0, 4.0)
    assert (tx, ty, tz) == (1.5, -2.0, -55.0)


def test_iris_position_geometry():
    a, b = np.array([100.0, 200.0]), np.array([140.0, 200.0])
    assert iris_position(a, b, np.array([120.0, 200.0])) == (0.5, 0.0)
    u, v = iris_position(a, b, np.array([110.0, 208.0]))  # left of centre and below the eye line
    assert math.isclose(u, 0.25) and math.isclose(v, 0.2)
    assert all(math.isnan(c) for c in iris_position(a, a, a))


def test_landmark_features_from_a_synthetic_face():
    lm = np.full((N_LANDMARKS, 3), 0.5, dtype=np.float32)
    lm[RIGHT_EYE_OUTER, :2], lm[RIGHT_EYE_INNER, :2], lm[RIGHT_IRIS_CENTER, :2] = (0.30, 0.4), (0.40, 0.4), (0.36, 0.4)
    lm[LEFT_EYE_INNER, :2], lm[LEFT_EYE_OUTER, :2], lm[LEFT_IRIS_CENTER, :2] = (0.60, 0.4), (0.70, 0.4), (0.66, 0.4)
    lm[0, :2], lm[1, :2] = (0.2, 0.1), (0.8, 0.9)
    blend = {"eyeBlinkLeft": 0.9, "eyeBlinkRight": 0.1, "eyeLookUpLeft": 0.4, "eyeLookUpRight": 0.6}
    obs = FaceObservation(lm, blend, np.eye(4), (640, 480))
    row = landmark_features(obs)
    assert set(row) == set(FEATURE_COLUMNS)
    assert math.isclose(row["iris_r_u"], 0.6, abs_tol=1e-5) and math.isclose(row["iris_l_u"], 0.6, abs_tol=1e-5)
    assert math.isclose(row["look_v"], 0.5, abs_tol=1e-6)
    assert row["blink_l"] == 0.9 and row["blink_r"] == 0.1
    assert math.isclose(row["face_w"], 0.6, abs_tol=1e-5) and math.isclose(row["face_h"], 0.8, abs_tol=1e-5)
    assert math.isnan(row["gaze_yaw"])  # filled in by the gaze network, not by landmarks


def test_columns_are_consistent():
    assert set(REGRESSORS) <= set(FEATURE_COLUMNS)
    row = empty_features()
    assert row["face_found"] == 0.0 and all(math.isnan(row[c]) for c in FEATURE_COLUMNS[1:])
