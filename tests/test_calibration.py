import numpy as np
import pytest

from eye_tracker.calibration import Calibration, evaluate, fit_calibration

SCREEN = (1920.0, 1080.0)


def synthetic(n_targets=13, per_target=12, noise=0.3, seed=0):
    """Features that are a noisy linear function of the gaze target, plus two nuisance columns."""
    rng = np.random.default_rng(seed)
    targets = rng.uniform(0.05, 0.95, size=(n_targets, 2))
    x, y, g = [], [], []
    for i, (tx, ty) in enumerate(targets):
        for _ in range(per_target):
            yaw = -40 * (tx - 0.5) + rng.normal(0, noise)
            pitch = -25 * (ty - 0.5) + rng.normal(0, noise)
            x.append([yaw, pitch, rng.normal(), 5.0])  # one pure-noise column, one constant column
            y.append([tx, ty])
            g.append(i)
    return np.array(x), np.array(y), np.array(g)


def test_recovers_linear_mapping():
    x, y, g = synthetic()
    cal = fit_calibration(x, y, g, ["yaw", "pitch", "noise", "const"], SCREEN)
    assert cal.metrics["cv_error_px_mean"] < 40
    assert cal.metrics["n_targets"] == 13
    xv, yv, gv = synthetic(n_targets=5, seed=1)
    held_out = evaluate(cal, xv, yv, gv, SCREEN)
    assert held_out["error_px_mean"] < 40
    assert held_out["n_targets"] == 5


def test_cv_error_is_not_the_training_error():
    # With pure-noise features the fit can look fine in-sample; the CV error must expose it.
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 10))
    g = np.repeat(np.arange(6), 10)
    y = rng.uniform(0, 1, size=(6, 2))[g]
    cal = fit_calibration(x, y, g, [f"f{i}" for i in range(10)], SCREEN)
    assert cal.metrics["cv_error_px_mean"] > 300
    assert cal.metrics["cv_error_px_mean"] >= cal.metrics["fit_error_px_mean"]


def test_outlier_samples_are_dropped():
    x, y, g = synthetic(noise=0.2)
    x[::25, :2] += 30  # a few frames caught mid-saccade
    cal = fit_calibration(x, y, g, ["yaw", "pitch", "noise", "const"], SCREEN)
    assert cal.metrics["n_outliers_dropped"] >= 4
    assert cal.metrics["cv_error_px_mean"] < 40


def test_nan_rows_ignored_and_prediction_keeps_nan():
    x, y, g = synthetic()
    x[3, 0] = np.nan
    cal = fit_calibration(x, y, g, ["yaw", "pitch", "noise", "const"], SCREEN)
    assert cal.metrics["n_samples"] <= len(x) - 1
    assert cal.predict_row({"yaw": float("nan"), "pitch": 0.0, "noise": 0.0, "const": 5.0}) is None
    px, py = cal.predict_row({"yaw": 0.0, "pitch": 0.0, "noise": 0.0, "const": 5.0})
    assert abs(px - 0.5) < 0.05 and abs(py - 0.5) < 0.05


def test_too_few_targets_rejected():
    x, y, g = synthetic(n_targets=4)
    with pytest.raises(ValueError):
        fit_calibration(x, y, g, ["yaw", "pitch", "noise", "const"], SCREEN)


def test_json_round_trip(tmp_path):
    x, y, g = synthetic()
    cal = fit_calibration(x, y, g, ["yaw", "pitch", "noise", "const"], SCREEN)
    cal.save(tmp_path / "c.json")
    again = Calibration.load(tmp_path / "c.json")
    np.testing.assert_allclose(again.predict(x[:5]), cal.predict(x[:5]))
