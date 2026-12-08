"""Per-user calibration: ridge regression from frame features to a screen position.

Targets are fractions of the viewport (0..1 in x and y). The regularisation strength is chosen
by leave-one-target-out cross-validation, so the reported CV error is for screen positions the
model was not fitted on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Calibration:
    feature_names: list[str]
    mean: np.ndarray  # (n_features,)
    scale: np.ndarray  # (n_features,)
    weights: np.ndarray  # (n_features, 2)
    intercept: np.ndarray  # (2,)
    lam: float
    metrics: dict = field(default_factory=dict)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """x: (n, n_features) in feature_names order -> (n, 2) viewport fractions. NaN rows stay NaN."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        return ((x - self.mean) / self.scale) @ self.weights + self.intercept

    def predict_row(self, row: dict[str, float]) -> tuple[float, float] | None:
        x = np.array([[row.get(name, float("nan")) for name in self.feature_names]], dtype=np.float64)
        if not np.all(np.isfinite(x)):
            return None
        px, py = self.predict(x)[0]
        return float(px), float(py)

    def to_dict(self) -> dict:
        return {
            "feature_names": self.feature_names,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "weights": self.weights.tolist(),
            "intercept": self.intercept.tolist(),
            "lam": self.lam,
            "metrics": self.metrics,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Calibration":
        return cls(
            feature_names=list(d["feature_names"]),
            mean=np.array(d["mean"], dtype=np.float64),
            scale=np.array(d["scale"], dtype=np.float64),
            weights=np.array(d["weights"], dtype=np.float64),
            intercept=np.array(d["intercept"], dtype=np.float64),
            lam=float(d["lam"]),
            metrics=d.get("metrics", {}),
        )

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        return cls.from_dict(json.loads(Path(path).read_text()))


def _ridge(x: np.ndarray, y: np.ndarray, lam: float):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    z = (x - mean) / scale
    intercept = y.mean(axis=0)
    a = z.T @ z + lam * len(x) * np.eye(z.shape[1])
    weights = np.linalg.solve(a, z.T @ (y - intercept))
    return mean, scale, weights, intercept


def _errors_px(pred: np.ndarray, truth: np.ndarray, screen: tuple[float, float]) -> np.ndarray:
    return np.linalg.norm((pred - truth) * np.asarray(screen, dtype=np.float64), axis=1)


def _loto_predictions(x: np.ndarray, y: np.ndarray, groups: np.ndarray, lam: float) -> np.ndarray:
    pred = np.empty_like(y)
    for g in np.unique(groups):
        held = groups == g
        mean, scale, weights, intercept = _ridge(x[~held], y[~held], lam)
        pred[held] = ((x[held] - mean) / scale) @ weights + intercept
    return pred


def fit_calibration(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    feature_names: list[str],
    screen: tuple[float, float],
    lambdas: list[float] | tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0),
) -> Calibration:
    """Fit features -> screen position.

    x: (n, f) features, y: (n, 2) target positions as viewport fractions, groups: (n,) target
    index of each sample, screen: viewport (width, height) in px, used only to report errors in px.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    groups = np.asarray(groups)
    keep = np.all(np.isfinite(x), axis=1) & np.all(np.isfinite(y), axis=1)
    x, y, groups = x[keep], y[keep], groups[keep]
    n_targets = len(np.unique(groups))
    if n_targets < 5:
        raise ValueError(f"Calibration needs samples from at least 5 targets, got {n_targets}")
    if len(x) < x.shape[1] + 2:
        raise ValueError(f"Too few usable samples for calibration: {len(x)}")

    def choose_lambda(xs, ys, gs):
        scored = []
        for lam in lambdas:
            err = _errors_px(_loto_predictions(xs, ys, gs, lam), ys, screen)
            scored.append((float(err.mean()), lam))
        return min(scored)[1]

    lam = choose_lambda(x, y, groups)

    # Robust passes: drop samples whose cross-validated error is far out (saccades in flight,
    # half-blinks) and choose lambda again, until nothing more is dropped. A whole target is
    # never removed, and at most a quarter of the samples.
    n_start = len(x)
    for _ in range(6):
        cv_err = _errors_px(_loto_predictions(x, y, groups, lam), y, screen)
        med = float(np.median(cv_err))
        mad = float(np.median(np.abs(cv_err - med))) or 1e-9
        inlier = cv_err <= med + 4.0 * 1.4826 * mad
        if inlier.all():
            break
        if inlier.sum() < max(x.shape[1] + 2, 0.75 * n_start) or len(np.unique(groups[inlier])) < n_targets:
            break
        x, y, groups = x[inlier], y[inlier], groups[inlier]
        lam = choose_lambda(x, y, groups)
    n_dropped = n_start - len(x)

    cv_pred = _loto_predictions(x, y, groups, lam)
    cv_err = _errors_px(cv_pred, y, screen)
    mean, scale, weights, intercept = _ridge(x, y, lam)
    fit_err = _errors_px(((x - mean) / scale) @ weights + intercept, y, screen)
    diag = float(np.hypot(*screen))
    per_target = []
    for g in np.unique(groups):
        m = groups == g
        centre = cv_pred[m].mean(axis=0)
        per_target.append(
            {
                "target": int(g),
                "x": float(y[m][0, 0]),
                "y": float(y[m][0, 1]),
                "cv_pred_x": float(centre[0]),
                "cv_pred_y": float(centre[1]),
                "cv_error_px": float(cv_err[m].mean()),
                "n": int(m.sum()),
            }
        )
    metrics = {
        "n_targets": int(n_targets),
        "n_samples": int(len(x)),
        "n_outliers_dropped": n_dropped,
        "screen_px": [float(screen[0]), float(screen[1])],
        "fit_error_px_mean": float(fit_err.mean()),
        "cv_error_px_mean": float(cv_err.mean()),
        "cv_error_px_median": float(np.median(cv_err)),
        "cv_error_pct_diagonal": float(100.0 * cv_err.mean() / diag),
        "targets": per_target,
    }
    return Calibration(list(feature_names), mean, scale, weights, intercept, float(lam), metrics)


def evaluate(cal: Calibration, x: np.ndarray, y: np.ndarray, groups: np.ndarray, screen: tuple[float, float]) -> dict:
    """Error on held-out (validation) targets."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    groups = np.asarray(groups)
    keep = np.all(np.isfinite(x), axis=1)
    x, y, groups = x[keep], y[keep], groups[keep]
    if len(x) == 0:
        return {"n_samples": 0}
    pred = cal.predict(x)
    err = _errors_px(pred, y, screen)
    # Averaging the samples of one target first is what a fixation-level analysis would see.
    per_target = []
    for g in np.unique(groups):
        m = groups == g
        centre = pred[m].mean(axis=0)
        per_target.append(
            {
                "target": int(g),
                "x": float(y[m][0, 0]),
                "y": float(y[m][0, 1]),
                "pred_x": float(centre[0]),
                "pred_y": float(centre[1]),
                "error_px": float(_errors_px(centre[None], y[m][:1], screen)[0]),
                "sample_error_px": float(err[m].mean()),
                "n": int(m.sum()),
            }
        )
    diag = float(np.hypot(*screen))
    return {
        "n_targets": len(per_target),
        "n_samples": int(len(x)),
        "error_px_mean": float(err.mean()),
        "error_px_median": float(np.median(err)),
        "error_pct_diagonal": float(100.0 * err.mean() / diag),
        "target_error_px_mean": float(np.mean([t["error_px"] for t in per_target])),
        "targets": per_target,
    }
