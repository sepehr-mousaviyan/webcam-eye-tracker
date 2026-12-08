"""Session-level steps: frames -> features, features + targets -> calibration, and the final export."""

from __future__ import annotations

import csv
import json
import math
from typing import Callable

import cv2
import numpy as np

from .calibration import Calibration, evaluate, fit_calibration
from .config import Config
from .features import FEATURE_COLUMNS, REGRESSORS, FrameProcessor, empty_features
from .session import Session

GAZE_COLUMNS = (
    ["frame_idx", "t_ms", "phase", "face_found", "blink", "gaze_x", "gaze_y", "gaze_x_px", "gaze_y_px"]
    + ["target_kind", "target_idx", "target_x_px", "target_y_px", "in_sample_window"]
    + FEATURE_COLUMNS[1:]
)


def process_pending(
    session: Session, processor: FrameProcessor, batch_size: int = 8, progress: Callable[[int, int], None] | None = None
) -> int:
    """Compute features for every stored frame that does not have them yet."""
    pending = session.pending_frames()
    total = len(pending)
    for start in range(0, total, batch_size):
        chunk = pending[start : start + batch_size]
        images, rows = [], []
        for r in chunk:
            img = cv2.imread(str(session.dir / r["file"]))
            if img is None:  # unreadable upload: record it as a frame without a face
                session.add_features(int(r["frame_idx"]), float(r["t_ms"]), empty_features())
                continue
            images.append(img)
            rows.append(r)
        for r, (features, _obs) in zip(rows, processor.process_many(images), strict=True):
            session.add_features(int(r["frame_idx"]), float(r["t_ms"]), features)
        if progress:
            progress(min(start + batch_size, total), total)
    return total


def latest_targets(session: Session) -> list[dict]:
    """Target events of the most recent calibration run."""
    targets = [e for e in session.read_events() if e.get("type") == "target"]
    if not targets:
        return []
    run = max(int(e.get("run", 0)) for e in targets)
    return [e for e in targets if int(e.get("run", 0)) == run]


def _viewport(targets: list[dict], meta: dict) -> tuple[float, float]:
    vp = (targets[0].get("viewport") if targets else None) or meta.get("viewport") or {}
    return float(vp.get("w") or 1920), float(vp.get("h") or 1080)


def _is_blink(row: dict, threshold: float) -> bool:
    return (row["blink_r"] > threshold) or (row["blink_l"] > threshold)


def _samples(rows: list[dict], targets: list[dict], kind: str, names: list[str], blink_threshold: float):
    xs, ys, gs = [], [], []
    for target in targets:
        if target.get("kind") != kind:
            continue
        for row in rows:
            if not (target["t_start"] <= row["t_ms"] <= target["t_end"]):
                continue
            if row["face_found"] != 1.0 or _is_blink(row, blink_threshold):
                continue
            xs.append([row[n] for n in names])
            ys.append([float(target["x"]), float(target["y"])])
            gs.append(int(target["idx"]))
    return np.array(xs, dtype=np.float64).reshape(-1, len(names)), np.array(ys).reshape(-1, 2), np.array(gs)


def _degrees(error_px: float, meta: dict) -> float | None:
    """On-screen error as visual angle. Only possible when the operator entered the physical
    screen diagonal and the viewing distance; nothing is guessed."""
    diag_in, distance_cm = meta.get("screen_diagonal_in"), meta.get("viewing_distance_cm")
    screen = meta.get("screen") or {}
    if not diag_in or not distance_cm or not screen.get("w") or not screen.get("h"):
        return None
    px_per_cm = math.hypot(screen["w"], screen["h"]) / (float(diag_in) * 2.54)
    return math.degrees(math.atan2(error_px / px_per_cm, float(distance_cm)))


def calibrate(session: Session, cfg: Config) -> Calibration:
    """Fit the mapping from the latest calibration run and store it on the session."""
    targets = latest_targets(session)
    if not targets:
        raise ValueError("no calibration targets recorded for this session")
    rows = session.read_features()
    meta = session.meta
    screen = _viewport(targets, meta)

    # Use the regressors that are available for (nearly) all usable calibration samples.
    probe, _, _ = _samples(rows, targets, "calibration", REGRESSORS, cfg.blink_threshold)
    if len(probe) == 0:
        raise ValueError("no usable frames inside the calibration windows (face not visible?)")
    finite = np.isfinite(probe).mean(axis=0)
    names = [n for n, share in zip(REGRESSORS, finite, strict=True) if share >= 0.95]

    x, y, g = _samples(rows, targets, "calibration", names, cfg.blink_threshold)
    cal = fit_calibration(x, y, g, names, screen, cfg.ridge_lambdas)
    xv, yv, gv = _samples(rows, targets, "validation", names, cfg.blink_threshold)
    cal.metrics["validation"] = evaluate(cal, xv, yv, gv, screen)

    cal.metrics["cv_error_deg"] = _degrees(cal.metrics["cv_error_px_mean"], meta)
    if cal.metrics["validation"].get("n_samples"):
        cal.metrics["validation"]["error_deg"] = _degrees(cal.metrics["validation"]["error_px_mean"], meta)
    cal.metrics["run"] = int(targets[0].get("run", 0))
    session.set_calibration(cal)
    return cal


def _target_at(t_ms: float, targets: list[dict]) -> tuple[dict | None, bool]:
    """Target on screen at time t and whether t is inside its sampling window."""
    for i, target in enumerate(targets):
        t_off = targets[i + 1]["t_on"] if i + 1 < len(targets) else target["t_end"]
        if target["t_on"] <= t_ms <= max(t_off, target["t_end"]):
            return target, target["t_start"] <= t_ms <= target["t_end"]
    return None, False


def finalize(session: Session, processor: FrameProcessor | None, cfg: Config) -> dict:
    """Process anything left, then write gaze.csv, summary.json and report.png."""
    if processor is not None:
        process_pending(session, processor, cfg.batch_size)
    rows = session.read_features()
    phases = {int(r["frame_idx"]): r["phase"] for r in session.read_frames()}
    all_targets = sorted((e for e in session.read_events() if e.get("type") == "target"), key=lambda e: e["t_on"])
    targets = latest_targets(session)
    meta = session.meta
    screen_w, screen_h = _viewport(targets, meta)
    cal = session.calibration

    predictions = np.full((len(rows), 2), np.nan)
    if cal is not None and rows:
        x = np.array([[r[n] for n in cal.feature_names] for r in rows], dtype=np.float64)
        ok = np.all(np.isfinite(x), axis=1)
        if ok.any():
            predictions[ok] = cal.predict(x[ok])

    with open(session.dir / "gaze.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(GAZE_COLUMNS)
        for row, (gx, gy) in zip(rows, predictions, strict=True):
            target, sampling = _target_at(row["t_ms"], all_targets)
            found = row["face_found"] == 1.0
            out = {
                "frame_idx": row["frame_idx"],
                "t_ms": f"{row['t_ms']:.3f}",
                "phase": phases.get(row["frame_idx"], ""),
                "face_found": int(found),
                "blink": int(found and _is_blink(row, cfg.blink_threshold)),
                "gaze_x": gx,
                "gaze_y": gy,
                "gaze_x_px": gx * screen_w,
                "gaze_y_px": gy * screen_h,
                "target_kind": target.get("kind", "") if target else "",
                "target_idx": target.get("idx", "") if target else "",
                "target_x_px": float(target["x"]) * screen_w if target else float("nan"),
                "target_y_px": float(target["y"]) * screen_h if target else float("nan"),
                "in_sample_window": int(sampling),
                **{c: row[c] for c in FEATURE_COLUMNS[1:]},
            }
            writer.writerow([_cell(out[c]) for c in GAZE_COLUMNS])

    live = [r for r in rows if phases.get(r["frame_idx"]) == "live"]
    live_dt = np.diff([r["t_ms"] for r in live]) if len(live) > 1 else np.array([])
    found = [r for r in rows if r["face_found"] == 1.0]
    summary = {
        "session_id": session.id,
        "participant": meta.get("participant", ""),
        "n_frames": len(rows),
        "n_frames_by_phase": {p: sum(1 for r in rows if phases.get(r["frame_idx"]) == p) for p in sorted(set(phases.values()))},
        "face_found_rate": len(found) / len(rows) if rows else None,
        "blink_rate": (sum(_is_blink(r, cfg.blink_threshold) for r in found) / len(found)) if found else None,
        "live_duration_s": (live[-1]["t_ms"] - live[0]["t_ms"]) / 1000 if len(live) > 1 else 0.0,
        "live_fps_median": float(1000.0 / np.median(live_dt)) if len(live_dt) and np.median(live_dt) > 0 else None,
        "viewport_px": [screen_w, screen_h],
        "calibrated": cal is not None,
        "calibration": cal.metrics if cal is not None else None,
        "features_used": cal.feature_names if cal is not None else None,
        "gaze_model": meta.get("gaze_model"),
        "client": meta.get("client_stats"),
    }
    (session.dir / "summary.json").write_text(json.dumps(summary, indent=2))
    try:
        write_report(session, rows, predictions, phases, summary)
    except Exception as exc:  # the data files matter more than the picture
        summary["report_error"] = repr(exc)
    return summary


def _cell(value) -> str:
    if isinstance(value, float):
        return "" if value != value else f"{value:.6g}"
    return str(value)


def write_report(session: Session, rows: list[dict], predictions: np.ndarray, phases: dict, summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w, h = summary["viewport_px"]
    cal = summary.get("calibration") or {}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=110)

    ax1.set_title("Calibration check (cross = target, dot = prediction)")
    for t in cal.get("targets", []):
        ax1.plot([t["x"] * w, t["cv_pred_x"] * w], [t["y"] * h, t["cv_pred_y"] * h], color="tab:blue", lw=1)
        ax1.plot(t["x"] * w, t["y"] * h, "+", color="k", ms=10)
        ax1.plot(t["cv_pred_x"] * w, t["cv_pred_y"] * h, "o", color="tab:blue", ms=5)
    for t in (cal.get("validation") or {}).get("targets", []):
        ax1.plot([t["x"] * w, t["pred_x"] * w], [t["y"] * h, t["pred_y"] * h], color="tab:orange", lw=1)
        ax1.plot(t["x"] * w, t["y"] * h, "x", color="k", ms=8)
        ax1.plot(t["pred_x"] * w, t["pred_y"] * h, "s", color="tab:orange", ms=5)
    label = []
    if cal:
        label.append(f"cross-validated: {cal['cv_error_px_mean']:.0f} px")
        val = cal.get("validation") or {}
        if val.get("n_samples"):
            label.append(f"held-out targets: {val['error_px_mean']:.0f} px")
    ax1.set_xlabel(" | ".join(label) if label else "not calibrated")

    ax2.set_title("Gaze during live tracking")
    live = np.array([phases.get(r["frame_idx"]) == "live" for r in rows], dtype=bool)
    if live.any():
        pts = predictions[live]
        ax2.plot(pts[:, 0] * w, pts[:, 1] * h, "-", color="0.75", lw=0.6)
        ax2.scatter(pts[:, 0] * w, pts[:, 1] * h, c=np.arange(len(pts)), cmap="viridis", s=8)
    ax2.set_xlabel(f"{int(live.sum())} live frames (colour = time)")
    for ax in (ax1, ax2):
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_aspect("equal")
        ax.set_ylabel("viewport px")
    fig.suptitle(session.id)
    fig.tight_layout()
    fig.savefig(session.dir / "report.png")
    plt.close(fig)
