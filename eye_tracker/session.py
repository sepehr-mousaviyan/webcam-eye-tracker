"""On-disk session storage. One folder per recording session:

data/<session_id>/
    meta.json          participant label, screen/viewport geometry, browser, model info
    frames/000123.jpg  raw webcam frames as captured
    frames.csv         frame_idx, t_ms (client clock), t_server_ms, phase, file
    features.csv       frame_idx, t_ms + per-frame features
    events.jsonl       calibration targets, markers and other timestamped events
    calibration.json   fitted mapping + accuracy metrics
    gaze.csv           final per-frame gaze point (written by finalize)
    summary.json, report.png
"""

from __future__ import annotations

import csv
import json
import re
import secrets
import threading
import time
from pathlib import Path

from .calibration import Calibration
from .features import FEATURE_COLUMNS

SESSION_ID_RE = re.compile(r"^\d{8}-\d{6}_[A-Za-z0-9-]{1,40}_[0-9a-f]{4}$")
FRAME_COLUMNS = ["frame_idx", "t_ms", "t_server_ms", "phase", "file"]
FEATURE_FILE_COLUMNS = ["frame_idx", "t_ms"] + FEATURE_COLUMNS
PHASES = {"setup", "calibration", "live"}


def _label(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9-]+", "-", str(text or "")).strip("-")[:40]
    return cleaned or "anon"


def _fmt(value) -> str:
    if isinstance(value, float):
        return "" if value != value else f"{value:.6g}"
    return str(value)


class Session:
    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.id = self.dir.name
        self.frames_dir = self.dir / "frames"
        self.lock = threading.RLock()
        self.job = {"state": "idle", "done": 0, "total": 0, "error": None}
        self.calibration: Calibration | None = None
        self._frame_ids: set[int] = set()
        self._feature_ids: set[int] = set()
        if (self.dir / "frames.csv").exists():
            self._frame_ids = {int(r["frame_idx"]) for r in self.read_frames()}
        if (self.dir / "features.csv").exists():
            self._feature_ids = {int(r["frame_idx"]) for r in self._read_csv("features.csv")}
        if (self.dir / "calibration.json").exists():
            self.calibration = Calibration.load(self.dir / "calibration.json")

    # ---- metadata -------------------------------------------------------------------------
    @property
    def meta(self) -> dict:
        return json.loads((self.dir / "meta.json").read_text())

    def update_meta(self, **values) -> dict:
        with self.lock:
            meta = self.meta
            meta.update(values)
            (self.dir / "meta.json").write_text(json.dumps(meta, indent=2))
            return meta

    # ---- writing --------------------------------------------------------------------------
    def _append_csv(self, name: str, columns: list[str], row: dict) -> None:
        path = self.dir / name
        new = not path.exists()
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(columns)
            writer.writerow([_fmt(row.get(c, "")) for c in columns])

    def add_frame(self, frame_idx: int, t_ms: float, phase: str, jpeg: bytes | None) -> Path | None:
        """Record a frame. Returns the saved file path (None when the image is not kept)."""
        if phase not in PHASES:
            raise ValueError(f"unknown phase {phase!r}")
        with self.lock:
            if frame_idx in self._frame_ids:
                raise KeyError(f"frame {frame_idx} already stored")
            rel = ""
            path = None
            if jpeg is not None:
                self.frames_dir.mkdir(exist_ok=True)
                rel = f"frames/{frame_idx:06d}.jpg"
                path = self.dir / rel
                path.write_bytes(jpeg)
            self._append_csv(
                "frames.csv",
                FRAME_COLUMNS,
                {
                    "frame_idx": frame_idx,
                    "t_ms": f"{t_ms:.3f}",
                    "t_server_ms": f"{time.time() * 1000:.3f}",
                    "phase": phase,
                    "file": rel,
                },
            )
            self._frame_ids.add(frame_idx)
            return path

    def add_features(self, frame_idx: int, t_ms: float, row: dict[str, float]) -> None:
        with self.lock:
            if frame_idx in self._feature_ids:
                return
            self._append_csv("features.csv", FEATURE_FILE_COLUMNS, {"frame_idx": frame_idx, "t_ms": f"{t_ms:.3f}", **row})
            self._feature_ids.add(frame_idx)

    def add_events(self, events: list[dict]) -> int:
        with self.lock:
            with open(self.dir / "events.jsonl", "a") as f:
                for event in events:
                    if not isinstance(event, dict) or "type" not in event:
                        raise ValueError("each event must be an object with a 'type'")
                    f.write(json.dumps(event) + "\n")
        return len(events)

    def set_calibration(self, cal: Calibration) -> None:
        with self.lock:
            cal.save(self.dir / "calibration.json")
            self.calibration = cal

    # ---- reading --------------------------------------------------------------------------
    def _read_csv(self, name: str) -> list[dict]:
        path = self.dir / name
        if not path.exists():
            return []
        with self.lock, open(path, newline="") as f:
            return list(csv.DictReader(f))

    def read_frames(self) -> list[dict]:
        return self._read_csv("frames.csv")

    def read_features(self) -> list[dict]:
        """Feature rows with numeric values (missing -> NaN), sorted by frame index."""
        rows = []
        for r in self._read_csv("features.csv"):
            row = {"frame_idx": int(r["frame_idx"]), "t_ms": float(r["t_ms"])}
            for c in FEATURE_COLUMNS:
                row[c] = float(r[c]) if r.get(c, "") != "" else float("nan")
            rows.append(row)
        rows.sort(key=lambda r: r["frame_idx"])
        return rows

    def read_events(self) -> list[dict]:
        path = self.dir / "events.jsonl"
        if not path.exists():
            return []
        with self.lock:
            return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def pending_frames(self) -> list[dict]:
        """Stored frames that have an image on disk but no feature row yet."""
        return [r for r in self.read_frames() if r["file"] and int(r["frame_idx"]) not in self._feature_ids]


class SessionStore:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def create(self, meta: dict) -> Session:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        sid = f"{stamp}_{_label(meta.get('participant', ''))}_{secrets.token_hex(2)}"
        directory = self.data_dir / sid
        directory.mkdir()
        full = {"session_id": sid, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **meta}
        (directory / "meta.json").write_text(json.dumps(full, indent=2))
        session = Session(directory)
        with self._lock:
            self._sessions[sid] = session
        return session

    def get(self, sid: str) -> Session:
        if not SESSION_ID_RE.match(sid or ""):
            raise KeyError("invalid session id")
        with self._lock:
            if sid in self._sessions:
                return self._sessions[sid]
            directory = self.data_dir / sid
            if not (directory / "meta.json").is_file():
                raise KeyError("unknown session")
            session = Session(directory)
            self._sessions[sid] = session
            return session
