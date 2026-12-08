"""Command line: python -m eye_tracker {fetch-models,check,serve,process}"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__, models
from .config import load_config


def _config(args):
    overrides = {}
    if getattr(args, "no_l2cs", False):
        overrides["use_l2cs"] = False
    if getattr(args, "device", None):
        overrides["device"] = args.device
    return load_config(args.config, **overrides)


def cmd_fetch_models(args) -> int:
    cfg = _config(args)
    for name in models.MODELS:
        models.fetch(name, cfg.models_dir, force=args.force)
    return 0


def cmd_check(args) -> int:
    """Load the models and run them once, so setup problems show up before a participant does."""
    import cv2
    import numpy as np

    from .features import FrameProcessor

    cfg = _config(args)
    for name in models.MODELS:
        path = models.model_path(name, cfg.models_dir)
        state = "ok" if models.is_valid(name, cfg.models_dir) else ("MISSING" if not path.exists() else "BAD CHECKSUM")
        print(f"{state:12s} {path}")
    processor = FrameProcessor(cfg)
    print("gaze model:", processor.describe()["gaze_model"])
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"cannot read image {args.image}", file=sys.stderr)
            return 2
    else:
        frame = np.zeros((cfg.capture_height, cfg.capture_width, 3), dtype=np.uint8)
    t0 = time.perf_counter()
    row, _ = processor.process(frame)
    dt = time.perf_counter() - t0
    if args.image:
        print(json.dumps({k: (None if v != v else round(v, 4)) for k, v in row.items()}, indent=2))
    else:
        print("blank test frame: face_found =", int(row["face_found"]), "(expected 0)")
    print(f"one frame took {dt * 1000:.0f} ms (first call includes warm-up)")
    processor.close()
    return 0


def cmd_serve(args) -> int:
    import logging

    from .web.app import create_app

    logging.getLogger("werkzeug").setLevel(logging.WARNING)  # one log line per frame is noise
    cfg = _config(args)
    app = create_app(cfg)
    print(f"eye_tracker {__version__}: loading models...")
    info = app.extensions["eye_tracker"]["get_processor"]().describe()
    print(f"gaze model: {info['gaze_model']}")
    print(f"sessions are saved under {cfg.data_dir}")
    print(f"open http://{args.host}:{args.port} in Chrome, Edge or Firefox")
    app.run(host=args.host, port=args.port, threaded=True, debug=False)
    return 0


def cmd_process(args) -> int:
    """Rebuild features, calibration and gaze.csv for a stored session from its frames."""
    from .features import FrameProcessor
    from .processing import calibrate, finalize, latest_targets, process_pending
    from .session import Session

    cfg = _config(args)
    directory = Path(args.session).resolve()
    if not (directory / "meta.json").is_file():
        print(f"{directory} is not a session folder (no meta.json)", file=sys.stderr)
        return 2
    if args.recompute:
        (directory / "features.csv").unlink(missing_ok=True)
    session = Session(directory)
    processor = FrameProcessor(cfg)
    n = process_pending(
        session, processor, cfg.batch_size, progress=lambda done, total: print(f"\rframes {done}/{total}", end="", flush=True)
    )
    if n:
        print()
    if latest_targets(session):
        cal = calibrate(session, cfg)
        print(f"calibration: cross-validated error {cal.metrics['cv_error_px_mean']:.0f} px")
    summary = finalize(session, processor, cfg)
    processor.close()
    print(f"wrote {directory / 'gaze.csv'} ({summary['n_frames']} frames)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eye_tracker", description="Webcam eye tracker")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--config", help="JSON file overriding defaults (see eye_tracker/config.py)")
        p.add_argument("--no-l2cs", action="store_true", help="landmark features only; no gaze network")
        p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], help="device for the gaze network")

    p = sub.add_parser("fetch-models", help="download/verify model files")
    common(p)
    p.add_argument("--force", action="store_true", help="download again even if present")
    p.set_defaults(func=cmd_fetch_models)

    p = sub.add_parser("check", help="verify the installation by running the models once")
    common(p)
    p.add_argument("--image", help="run on this image and print its features")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("serve", help="start the web app")
    common(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("process", help="reprocess a stored session from its frames")
    common(p)
    p.add_argument("session", help="path to a session folder under data/")
    p.add_argument("--recompute", action="store_true", help="discard existing features and recompute them")
    p.set_defaults(func=cmd_process)

    args = parser.parse_args(argv)
    return args.func(args)
