"""Model files: where they live, where they come from, and checksum verification."""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    sha256: str
    url: str | None  # None: shipped in the repo
    note: str


MODELS: dict[str, ModelSpec] = {
    "face_landmarker": ModelSpec(
        filename="face_landmarker.task",
        sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        url=None,
        note="MediaPipe Face Landmarker (478 landmarks, blendshapes, head transform). Apache-2.0. Shipped in models/.",
    ),
    "l2cs": ModelSpec(
        filename="L2CSNet_gaze360.pkl",
        sha256="8a7f3480d868dd48261e1d59f915b0ef0bb33ea12ea00938fb2168f212080665",
        url=(
            "https://github.com/sepehr-mousaviyan/Video_based_eye_tracking/raw/develop/gaze_extraction/models/L2CSNet_gaze360.pkl"
        ),
        note="L2CS-Net ResNet-50 trained on Gaze360 (Abdelrahman et al.). 96 MB, downloaded on demand.",
    ),
}


def model_path(name: str, models_dir: Path) -> Path:
    return Path(models_dir) / MODELS[name].filename


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid(name: str, models_dir: Path) -> bool:
    path = model_path(name, models_dir)
    return path.is_file() and sha256_of(path) == MODELS[name].sha256


def fetch(name: str, models_dir: Path, *, force: bool = False, log=print) -> Path:
    """Make sure a model file is present and matches its checksum; download it if needed."""
    spec = MODELS[name]
    path = model_path(name, models_dir)
    if path.is_file() and not force:
        if sha256_of(path) == spec.sha256:
            log(f"ok       {spec.filename}")
            return path
        log(f"checksum mismatch for {path}, fetching again")
    if spec.url is None:
        raise FileNotFoundError(
            f"{path} is missing or corrupt. It ships with the repository: restore it with "
            f"`git checkout -- models/{spec.filename}`."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    log(f"download {spec.filename} <- {spec.url}")
    with urllib.request.urlopen(spec.url) as response, open(tmp, "wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    digest = sha256_of(tmp)
    if digest != spec.sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded {spec.filename} has sha256 {digest}, expected {spec.sha256}")
    tmp.replace(path)
    log(f"saved    {path}")
    return path
