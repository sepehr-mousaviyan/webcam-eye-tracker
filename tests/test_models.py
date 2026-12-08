import hashlib

import pytest

from eye_tracker import models


def test_fetch_verifies_checksum(tmp_path, monkeypatch):
    source = tmp_path / "source.bin"
    source.write_bytes(b"weights" * 1000)
    good = hashlib.sha256(source.read_bytes()).hexdigest()
    spec = models.ModelSpec("w.bin", good, source.as_uri(), "test file")
    monkeypatch.setitem(models.MODELS, "test", spec)
    target = tmp_path / "models"

    assert not models.is_valid("test", target)
    path = models.fetch("test", target, log=lambda *_: None)
    assert path.read_bytes() == source.read_bytes() and models.is_valid("test", target)

    path.write_bytes(b"corrupted")  # a damaged file is replaced, not trusted
    models.fetch("test", target, log=lambda *_: None)
    assert models.is_valid("test", target)

    monkeypatch.setitem(models.MODELS, "test", models.ModelSpec("w.bin", "0" * 64, source.as_uri(), ""))
    with pytest.raises(RuntimeError):
        models.fetch("test", target, force=True, log=lambda *_: None)
    assert not (target / "w.bin.part").exists()


def test_bundled_model_cannot_be_downloaded(tmp_path):
    with pytest.raises(FileNotFoundError):
        models.fetch("face_landmarker", tmp_path, log=lambda *_: None)
