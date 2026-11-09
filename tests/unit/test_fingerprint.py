"""Fingerprint and pixel-hash tests (no video files)."""

from pathlib import Path

import numpy as np
import pytest

from backend.vision.video import fingerprint_file, pixel_sha256


def test_same_bytes_give_the_same_id(tmp_path: Path) -> None:
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"x" * 1000)
    b.write_bytes(b"x" * 1000)
    assert fingerprint_file(a).video_id == fingerprint_file(b).video_id


def test_size_head_and_tail_changes_change_the_id(tmp_path: Path) -> None:
    base = bytearray(b"a" * 100)
    path = tmp_path / "v.bin"
    path.write_bytes(base)
    original = fingerprint_file(path, sample_bytes=10).video_id

    for variant in (base + b"a", b"b" + base[1:], base[:-1] + b"b"):
        path.write_bytes(variant)
        assert fingerprint_file(path, sample_bytes=10).video_id != original


def test_a_middle_edit_is_not_detected(tmp_path: Path) -> None:
    # Documented limit of the sampled fingerprint.
    path = tmp_path / "v.bin"
    path.write_bytes(b"a" * 100)
    original = fingerprint_file(path, sample_bytes=10).video_id
    path.write_bytes(b"a" * 50 + b"b" + b"a" * 49)
    assert fingerprint_file(path, sample_bytes=10).video_id == original


def test_fingerprint_rejects_bad_sample_size(tmp_path: Path) -> None:
    path = tmp_path / "v.bin"
    path.write_bytes(b"a")
    with pytest.raises(ValueError):
        fingerprint_file(path, sample_bytes=0)


def test_pixel_hash_depends_on_pixels_and_shape() -> None:
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    same = pixel_sha256(image)
    assert pixel_sha256(image.copy()) == same

    changed = image.copy()
    changed[0, 0, 0] = 1
    assert pixel_sha256(changed) != same
    # Same bytes, different shape.
    assert pixel_sha256(np.zeros((6, 4, 3), dtype=np.uint8)) != same
