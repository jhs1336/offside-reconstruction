"""Image helper and frame cache tests (no video files)."""

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.vision.video.frame_cache import FrameCache
from backend.vision.video.images import (
    encode_image,
    fit_size,
    format_for_path,
    resize_image,
    save_image,
    thumbnail,
)


def _image(width: int, height: int, value: int = 0) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


# -- resizing ------------------------------------------------------------


def test_fit_size_preserves_aspect_ratio() -> None:
    assert fit_size(1920, 1080, 320, 320) == (320, 180)
    assert fit_size(1080, 1920, 320, 320) == (180, 320)
    assert fit_size(1920, 1080, max_width=960) == (960, 540)


def test_fit_size_does_not_upscale_by_default() -> None:
    assert fit_size(160, 120, 320, 320) == (160, 120)
    assert fit_size(160, 120, 320, 320, allow_upscale=True) == (320, 240)


def test_fit_size_never_exceeds_a_bound() -> None:
    for width, height in [(1919, 1081), (1001, 333), (7, 3)]:
        new_width, new_height = fit_size(width, height, 100, 50)
        assert new_width <= 100 and new_height <= 50


def test_fit_size_rejects_bad_sizes() -> None:
    with pytest.raises(ValueError):
        fit_size(0, 10, 5)
    with pytest.raises(ValueError):
        fit_size(10, 10, 0)


def test_resize_records_the_scale_for_mapping_back() -> None:
    resized = resize_image(_image(1920, 1080), 960, 960)
    assert (resized.width, resized.height) == (960, 540)
    assert resized.scale_x == pytest.approx(0.5)
    assert resized.scale_y == pytest.approx(0.5)
    assert (resized.source_width, resized.source_height) == (1920, 1080)


def test_thumbnail_limits_the_longer_side() -> None:
    thumb = thumbnail(_image(1920, 1080), 320)
    assert max(thumb.width, thumb.height) == 320
    assert thumb.width / thumb.height == pytest.approx(1920 / 1080, rel=0.01)


def test_non_rgb_input_is_rejected() -> None:
    with pytest.raises(ValueError):
        resize_image(np.zeros((10, 10), dtype=np.uint8), 5)


# -- encoding and saving -------------------------------------------------


def test_png_is_lossless() -> None:
    image = np.random.default_rng(0).integers(0, 256, (12, 16, 3), dtype=np.uint8)
    decoded = np.asarray(Image.open(io.BytesIO(encode_image(image, "png"))))
    assert np.array_equal(decoded, image)


def test_save_image_never_overwrites(tmp_path: Path) -> None:
    path = save_image(_image(8, 8), tmp_path / "frame.png")
    assert path.exists()
    with pytest.raises(FileExistsError):
        save_image(_image(8, 8, 255), path)


def test_format_comes_from_the_extension() -> None:
    assert format_for_path("a.PNG") == "png"
    assert format_for_path("a.jpg") == "jpeg"
    with pytest.raises(ValueError):
        format_for_path("a.gif")


# -- cache ---------------------------------------------------------------


def test_cache_evicts_least_recently_used_by_size() -> None:
    frame = _image(10, 10)  # 300 bytes
    cache = FrameCache(max_bytes=frame.nbytes * 2)
    cache.put(("v", 1), frame)
    cache.put(("v", 2), frame)
    assert cache.get(("v", 1)) is not None  # 1 is now most recently used
    cache.put(("v", 3), frame)

    assert ("v", 2) not in cache
    assert ("v", 1) in cache and ("v", 3) in cache
    assert cache.nbytes == frame.nbytes * 2


def test_cached_frames_are_read_only_copies() -> None:
    frame = _image(4, 4)
    cache = FrameCache()
    stored = cache.put(("v", 0), frame)
    frame[0, 0] = 255  # the caller's array stays writable and separate
    assert stored[0, 0, 0] == 0
    with pytest.raises(ValueError):
        stored[0, 0] = 1


def test_frames_larger_than_the_cache_are_not_stored() -> None:
    cache = FrameCache(max_bytes=10)
    cache.put(("v", 0), _image(10, 10))
    assert len(cache) == 0


def test_cache_counts_hits_and_misses_and_can_drop_one_video() -> None:
    cache = FrameCache()
    cache.put(("a", 0), _image(2, 2))
    cache.put(("b", 0), _image(2, 2))
    cache.get(("a", 0))
    cache.get(("a", 1))
    assert (cache.hits, cache.misses) == (1, 1)

    cache.discard_source("a")
    assert ("a", 0) not in cache and ("b", 0) in cache
