"""Resize, thumbnail, encode and save decoded frames.

Images are ``H x W x 3`` uint8 RGB arrays in the video's stored pixel size.
Resizing preserves the stored aspect ratio and records the exact scale, so
coordinates measured on a resized image can be mapped back to source pixels:
``x_source = x_resized / scale_x``.

Note: for non-square-pixel video (sample aspect ratio != 1) the stored
aspect ratio differs from the display aspect ratio. These functions keep
the stored one so pixel coordinates stay consistent with the decoder.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image

ImageFormat = Literal["png", "jpeg"]

DEFAULT_THUMBNAIL_SIZE = 320
_SUFFIX_FORMATS: dict[str, ImageFormat] = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg"}


@dataclass(frozen=True)
class ResizedImage:
    image: np.ndarray
    source_width: int
    source_height: int
    #: output width / source width
    scale_x: float
    #: output height / source height
    scale_y: float

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


def fit_size(
    width: int,
    height: int,
    max_width: int | None = None,
    max_height: int | None = None,
    *,
    allow_upscale: bool = False,
) -> tuple[int, int]:
    """Largest (width, height) that fits the bounds at the same aspect ratio."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    for bound in (max_width, max_height):
        if bound is not None and bound <= 0:
            raise ValueError("Maximum dimensions must be positive.")
    scales = []
    if max_width is not None:
        scales.append(max_width / width)
    if max_height is not None:
        scales.append(max_height / height)
    scale = min(scales) if scales else 1.0
    if not allow_upscale:
        scale = min(scale, 1.0)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    # Rounding must never push a side past its bound.
    if max_width is not None:
        new_width = min(new_width, max_width)
    if max_height is not None:
        new_height = min(new_height, max_height)
    return new_width, new_height


def _check_rgb(image: np.ndarray) -> None:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an H x W x 3 uint8 RGB image.")


def resize_image(
    image: np.ndarray,
    max_width: int | None = None,
    max_height: int | None = None,
    *,
    allow_upscale: bool = False,
) -> ResizedImage:
    """Resize to fit within the bounds, preserving the aspect ratio."""
    _check_rgb(image)
    height, width = image.shape[:2]
    new_width, new_height = fit_size(
        width, height, max_width, max_height, allow_upscale=allow_upscale
    )
    if (new_width, new_height) == (width, height):
        resized = image
    else:
        # OpenCV is ~7x faster than Pillow's Lanczos here (1080p -> 720p:
        # ~4 ms vs ~27 ms), which matters for playback frames. INTER_AREA
        # gives clean downscales; INTER_LINEAR is used for upscaling.
        shrinking = new_width < width or new_height < height
        resized = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR,
        )
    return ResizedImage(
        image=resized,
        source_width=width,
        source_height=height,
        scale_x=new_width / width,
        scale_y=new_height / height,
    )


def thumbnail(image: np.ndarray, max_size: int = DEFAULT_THUMBNAIL_SIZE) -> ResizedImage:
    """Thumbnail whose longer side is at most ``max_size`` pixels."""
    return resize_image(image, max_size, max_size)


def pixel_sha256(image: np.ndarray) -> str:
    """SHA-256 of an RGB image's size and raw pixel bytes (row-major)."""
    _check_rgb(image)
    height, width = image.shape[:2]
    digest = hashlib.sha256(f"rgb24:{width}x{height}:".encode("ascii"))
    digest.update(np.ascontiguousarray(image).tobytes())
    return digest.hexdigest()


def encode_image(image: np.ndarray, fmt: ImageFormat = "jpeg", quality: int = 90) -> bytes:
    """Encode to PNG (lossless) or JPEG bytes."""
    _check_rgb(image)
    if not 1 <= quality <= 100:
        raise ValueError("quality must be between 1 and 100.")
    buffer = io.BytesIO()
    pil = Image.fromarray(image)
    if fmt == "png":
        pil.save(buffer, format="PNG")
    elif fmt == "jpeg":
        pil.save(buffer, format="JPEG", quality=quality)
    else:
        raise ValueError(f"Unsupported image format: {fmt!r}")
    return buffer.getvalue()


def format_for_path(path: str | Path) -> ImageFormat:
    suffix = Path(path).suffix.lower()
    try:
        return _SUFFIX_FORMATS[suffix]
    except KeyError:
        raise ValueError(f"Use a .png, .jpg or .jpeg file name, not {suffix!r}.") from None


def save_image(image: np.ndarray, path: str | Path, *, quality: int = 90) -> Path:
    """Save as PNG or JPEG, chosen by the file extension. Never overwrites."""
    target = Path(path)
    data = encode_image(image, format_for_path(target), quality)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:  # "x" fails if the file already exists
        handle.write(data)
    return target
