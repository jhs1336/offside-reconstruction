"""Keep only the pitch lines of chosen colours, for the line detectors.

On a ground with several sports' lines painted on it, the soccer lines are
often one colour (yellow, blue) and the others another; or the soccer lines
are white and other sports' lines are coloured. Both detectors look for
white lines (the classical one for thin stripes brighter than the grass in
every channel, the network as it saw them in broadcast footage), so the
frame is redrawn before they see it:

- *Marks* are pixels that stand out from the grass around them: their CIELAB
  distance (ΔE) from the local background, a median over a window several
  times wider than a line, is above ``MARK_DELTA_E``. Lines, players, kits
  and shadows are marks; the grass is not.
- A mark within ``tolerance`` ΔE of one of the chosen colours, in a piece
  shaped like a stretch of line (long and thin: ``elongated``), is painted
  white, so the detectors see it as a line whatever its colour.
- Every other mark is painted with the background, so a line of another
  colour (or a player) is no longer there to be detected.
- Pixels that are not marks are left alone.

The filter is off unless a user chooses colours (per video, since the
ground is the same throughout), and it changes nothing else: other
detectors (players, ball, pose) see the frame as recorded.
"""

from __future__ import annotations

import hashlib
import re
from typing import Annotated

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

#: A pixel standing out from its background by more than this ΔE is a mark.
MARK_DELTA_E = 12.0
#: Background window, as a share of the frame width (odd, at least 15 px).
BACKGROUND_FRACTION = 0.02
#: Default tolerance around each chosen colour (ΔE).
DEFAULT_TOLERANCE = 25.0
#: A matching piece is kept as a line when it is this many times longer than
#: wide, and at least this share of the frame width long.
MIN_ELONGATION = 4.0
MIN_LENGTH_FRACTION = 0.008
MAX_COLOURS = 4
#: Sampling: look this far (px) round the clicked pixel for the mark that
#: stands out most, and average the pixels within ``SAMPLE_SPREAD`` ΔE of it.
SAMPLE_RADIUS = 6
SAMPLE_SPREAD = 12.0
_HEX = re.compile(r"^#[0-9a-f]{6}$")


class LineColourFilter(BaseModel):
    """The colours of the lines to keep, as ``#rrggbb``, and how far (ΔE)
    a pixel may be from one of them and still count."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    colours: Annotated[tuple[str, ...], Field(min_length=1, max_length=MAX_COLOURS)]
    tolerance: Annotated[float, Field(ge=5.0, le=80.0)] = DEFAULT_TOLERANCE

    @field_validator("colours", mode="before")
    @classmethod
    def _lower(cls, value):
        if isinstance(value, (list, tuple)):
            return tuple(str(v).strip().lower() for v in value)
        return value

    @field_validator("colours")
    @classmethod
    def _hex(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for colour in value:
            if not _HEX.fullmatch(colour):
                raise ValueError(f"Colour {colour!r} is not #rrggbb.")
        return value

    def fingerprint(self) -> str:
        """Short, stable ID of the filter, for caches."""
        text = ",".join(self.colours) + f"|{self.tolerance:.2f}"
        return hashlib.sha1(text.encode()).hexdigest()[:12]


def _lab(bgr: np.ndarray) -> np.ndarray:
    """CIELAB in its real units (L 0..100, a and b about -128..127)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def hex_to_bgr(colour: str) -> tuple[int, int, int]:
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return b, g, r


def bgr_to_hex(bgr: np.ndarray | tuple[float, float, float]) -> str:
    b, g, r = (int(np.clip(round(float(c)), 0, 255)) for c in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


def _window(width: int) -> int:
    return max(15, int(round(BACKGROUND_FRACTION * width)) | 1)


def background(bgr: np.ndarray) -> np.ndarray:
    """The local background: a median wider than any line, computed at half
    size for speed."""
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    blurred = cv2.medianBlur(small, max(3, (_window(w) // 2) | 1))
    return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)


def masks(bgr: np.ndarray, f: LineColourFilter) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The background, the marks, and the marks that match a chosen colour."""
    bg = background(bgr)
    lab, lab_bg = _lab(bgr), _lab(bg)
    marks = np.linalg.norm(lab - lab_bg, axis=2) > MARK_DELTA_E
    targets = _lab(np.array([[hex_to_bgr(c) for c in f.colours]], dtype=np.uint8))[0]
    nearest = np.full(marks.shape, np.inf, dtype=np.float32)
    for target in targets:
        np.minimum(nearest, np.linalg.norm(lab - target, axis=2), out=nearest)
    return bg, marks, elongated(marks & (nearest <= f.tolerance))


def elongated(mask: np.ndarray) -> np.ndarray:
    """The parts of ``mask`` shaped like a stretch of line: connected
    pieces at least ``MIN_ELONGATION`` times longer than wide (from their
    second moments) and ``MIN_LENGTH_FRACTION`` of the frame width long.
    Player outlines, shadows and kit details that happen to match a colour
    are blobs or rings, so they go."""
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return mask
    flat = labels.ravel()
    on = flat > 0
    ids = flat[on]
    ys, xs = np.divmod(np.flatnonzero(on), mask.shape[1])
    xs, ys = xs.astype(np.float64), ys.astype(np.float64)
    n = np.bincount(ids, minlength=count).astype(np.float64)
    n[0] = 1.0
    mx, my = np.bincount(ids, xs, count) / n, np.bincount(ids, ys, count) / n
    sxx = np.bincount(ids, xs * xs, count) / n - mx**2
    syy = np.bincount(ids, ys * ys, count) / n - my**2
    sxy = np.bincount(ids, xs * ys, count) / n - mx * my
    half_trace, det = (sxx + syy) / 2, sxx * syy - sxy**2
    root = np.sqrt(np.maximum(half_trace**2 - det, 0.0))
    major, minor = half_trace + root, np.maximum(half_trace - root, 1.0 / 12.0)
    # A uniform stripe of length L has variance L^2 / 12 along it.
    length = np.sqrt(12.0 * np.maximum(major, 0.0))
    good = (np.sqrt(major / minor) >= MIN_ELONGATION) & (length >= MIN_LENGTH_FRACTION * mask.shape[1])
    good[0] = False
    return good[labels]


def apply_line_colours(bgr: np.ndarray, f: LineColourFilter | None) -> np.ndarray:
    """The frame as the line detectors should see it (see the module docs);
    the frame itself when ``f`` is ``None``."""
    if f is None:
        return bgr
    bg, marks, keep = masks(bgr, f)
    out = bgr.copy()
    out[marks & ~keep] = bg[marks & ~keep]
    out[keep] = 255
    return out


class SampledColour(BaseModel):
    model_config = ConfigDict(frozen=True)

    colour: str
    #: How far (ΔE) it stands out from the grass round it. Below
    #: ``MARK_DELTA_E`` the click was probably not on a line.
    contrast: float
    #: The pixel the colour was taken from (it may be a few px from the click).
    u: int
    v: int


def sample_line_colour(bgr: np.ndarray, u: float, v: float, radius: int = SAMPLE_RADIUS) -> SampledColour:
    """The colour of the line at or next to ``(u, v)``: the pixel within
    ``radius`` that stands out most from its background, averaged with its
    like neighbours, so a click a pixel or two off a thin line still finds
    it."""
    h, w = bgr.shape[:2]
    cu, cv = int(np.clip(round(u), 0, w - 1)), int(np.clip(round(v), 0, h - 1))
    half = _window(w) + radius
    x0, x1, y0, y1 = max(0, cu - half), min(w, cu + half + 1), max(0, cv - half), min(h, cv + half + 1)
    crop = bgr[y0:y1, x0:x1]
    k = max(3, min(_window(w), (min(crop.shape[:2]) - 1) | 1))
    bg = cv2.medianBlur(crop, k)
    lab, lab_bg = _lab(crop), _lab(bg)
    contrast = np.linalg.norm(lab - lab_bg, axis=2)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    near = (xx - cu) ** 2 + (yy - cv) ** 2 <= radius**2
    pick = np.unravel_index(int(np.argmax(np.where(near, contrast, -1))), contrast.shape)
    alike = near & (np.linalg.norm(lab - lab[pick], axis=2) <= SAMPLE_SPREAD)
    mean_bgr = crop[alike].astype(np.float64).mean(axis=0)
    return SampledColour(colour=bgr_to_hex(mean_bgr), contrast=float(contrast[pick]),
                         u=int(pick[1] + x0), v=int(pick[0] + y0))
