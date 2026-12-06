"""What a reconstruction over time is judged on, without 3D truth.

**In the image** (against the 2D model, as approach C's held-out test):
each frame's landmarks projected through that frame's camera, against 2D
landmarks the method was not given (``hidden``) and those it was, as
shares of the box height.

**Stability** (no reference needed; lower is steadier, but real motion is
not zero, so it is read beside the image errors):

- ``root_accel``: the pelvis's acceleration in the world (m/s²);
- ``pose_accel``: the other common landmarks' acceleration relative to the
  pelvis (m/s²): the pose's jitter, without the body's travel;
- ``bone_cv``: each bone's length over the frames, its spread over its
  mean (a rigid body: 0);
- ``stature_sd``: the height's spread over the frames (m);
- ``skate``: an ankle's horizontal speed between two frames where it is
  within ``ANKLE_CONTACT_M`` of the pitch in both, by the method's own
  reconstruction (m/s; ``contact_share``: how often). The tracked ground
  positions' planted flags are not used: on these incidents both feet are
  "planted" in 57% of frames while the ground position moves at a median
  3.7 m/s;
- ``image_accel``: the projected landmarks' acceleration in the image, in
  the sequence's median box heights per s², beside the 2D model's own
  (``reference_image_accel``).

**Geometry**: the lowest point's height where the person is not known to
be airborne (``lowest``; 0 is on the pitch), and the feet's horizontal
centre (the ankles' middle) from the tracked ground position (``ground``).
"""

from __future__ import annotations

import numpy as np

from backend.vision.pose.landmarks import INDEX

from ..scoring import project
from .sequence import (
    BONES,
    COMMON,
    BodySequence,
    PersonSequence,
    acceleration,
    first_differences,
)

_PELVIS = INDEX["pelvis"]
_ANKLES = (INDEX["left_ankle"], INDEX["right_ankle"])
_LIMBS = tuple(j for j in COMMON if j != _PELVIS)
#: An ankle this low (m) is taken to be on the ground (standing, it is
#: about 8 cm up): foot sliding is measured there.
ANKLE_CONTACT_M = 0.13


def projected(body: BodySequence, seq: PersonSequence) -> np.ndarray:
    """``(T, 26, 2)`` frame pixels."""
    out = np.full((len(seq.frames), body.keypoints.shape[1], 2), np.nan)
    for t, f in enumerate(seq.frames):
        k = body.keypoints[t]
        ok = np.isfinite(k).all(1)
        if ok.any():
            out[t, ok] = project(f.camera, k[ok])
    return out


def image_errors(body: BodySequence, seq: PersonSequence, which: np.ndarray, landmarks: np.ndarray,
                 pixels: np.ndarray | None = None) -> np.ndarray:
    """``(T, 26)`` errors (box heights) where ``which``, else NaN."""
    pix = projected(body, seq) if pixels is None else pixels
    h = np.array([max(f.box_height, 1.0) for f in seq.frames])[:, None]
    d = np.linalg.norm(pix - landmarks[..., :2], axis=-1) / h
    return np.where(which & np.isfinite(d), d, np.nan)


def _norms(x: np.ndarray) -> np.ndarray:
    v = np.linalg.norm(x, axis=-1).ravel()
    return v[np.isfinite(v)]


def stability(body: BodySequence, seq: PersonSequence, pixels: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Raw values per metric (see the module docstring), to be pooled."""
    times = seq.times
    kp = body.keypoints
    root = kp[:, _PELVIS]
    out: dict[str, np.ndarray] = {}
    out["root_accel"] = _norms(acceleration(root, times))
    rel = kp[:, list(_LIMBS)] - root[:, None]
    out["pose_accel"] = _norms(acceleration(rel, times))
    lengths = np.stack([np.linalg.norm(kp[:, a] - kp[:, b], axis=-1) for a, b in BONES], 1)
    with np.errstate(invalid="ignore"):
        cv = np.nanstd(lengths, 0) / np.nanmean(lengths, 0)
    out["bone_cv"] = cv[np.isfinite(cv)]
    st = body.stature_m[np.isfinite(body.stature_m)]
    out["stature_sd"] = np.array([float(np.std(st))]) if len(st) > 1 else np.zeros(0)
    skate, contacts, pairs = [], 0, 0
    for i0, i1, dt in first_differences(times):
        for j in _ANKLES:
            a, b = kp[i0, j], kp[i1, j]
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                continue
            pairs += 1
            if max(a[1], b[1]) <= ANKLE_CONTACT_M:
                contacts += 1
                skate.append(float(np.linalg.norm(b[[0, 2]] - a[[0, 2]]) / dt))
    out["skate"] = np.array(skate)
    out["contact_share"] = np.array([contacts / pairs]) if pairs else np.zeros(0)
    pix = projected(body, seq) if pixels is None else pixels
    h = float(np.median([max(f.box_height, 1.0) for f in seq.frames]))
    norm = pix[:, list(COMMON)] / h
    out["image_accel"] = _norms(acceleration(norm, times))
    airborne = np.isfinite(seq.airborne())
    low = body.lowest_m[~airborne]
    out["lowest"] = low[np.isfinite(low)]
    ground = []
    for t, f in enumerate(seq.frames):
        if f.ground is not None:
            c = kp[t, list(_ANKLES)][:, [0, 2]].mean(0)
            ground.append(float(np.hypot(*(c - np.asarray(f.ground.pitch_m)))))
    out["ground"] = np.array([g for g in ground if np.isfinite(g)])
    return out


def reference_image_accel(seq: PersonSequence, min_confidence: float = 0.5) -> np.ndarray:
    """The 2D model's own landmarks' acceleration (box heights per s²),
    where confident in all three frames: the jitter of the evidence."""
    lm = seq.landmarks()
    pts = np.where((lm[..., 2:] >= min_confidence), lm[..., :2], np.nan)[:, list(COMMON)]
    h = float(np.median([max(f.box_height, 1.0) for f in seq.frames]))
    return _norms(acceleration(pts / h, seq.times))
