"""Where a 2D model puts a landmark against where the body model's
keypoint of the same name projects: the definition offsets.

A 2D model and MHR mark a hip, a shoulder or a heel at different points
of the body (as 3DSP's annotators differ from COCO's, docs/experiments/
pose-2d.md). The fit cannot reach the 2D model's points by changing the
body's proportions (they are the model's), so it bends and tilts the pose
instead: a trunk pulled to RTMPose's hips (higher) and shoulders (lower)
foreshortens, and the only way to foreshorten is to lean along the
camera's ray, which the image cannot see.

So each landmark's systematic vertical offset is measured once per 2D
model and taken off its landmarks before the fit, which then corrects the
body's pose and placement, not the definitions. Only the vertical part is
used: for an upright person a definition difference along the body shows
in the image as vertical, while a horizontal one would depend on the way
the person faces.

**Measured on** landmarks the body model did not see: the held-out folds
of ``evaluation hybrid-bodies holdout`` (SAM 3D Body prompted without
them), placed by ground contact, against the 2D model's points, as a
share of the box height; the median over people, for landmarks with at
least ``MIN_PEOPLE``. This includes any systematic error of the body
model's own (its shoulders always too high, say): the fit then keeps it,
rather than bending the pose to hide it. The hand-labelled players will
tell which of the two models is right.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backend.vision.pose.landmarks import INDEX, LANDMARKS

FOLDER = Path(__file__).resolve().parent / "offsets"
#: Fewer people than this with a landmark: no offset for it.
MIN_PEOPLE = 20


def path_for(model: str) -> Path:
    return FOLDER / f"{model}.json"


def load(model: str | None) -> np.ndarray | None:
    """The 2D model's offsets ``(26,)`` (2D model minus body model, down
    positive, in box heights; 0 where not measured), or ``None``."""
    if not model:
        return None
    path = path_for(model)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    out = np.zeros(len(LANDMARKS))
    for name, v in data["offsets"].items():
        out[INDEX[name]] = float(v["dv"])
    return out


def measure(samples: dict[str, list[float]], min_people: int = MIN_PEOPLE) -> dict[str, dict]:
    """Per landmark, the median vertical offset of ``samples`` (box heights)
    and its count; landmarks with fewer than ``min_people`` are left out."""
    out = {}
    for name in LANDMARKS:
        v = np.asarray(samples.get(name, []), np.float64)
        if len(v) >= min_people:
            out[name] = {"dv": round(float(np.median(v)), 5), "n": int(len(v))}
    return out


def save(model: str, offsets: dict[str, dict], source: dict) -> Path:
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = path_for(model)
    path.write_text(json.dumps({"model": model, "source": source, "offsets": offsets}, indent=2) + "\n",
                    encoding="utf-8")
    return path


def apply(landmarks: np.ndarray, offsets: np.ndarray | None, box_height: float) -> np.ndarray:
    """``landmarks`` ``(26, 3)`` moved to the body model's definitions."""
    if offsets is None:
        return landmarks
    out = np.asarray(landmarks, np.float64).copy()
    out[:, 1] -= offsets * box_height
    return out
