"""Bone proportions measured for a 2D model's keypoint definitions.

Approach B fits the points a 2D model marks, not anatomical joints. Where
a model puts a hip, a shoulder or a heel decides how long its bones are,
and a fit whose proportions do not match tilts bones in depth to make up
the difference (``docs/experiments/body-geometric.md``). So each 2D
model gets its own proportions, measured on real footage
(``evaluation geometric proportions``):

- windows of tracked players are fitted with the proportion priors made
  weak, so the frames, not the template, decide the bone lengths (the
  stature prior stays: it sets the scale);
- a bone group's length counts in a window only where its bones were seen
  (both ends usable) in enough of its frames;
- per track the median of its windows, then the median over tracks, as a
  share of the fitted stature.

Only the groups the measurement is shown to recover, and the arms (an
upper bound), are stored (``STORED``); the others keep the template's
shares. The result is
stored beside this module as ``proportions/<model>.json`` and used by
default when that model gave the incident frame's landmarks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .skeleton import BONES, GROUPS

FOLDER = Path(__file__).resolve().parent / "proportions"
#: A group counts in a window when its bones were seen in this many frames.
MIN_SEEN_FRAMES = 3
#: Tracks needed for a group's share to be stored (else the template's).
MIN_TRACKS = 5
#: The groups whose shares the measurement recovers: on synthetic running
#: sequences of known (non-template) proportions it found these within 5%
#: at 2D noise of both 2% and 4% of the box height. Shorter or faster
#: bones came out too long (noise lengthens what it blurs): the eyes and
#: ears by 24-106%, the heel by 78-130%, the ankle to the toes by 11-14%,
#: and at 4% the upper arm by 11% and the forearm by 19%. Those keep the
#: template's shares.
RELIABLE: tuple[str, ...] = ("torso", "hip_half", "shoulder_half", "neck_nose", "thigh", "shank")
#: Stored: those, and the arms. Noise only lengthens the arms (by 2-19% in
#: the synthetic check), so their measurement is an upper bound: for
#: RTMPose-l it is 22% below the template, which cannot then be right.
#: Held out clip by clip, adding them let the fit move the lengths least
#: from their priors and halved the trunk's lean towards the camera, at
#: the same reprojection (docs/experiments/body-geometric.md).
STORED: tuple[str, ...] = RELIABLE + ("upper_arm", "forearm")


@dataclass(frozen=True)
class WindowLengths:
    """One fitted window: its track, the fitted stature and group lengths,
    and which groups were seen enough to count."""

    clip: str
    track: str
    stature_m: float
    lengths_m: np.ndarray
    seen: np.ndarray


def seen_groups(landmarks: list[np.ndarray | None], min_confidence: float) -> np.ndarray:
    """Per group: in how many frames some bone of it had both ends usable."""
    counts = np.zeros(len(GROUPS), int)
    for lm in landmarks:
        if lm is None:
            continue
        ok = np.isfinite(lm[:, 0]) & (lm[:, 2] >= min_confidence)
        hit = np.zeros(len(GROUPS), bool)
        for b in BONES:
            i, j = b.ij
            if ok[i] and ok[j]:
                hit[GROUPS.index(b.group)] = True
        counts += hit
    return counts


def shares(windows: list[WindowLengths]) -> tuple[dict[str, float], dict[str, int]]:
    """Each group's share of the stature (median over tracks of each
    track's median window), and how many tracks gave it; groups with
    fewer than ``MIN_TRACKS`` tracks are left out."""
    by_track: dict[str, list[WindowLengths]] = {}
    for w in windows:
        by_track.setdefault(f"{w.clip}/{w.track}", []).append(w)
    out, counts = {}, {}
    for k, g in enumerate(GROUPS):
        per_track = []
        for ws in by_track.values():
            vals = [w.lengths_m[k] / w.stature_m for w in ws if w.seen[k]]
            if vals:
                per_track.append(float(np.median(vals)))
        counts[g] = len(per_track)
        if len(per_track) >= MIN_TRACKS:
            out[g] = float(np.median(per_track))
    return out, counts


def bootstrap(windows: list[WindowLengths], rounds: int = 200, seed: int = 0) -> dict[str, tuple[float, float]]:
    """95% intervals of each group's share, resampling tracks."""
    tracks = sorted({f"{w.clip}/{w.track}" for w in windows})
    by_track = {t: [w for w in windows if f"{w.clip}/{w.track}" == t] for t in tracks}
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {g: [] for g in GROUPS}
    for _ in range(rounds):
        pick = rng.choice(len(tracks), len(tracks), replace=True)
        sample = []
        for n, i in enumerate(pick):
            sample += [WindowLengths(w.clip, f"{w.track}#{n}", w.stature_m, w.lengths_m, w.seen)
                       for w in by_track[tracks[i]]]
        s, _ = shares(sample)
        for g, v in s.items():
            draws[g].append(v)
    return {g: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for g, v in draws.items() if v}


def path_for(model: str, folder: Path = FOLDER) -> Path:
    return folder / f"{model}.json"


def save(model: str, groups: dict[str, float], info: dict, folder: Path = FOLDER) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = path_for(model, folder)
    path.write_bytes((json.dumps({"model": model, "groups": groups, **info}, indent=2) + "\n").encode("utf-8"))
    return path


def load(model: str | None, folder: Path = FOLDER) -> dict[str, float] | None:
    """The stored proportions of a 2D model, or ``None`` (the template)."""
    if not model:
        return None
    path = path_for(model, folder)
    if not path.exists():
        return None
    return {g: float(v) for g, v in json.loads(path.read_text(encoding="utf-8"))["groups"].items() if g in GROUPS}
