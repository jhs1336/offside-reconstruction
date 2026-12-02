"""Detections of every frame of SoccerNet GSR clips, cached for tracking.

The trackers are compared on the same detections, and their settings are
chosen by trying many of them, so the detector runs once per frame and its
output is kept (``build``); the trackers then run on the cache in seconds
(``player_tracking_benchmark``).

Each clip becomes ``<cache>/<split>/<clip>.npz`` with, for its first
``frames`` labelled frames:

- the detector's raw output (each query above the keep threshold, before
  duplicate merging, as ``detection_benchmark`` keeps it): frame, box in
  source pixels, class, confidence and every class's score;
- each detection's kit descriptor (``detection.kit``), for the appearance
  cue;
- the camera's motion from each frame to the next (``tracking.gmc``,
  estimated with the corners on detected people masked out), so that
  BoT-SORT's motion compensation needs no image either;
- the annotations: frame, box, track ID, class and team.

A clip already in the cache is skipped, so an interrupted run picks up
where it stopped. ``<clip>.json`` beside it records the detector and the
clip's match.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..detection.classes import DETECTION_CLASSES, PERSON_CLASSES
from .soccernet_gsr import DEFAULT_GSR, GsrSplit, read_sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE = REPO_ROOT / "data" / "reports" / "player-tracking-cache"
#: People at least this confident are masked out of the motion estimate.
GMC_MASK_CONFIDENCE = 0.3
#: GSR team names to codes in the cache (-1: no team).
TEAMS = {"left": 0, "right": 1}


@dataclass
class CachedClip:
    """One clip's cached detections and annotations (see the module doc)."""

    name: str
    match: str
    fps: float
    frames: np.ndarray  # (F,) frame numbers, 0-based within the clip
    det_frame: np.ndarray  # (N,) position in ``frames``
    det_box: np.ndarray  # (N, 4) x_min, y_min, x_max, y_max
    det_class: np.ndarray  # (N,) index into DETECTION_CLASSES
    det_confidence: np.ndarray  # (N,)
    det_scores: np.ndarray  # (N, len(DETECTION_CLASSES)); 0 where the model has no such class
    det_kit: np.ndarray  # (N, D)
    det_kit_valid: np.ndarray  # (N,)
    gmc: np.ndarray  # (F, 2, 3) previous frame to this one; identity for the first
    gmc_ok: np.ndarray  # (F,)
    gt_frame: np.ndarray  # (M,) position in ``frames``
    gt_box: np.ndarray  # (M, 4)
    gt_track: np.ndarray  # (M,)
    gt_class: np.ndarray  # (M,) index into DETECTION_CLASSES
    gt_team: np.ndarray  # (M,) TEAMS code, -1 for none

    @classmethod
    def load(cls, path: Path) -> CachedClip:
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        with np.load(path) as data:
            arrays = {key: data[key] for key in data.files}
        return cls(name=meta["clip"], match=meta["match"], fps=float(meta["fps"]), **arrays)

    def save(self, path: Path, meta: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: v for k, v in self.__dict__.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(path, **arrays)
        path.with_suffix(".json").write_text(json.dumps({**meta, "clip": self.name, "match": self.match,
                                                         "fps": self.fps}, indent=2), encoding="utf-8")


def load_split(cache: Path, split: str, clips: list[str] | None = None) -> list[CachedClip]:
    folder = cache / split
    paths = sorted(p for p in folder.glob("*.npz") if not p.name.endswith(".emb.npz"))
    if clips is not None:
        paths = [p for p in paths if p.stem in clips]
    return [CachedClip.load(p) for p in paths]


def build_clip(detector, folder: Path, frames: int | None, kit_describe, gmc_factory) -> tuple[CachedClip, float]:
    from .detection_benchmark import _read_rgb

    info = json.loads((folder / "Labels-GameState.json").read_text(encoding="utf-8")).get("info", {})
    sequence = read_sequence(folder)[:frames]
    gmc = gmc_factory()
    det: dict[str, list] = {k: [] for k in ("frame", "box", "class", "confidence", "scores", "kit", "kit_valid")}
    gt: dict[str, list] = {k: [] for k in ("frame", "box", "track", "class", "team")}
    motions, motion_ok = [], []
    start = time.perf_counter()
    for position, frame in enumerate(sequence):
        rgb = _read_rgb(frame.path)
        result = detector.detect(rgb)
        boxes = [d.box.as_list() for d in result.detections]
        kits, valid = kit_describe(rgb, boxes) if boxes else (np.zeros((0, 32), np.float32), np.zeros(0, bool))
        for d, kit, ok in zip(result.detections, kits, valid):
            det["frame"].append(position)
            det["box"].append(d.box.as_list())
            det["class"].append(DETECTION_CLASSES.index(d.class_name))
            det["confidence"].append(d.confidence)
            scores = d.class_scores or {d.class_name: d.confidence}
            det["scores"].append([scores.get(c, 0.0) for c in DETECTION_CLASSES])
            det["kit"].append(kit)
            det["kit_valid"].append(bool(ok))
        people = [d.box.as_list() for d in result.detections
                  if d.class_name in PERSON_CLASSES and d.confidence >= GMC_MASK_CONFIDENCE]
        motion = gmc.apply(rgb, people)
        motions.append(motion.affine)
        motion_ok.append(motion.ok)
        for b in frame.boxes:
            gt["frame"].append(position)
            gt["box"].append(b.as_list())
            gt["track"].append(-1 if b.track_id is None else int(b.track_id))
            gt["class"].append(DETECTION_CLASSES.index(b.class_name))
            gt["team"].append(TEAMS.get(b.team or "", -1))
    seconds = time.perf_counter() - start
    clip = CachedClip(
        name=folder.name, match=str(info.get("game_id", folder.name)), fps=float(info.get("frame_rate", 25)),
        frames=np.array([f.index for f in sequence], np.int32),
        det_frame=np.array(det["frame"], np.int32),
        det_box=np.array(det["box"], np.float32).reshape(-1, 4),
        det_class=np.array(det["class"], np.int8),
        det_confidence=np.array(det["confidence"], np.float32),
        det_scores=np.array(det["scores"], np.float32).reshape(-1, len(DETECTION_CLASSES)),
        det_kit=np.array(det["kit"], np.float16).reshape(len(det["kit"]), -1),
        det_kit_valid=np.array(det["kit_valid"], bool),
        gmc=np.array(motions, np.float64).reshape(-1, 2, 3),
        gmc_ok=np.array(motion_ok, bool),
        gt_frame=np.array(gt["frame"], np.int32),
        gt_box=np.array(gt["box"], np.float32).reshape(-1, 4),
        gt_track=np.array(gt["track"], np.int32),
        gt_class=np.array(gt["class"], np.int8),
        gt_team=np.array(gt["team"], np.int8),
    )
    return clip, seconds


def embeddings_path(cache: Path, split: str, clip: str) -> Path:
    return cache / split / f"{clip}.emb.npz"


def load_embeddings(cache: Path, split: str, clip: str) -> np.ndarray | None:
    """``(N, D)`` appearance embedding of every cached detection row (zeros
    for the ball), or ``None`` if not built."""
    path = embeddings_path(cache, split, clip)
    if not path.is_file():
        return None
    with np.load(path) as data:
        return data["emb"].astype(np.float32)


def build_embeddings(split: str, clips: list[str] | None, cache: Path = DEFAULT_CACHE, data: Path = DEFAULT_GSR,
                     device: str | None = None) -> list[Path]:
    """The appearance features (``tracking.appearance``, raw DINOv2) of
    every cached person detection, beside each clip's cache. A clip
    already done is skipped."""
    from ..tracking.appearance import AppearanceSettings, Embedder, crop_people
    from .detection_benchmark import _read_rgb

    embedder = Embedder(AppearanceSettings(device=device))
    person = np.array([c in PERSON_CLASSES for c in DETECTION_CLASSES])
    written = []
    cached = load_split(cache, split, clips)
    for k, clip in enumerate(cached):
        path = embeddings_path(cache, split, clip.name)
        if path.is_file():
            written.append(path)
            continue
        folder = data / split / clip.name
        sequence = read_sequence(folder)
        start = time.perf_counter()
        out = np.zeros((len(clip.det_box), 768), np.float16)
        rows = np.searchsorted(clip.det_frame, np.arange(len(clip.frames) + 1))
        for position in range(len(clip.frames)):
            r = np.arange(rows[position], rows[position + 1])
            r = r[person[clip.det_class[r]]]
            if not len(r):
                continue
            image = _read_rgb(sequence[position].path)
            out[r] = embedder.features(crop_people(image, clip.det_box[r], embedder.settings.margin))
        np.savez_compressed(path, emb=out)
        written.append(path)
        seconds = time.perf_counter() - start
        print(f"  {k + 1}/{len(cached)} {clip.name}: {seconds / max(len(clip.frames), 1) * 1000:.0f} ms/frame",
              file=sys.stderr, flush=True)
    return written


def held_out_clips() -> list[str]:
    """The ``valid`` clips the preferred role detector was not trained on."""
    from ..detection.detector import role_checkpoint

    checkpoint = role_checkpoint()
    if checkpoint is None:
        return []
    record = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    return list(record.get("held_out_clips") or [])


def build(split: str, clips: list[str] | None, frames: int | None, cache: Path = DEFAULT_CACHE,
          data: Path = DEFAULT_GSR, device: str | None = None) -> list[Path]:
    from ..detection import RFDetrDetector, RFDetrSettings, default_settings
    from ..detection.kit import describe
    from ..tracking.gmc import SparseFlowGmc

    base = default_settings(device)
    # Raw network output: duplicates are merged when the cache is read, as
    # the app merges them.
    settings = RFDetrSettings(detection=base.detection, thresholds=base.thresholds, trained_on=base.trained_on,
                              device=device, masks=False, duplicate_iou=None, kit_check=None)
    detector = RFDetrDetector(settings)
    folders = GsrSplit(data, split).sequences()
    if clips is not None:
        folders = [f for f in folders if f.name in clips]
    written = []
    for k, folder in enumerate(folders):
        path = cache / split / f"{folder.name}.npz"
        if path.is_file() and path.with_suffix(".json").is_file():
            written.append(path)
            continue
        clip, seconds = build_clip(detector, folder, frames, describe, SparseFlowGmc)
        clip.save(path, {"split": split, "frames_requested": frames,
                         "detector": detector.info().model_dump(mode="json"), "seconds": round(seconds, 1)})
        written.append(path)
        print(f"  {k + 1}/{len(folders)} {folder.name}: {len(clip.frames)} frames, "
              f"{seconds / max(len(clip.frames), 1) * 1000:.0f} ms/frame", file=sys.stderr, flush=True)
    return written
