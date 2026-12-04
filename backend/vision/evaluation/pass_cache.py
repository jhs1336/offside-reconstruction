"""The people's keypoints in every cached GSR frame, for pass detection.

Pass detection's second signal (``passes.interaction``) is where the
players' feet and heads are when the ball's path breaks. The app has them
from the pose network on the people it detected; here the same is done on
the player-tracking cache's detections (``tracking_cache``; duplicates
merged and only people kept, as ``player_tracking_benchmark.prepare``),
never on the annotated boxes, so that missed and misplaced people count.

Each clip becomes ``<cache>/<split>/<clip>.npz``:

- ``frame`` (N,): position in the clip; ``box`` (N, 4); ``score`` (N,);
- ``pose`` (N, 52, 3): ``u, v, confidence`` of every keypoint
  (``ground_positions.skeleton``), in source pixels.

Rows are in the order ``prepare`` gives each frame's people, so row ``i``
of frame ``f`` is ``prepare(clip).boxes[f][i]``. A clip already there is
skipped.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from .soccernet_gsr import DEFAULT_GSR
from .tracking_cache import DEFAULT_CACHE, load_split

REPO_ROOT = Path(__file__).resolve().parents[3]
POSE_CACHE = REPO_ROOT / "data" / "reports" / "passes" / "pose-cache"


def pose_path(cache: Path, split: str, clip: str) -> Path:
    return cache / split / f"{clip}.npz"


def load_poses(cache: Path, split: str, clip: str) -> dict[str, np.ndarray] | None:
    path = pose_path(cache, split, clip)
    if not path.is_file():
        return None
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def build_poses(split: str, clips: list[str] | None = None, tracking_cache: Path = DEFAULT_CACHE,
                cache: Path = POSE_CACHE, data: Path = DEFAULT_GSR, device: str | None = None) -> list[Path]:
    from ..ground_positions.pose import PoseEstimator, PoseSettings
    from .ball_benchmark import read_rgb
    from .player_tracking_benchmark import prepare

    estimator = PoseEstimator(PoseSettings(device=device))
    written = []
    cached = load_split(tracking_cache, split, clips)
    for n, clip in enumerate(cached):
        path = pose_path(cache, split, clip.name)
        if path.is_file():
            written.append(path)
            continue
        start = time.perf_counter()
        prepared = prepare(clip)
        images = data / split / clip.name / "img1"
        frames, boxes, scores, poses = [], [], [], []
        for f, (b, s) in enumerate(zip(prepared.boxes, prepared.scores)):
            if len(b):
                rgb = read_rgb(images / f"{int(clip.frames[f]) + 1:06d}.jpg")
                poses.append(estimator.estimate(rgb, b).astype(np.float32))
                frames.extend([f] * len(b))
                boxes.append(b.astype(np.float32))
                scores.append(s.astype(np.float32))
            if (f + 1) % 100 == 0:
                print(f"\r{clip.name} {f + 1}/{len(prepared.boxes)}", end="", file=sys.stderr, flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, frame=np.array(frames, np.int32),
                            box=np.concatenate(boxes) if boxes else np.zeros((0, 4), np.float32),
                            score=np.concatenate(scores) if scores else np.zeros(0, np.float32),
                            pose=np.concatenate(poses) if poses else np.zeros((0, 52, 3), np.float32))
        seconds = time.perf_counter() - start
        path.with_suffix(".json").write_bytes(json.dumps(
            {"clip": clip.name, "split": split, "pose_model": estimator.info.model_dump(mode="json"),
             "seconds": round(seconds, 1)}).encode("utf-8"))
        written.append(path)
        print(f"\r  {n + 1}/{len(cached)} {clip.name}: {seconds / max(len(clip.frames), 1) * 1000:.0f} ms/frame",
              file=sys.stderr, flush=True)
    return written


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--clips", default=None, help="Comma-separated clip names (default: every cached clip).")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    build_poses(args.split, args.clips.split(",") if args.clips else None, device=args.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
