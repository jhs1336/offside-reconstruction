"""Track the people through part of a video.

    python -m backend.vision.tracking VIDEO [--start S] [--seconds S] [--tracker botsort|bytetrack]
        [--out FILE] [--draw DIR] [--device D]

Detects the people in every frame from ``--start`` for ``--seconds`` with
the app's detector, tracks them and writes the result (every observation's
track ID, timestamp and detection) as JSON, by default beside the video.
``--draw`` also writes each frame with its tracks drawn on.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.vision.tracking", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--start", type=float, default=0.0, help="Seconds from the start of the video.")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--tracker", choices=["botsort", "bytetrack"], default="botsort")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--draw", type=Path, help="Folder for the frames with tracks drawn on.")
    parser.add_argument("--device")
    args = parser.parse_args(argv)

    from backend.vision.calibration.camera_tracking.source import ReaderFrames
    from backend.vision.detection import RFDetrDetector, default_settings
    from backend.vision.video import FrameReader, probe_video

    from .overlay import draw
    from .pipeline import source_frames, track_frames
    from .trackers import settings_for

    probe = probe_video(args.video)
    source = ReaderFrames(FrameReader(probe))
    first = source.index.position_of(source.index.frame_at_time(args.start))
    fps = source.frame_rate or 25.0
    last = min(len(source) - 1, first + int(round(args.seconds * fps)) - 1)
    detector = RFDetrDetector(replace(default_settings(args.device), masks=False, closer=None))

    def progress(done: int, total: int) -> None:
        if done % 25 == 0 or done == total:
            print(f"  {done}/{total} frames", file=sys.stderr, flush=True)

    result = track_frames(source_frames(source, first, last), detector, settings_for(args.tracker), fps,
                          total=last - first + 1, progress=progress)
    out = args.out or args.video.with_suffix(f".{args.tracker}.tracks.json")
    out.write_text(result.model_dump_json(indent=1), encoding="utf-8")
    print(f"{len(result.frames)} frames, {len(result.tracks)} tracks, {len(result.observations)} observations, "
          f"{result.elapsed_s:.0f} s -> {out}")
    for warning in result.warnings:
        print(f"  warning: {warning}")
    if args.draw is not None:
        args.draw.mkdir(parents=True, exist_ok=True)
        for frame in result.frames:
            bgr = cv2.cvtColor(source.image(frame.frame_index), cv2.COLOR_RGB2BGR)
            ok, png = cv2.imencode(".png", draw(bgr, result.at(frame.frame_index)))
            if ok:
                (args.draw / f"{frame.frame_index:06d}.png").write_bytes(np.asarray(png).tobytes())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
