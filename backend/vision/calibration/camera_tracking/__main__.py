"""Command line: follow the camera through the shot around a frame of a video.

    uv run python -m backend.vision.calibration.camera_tracking VIDEO (--frame N | --time S)
        [--before S] [--after S] [--interval S] [--saved CALIBRATION_JSON] [--all-shots]
        [--out DIR] [--render] [--sheet N] [--checkpoint FILE] [--device D]

Writes ``<video>.track.json`` (the :class:`~.models.CameraTrack`; with
``--all-shots``, a list with one per shot) into ``--out`` (default: the
current folder), and prints a summary. ``--render`` also writes the frames
with the pitch drawn through each one's camera as ``<video>.track.mp4``,
and ``--sheet N`` every ``N``-th frame of it as a contact sheet
(``<video>.track.png``). ``--saved`` uses an incident's saved
``calibration.json`` for the frame instead of calibrating it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def _saved(path: Path):
    from backend.api.calibration_models import CalibrationRecord

    from .keyframes import keyframe_from_mapping

    record = CalibrationRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))
    return keyframe_from_mapping(record.homography_pitch_to_image, record.lens_k, record.frame.width,
                                 record.frame.height, record.dimensions, record.camera,
                                 lens_measured=record.method == "automatic")


def _summary(track) -> None:
    shot = track.shot
    print(f"shot {shot.first_frame}-{shot.last_frame}: {track.status}" if shot else track.status)
    if track.status == "ok":
        m = track.movement
        x, y, z = track.position_m
        sx, sy, sz = track.position_sigma_m
        print(f"  camera at x {x:.1f}±{sx:.1f} m, height {y:.1f}±{sy:.1f} m, z {z:.1f}±{sz:.1f} m")
        print(f"  {m.label}: pan {m.pan_range_deg:.1f}°, tilt {m.tilt_range_deg:.1f}°, zoom ×{m.zoom_ratio:.2f} "
              f"(fov {m.fov_range_deg[0]:.1f}-{m.fov_range_deg[1]:.1f}°), up to {m.max_pan_rate_deg_s:.1f}°/s; "
              f"moving on {100 * m.moving_share:.0f}% of frames {m.kinds}")
        counts = {}
        for f in track.frames:
            counts[f.source] = counts.get(f.source, 0) + 1
        print(f"  frames: {counts}")
    for k in track.keyframes:
        miss = "" if k.disagreement_px is None else f", misses by {k.disagreement_px:.1f}px"
        print(f"  keyframe {k.index} ({k.reason}): {k.status}, {k.confidence}{miss}")
    for w in track.warnings:
        print(f"  - {w}")
    print(f"  timings {track.timings_ms}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.vision.calibration.camera_tracking")
    parser.add_argument("video", type=Path)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--frame", type=int, help="Video frame index (presentation order, from 0).")
    where.add_argument("--time", type=float, help="Seconds.")
    parser.add_argument("--before", type=float, default=4.0, help="Seconds before the frame (default 4).")
    parser.add_argument("--after", type=float, default=4.0, help="Seconds after the frame (default 4).")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between keyframes (default 1).")
    parser.add_argument("--saved", type=Path, default=None, help="A saved calibration.json for the frame.")
    parser.add_argument("--all-shots", action="store_true", help="Track every shot of the window.")
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--render", action="store_true", help="Also write the frames with the pitch drawn.")
    parser.add_argument("--sheet", type=int, default=0, help="Contact sheet of every N-th rendered frame.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    from dataclasses import replace

    from backend.vision.video import FrameReader, probe_video

    from ..hybrid_calibration.calibrator import HybridCalibrator
    from ..semantic_markings.detector import DEFAULT_CHECKPOINT
    from .draw import draw
    from .keyframes import HybridKeyframes, KeyframeSettings
    from .pipeline import TrackingSettings, track_clip, track_incident, window
    from .source import ReaderFrames

    try:
        calibrator = HybridCalibrator(args.checkpoint or DEFAULT_CHECKPOINT, device=args.device)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"probing {args.video.name} ...", file=sys.stderr)
    probe = probe_video(args.video)
    reader = FrameReader(probe)
    source = ReaderFrames(reader)
    frame = args.frame if args.frame is not None else reader.index.position_of(reader.index.frame_at_time(args.time))
    settings = TrackingSettings(before_s=args.before, after_s=args.after,
                                keyframes=replace(KeyframeSettings(), interval_s=args.interval))
    keyframes = HybridKeyframes(calibrator, settings=settings.keyframes)
    last_stage = [None]

    def progress(stage: str, done: int, total: int) -> None:
        if stage != last_stage[0] or done == total or done % 50 == 0:
            print(f"  {stage} {done}/{total}", file=sys.stderr, flush=True)
            last_stage[0] = stage

    if args.all_shots:
        first, last = window(source, frame, settings)
        tracks = track_clip(source, first, last, keyframes, settings, progress)
    else:
        saved = _saved(args.saved) if args.saved else None
        tracks = [track_incident(source, frame, keyframes, settings, saved, progress)]
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.video.stem
    payload = [t.model_dump(mode="json") for t in tracks]
    (args.out / f"{stem}.track.json").write_text(json.dumps(payload if args.all_shots else payload[0], indent=1),
                                                 encoding="utf-8")
    for t in tracks:
        _summary(t)
    if args.render or args.sheet:
        rendered = []
        writer = None
        for t in tracks:
            for f in t.frames:
                bgr = cv2.cvtColor(source.image(f.index), cv2.COLOR_RGB2BGR)
                img = draw(bgr, t, f)
                if args.render:
                    if writer is None:
                        writer = cv2.VideoWriter(str(args.out / f"{stem}.track.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 t.frame_rate or 25.0, (img.shape[1], img.shape[0]))
                    writer.write(img)
                if args.sheet and (f.index - t.frames[0].index) % args.sheet == 0:
                    rendered.append(cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)))
        if writer is not None:
            writer.release()
        if rendered:
            cols = 4
            while len(rendered) % cols:
                rendered.append(np.zeros_like(rendered[0]))
            rows = [np.hstack(rendered[i:i + cols]) for i in range(0, len(rendered), cols)]
            cv2.imwrite(str(args.out / f"{stem}.track.png"), np.vstack(rows))
    reader.close()
    return 0 if all(t.status == "ok" for t in tracks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
