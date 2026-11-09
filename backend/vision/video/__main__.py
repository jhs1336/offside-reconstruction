"""Command line: inspect a video, remux it, or export frames around a time.

    uv run python -m backend.vision.video probe <path> [--include-pts]
    uv run python -m backend.vision.video normalize <path> <output>
    uv run python -m backend.vision.video export <path> <time_s> <output_dir>
        [--before N] [--after N] [--format png|jpeg] [--max-width W] [--max-height H]
"""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal, InvalidOperation

from .export import export_sequence
from .frame_index import FrameNotFoundError
from .frames import FrameDecodeError, FrameReader
from .normalize import NormalizationError, assess_normalization, normalize_video
from .probe import VideoProbeError, probe_video


def _seconds(value: str) -> Decimal:
    try:
        seconds = Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("time must be a number of seconds") from None
    if not seconds.is_finite():
        raise argparse.ArgumentTypeError("time must be finite")
    return seconds


def _count(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or positive")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.vision.video")
    sub = parser.add_subparsers(dest="command", required=True)

    probe_cmd = sub.add_parser("probe", help="Print video metadata and frame timing as JSON.")
    probe_cmd.add_argument("path")
    probe_cmd.add_argument(
        "--include-pts", action="store_true", help="Include the per-frame PTS list."
    )

    norm_cmd = sub.add_parser("normalize", help="Remux into a seekable container if needed.")
    norm_cmd.add_argument("path")
    norm_cmd.add_argument("output")

    export_cmd = sub.add_parser(
        "export", help="Save the frame on screen at a time, plus its neighbours, as images."
    )
    export_cmd.add_argument("path")
    export_cmd.add_argument("time", type=_seconds, help="Time in seconds, e.g. 754.36")
    export_cmd.add_argument("output_dir", help="Must be empty or not exist yet.")
    export_cmd.add_argument("--before", type=_count, default=5)
    export_cmd.add_argument("--after", type=_count, default=5)
    export_cmd.add_argument("--format", choices=["png", "jpeg"], default="png")
    export_cmd.add_argument("--max-width", type=int, default=None)
    export_cmd.add_argument("--max-height", type=int, default=None)

    args = parser.parse_args(argv)
    try:
        probe = probe_video(args.path)
        if args.command == "export":
            with FrameReader(probe) as reader:
                exported = export_sequence(
                    reader,
                    args.time,
                    before=args.before,
                    after=args.after,
                    output_dir=args.output_dir,
                    fmt=args.format,
                    max_width=args.max_width,
                    max_height=args.max_height,
                )
            for frame in exported:
                print(f"{frame.offset:+d}  {frame.time_s:.6f} s  PTS {frame.pts}  {frame.path}")
            return 0
        if args.command == "probe":
            exclude = None if args.include_pts else {"frame_timing": {"pts"}}
            payload = {
                "probe": probe.model_dump(mode="json", exclude=exclude),
                "normalization": assess_normalization(probe).model_dump(mode="json"),
            }
            print(json.dumps(payload, indent=2))
        else:
            assessment = assess_normalization(probe)
            if assessment.action == "none":
                # Not an error: the input is already in a usable form.
                print("No normalization needed. " + " ".join(assessment.reasons))
                print(f"Nothing was written. Use the original file: {probe.source.path}")
                return 0
            result = normalize_video(probe, args.output)
            print(f"Wrote {result.output_path}")
            print(f"Max timestamp difference: {result.max_timestamp_difference_s:.9f} s")
    except (
        VideoProbeError,
        NormalizationError,
        FrameDecodeError,
        FrameNotFoundError,
        FileExistsError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
