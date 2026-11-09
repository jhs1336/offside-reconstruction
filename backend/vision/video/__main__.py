"""Command line: inspect a video, and optionally remux it.

    uv run python -m backend.vision.video probe <path> [--include-pts]
    uv run python -m backend.vision.video normalize <path> <output>
"""

from __future__ import annotations

import argparse
import json
import sys

from .normalize import NormalizationError, assess_normalization, normalize_video
from .probe import VideoProbeError, probe_video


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

    args = parser.parse_args(argv)
    try:
        probe = probe_video(args.path)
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
    except (VideoProbeError, NormalizationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
