"""Score the detector's post-processing match by match on SoccerNet GSR:
duplicate merging (``detection.duplicates``) and the kit check of roles
(``detection.roles``), applied to a saved benchmark report.

A benchmark report (``evaluation detection``) keeps every network query of
every frame, so post-processing can be scored without running the
detector. The kit check needs the frames themselves (kit colours), which
are read from the GSR folder.

Each GSR split holds clips of only three matches, and the detector's role
errors depend on the match (on the kits of its teams and referees), so the
result is reported per match as well as pooled: a change can help one
match a lot and hurt the others. The headline numbers are the ``offside``
errors of ``detection_metrics``: frames with an official shown as a player,
with a player shown as an official, with someone shown twice.

    python -m backend.vision.evaluation roles --report data/reports/detection-roles-valid.json \\
        --out data/reports/detection-kitcheck-valid.json
    python -m backend.vision.evaluation roles --report data/reports/detection-roles-test.json \\
        --thresholds-from data/reports/detection-kitcheck-valid.json

Thresholds are each class's best F1 on the report itself (for choosing,
on ``valid``) unless ``--thresholds-from`` names a processed report of
another split to take them from.

``--positions`` gives the kit check each person's pitch position, as an
incident's calibration does in the app. GSR has no calibration per frame,
so a homography is fitted (RANSAC, 1 m) to the annotated people's feet and
their annotated pitch positions; a frame with fewer than six such people
has no positions.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from .detection_benchmark import as_detections, as_rows, chosen_thresholds, format_summary, parse_limits, tally
from .soccernet_gsr import GsrFrame, read_sequence


def sequence_games(folder: Path) -> dict[str, str]:
    """GSR clip name to its match (``info.game_id``) for one split folder."""
    out = {}
    for labels in sorted(folder.glob("*/Labels-GameState.json")):
        info = json.loads(labels.read_text(encoding="utf-8")).get("info") or {}
        out[labels.parent.name] = str(info.get("game_id", labels.parent.name))
    return out


def gsr_pitch_frame(frame: GsrFrame, minimum: int = 6):
    """Image-to-pitch mapping of a GSR frame from its annotated people's
    feet and pitch positions; ``None`` with fewer than ``minimum`` people."""
    from ..detection.roles import PitchFrame

    pairs = [(((b.x_min + b.x_max) / 2, b.y_max), b.pitch) for b in frame.boxes
             if b.pitch is not None and b.class_name != "ball"]
    if len(pairs) < minimum:
        return None
    h, inliers = cv2.findHomography(np.array([p[0] for p in pairs], np.float64),
                                    np.array([p[1] for p in pairs], np.float64), cv2.RANSAC, 1.0)
    if h is None or inliers is None or int(inliers.sum()) < minimum:
        return None

    def to_pitch(points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, h).reshape(-1, 2) if len(pts) else np.zeros((0, 2))

    return PitchFrame(to_pitch)


def process(report: dict, data: Path, merge: bool = True, kit_check: bool = True, odd_kit: bool = True,
            limits: dict[str, int] | None = None, positions: bool = False,
            log: Callable[[str], None] = print) -> dict:
    """The report with each frame's predictions post-processed as the app
    does, and each frame's match (``game``)."""
    from ..detection.detector import apply_role_limits
    from ..detection.duplicates import DUPLICATE_IOU, merge_duplicates
    from ..detection.roles import KitCheckSettings, check_roles

    split = report.get("split")
    folder = data / str(split)
    games = sequence_games(folder)
    settings = KitCheckSettings(odd_kit=odd_kit)
    annotated: dict[str, GsrFrame] = {}
    rows = []
    started = time.perf_counter()
    for k, row in enumerate(report["frames"]):
        sequence, name = row["key"].split("/")
        detections = as_detections(row["predictions"])
        if merge:
            detections = merge_duplicates(detections, DUPLICATE_IOU)
        if kit_check:
            path = folder / sequence / "img1" / name
            image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"Cannot read {path}")
            pitch = None
            if positions:
                if row["key"] not in annotated:
                    annotated.update({f.key: f for f in read_sequence(folder / sequence)})
                pitch = gsr_pitch_frame(annotated[row["key"]])
            detections, _ = check_roles(detections, cv2.cvtColor(image, cv2.COLOR_BGR2RGB), settings, pitch)
        if limits:
            detections = apply_role_limits(detections, limits)
        rows.append({**row, "game": games.get(sequence, sequence), "predictions": as_rows(detections)})
        if (k + 1) % 500 == 0:
            log(f"  {k + 1}/{len(report['frames'])} frames ({time.perf_counter() - started:.0f} s)")
    processing = {"merge": merge, "kit_check": kit_check, "odd_kit": odd_kit if kit_check else None,
                  "positions": positions if kit_check else None, "role_limits": limits}
    return {**{key: v for key, v in report.items() if key not in ("frames", "summary")}, "frames": rows,
            "processing": processing}


def by_game(processed: dict, thresholds: dict[str, float]) -> dict[str, dict]:
    """Summaries per match, and pooled (``"all"``)."""
    out = {}
    games = sorted({row["game"] for row in processed["frames"]}, key=lambda g: (len(g), g))
    for game in games + ["all"]:
        subset = {"frames": [r for r in processed["frames"] if game == "all" or r["game"] == game]}
        out[game] = tally(subset).summary(thresholds)
    return out


def format_games(summaries: dict[str, dict]) -> str:
    lines = [f"{'match':<7}{'frames':>7}{'official as player':>20}{'player lost':>13}{'duplicate':>11}"
             f"{'any':>8}{'referee F1':>12}"]
    for game, s in summaries.items():
        o = s["offside"]
        referee = (s["classes"].get("referee") or {}).get("at_threshold") or {}
        f1 = referee.get("f1")
        lines.append(f"{game:<7}{o['frames']:>7}{100 * o['rate_official_as_player']:>19.1f}%"
                     f"{100 * o['rate_player_lost']:>12.1f}%{100 * o['rate_duplicate']:>10.1f}%"
                     f"{100 * o['rate_any']:>7.1f}%{'-' if f1 is None else f'{100 * f1:.1f}':>12}")
    return "\n".join(lines)


def add_arguments(parser) -> None:
    from .soccernet_gsr import DEFAULT_GSR

    parser.add_argument("--report", type=Path, required=True, help="A benchmark report (evaluation detection).")
    parser.add_argument("--data", type=Path, default=DEFAULT_GSR, help="Folder holding the GSR splits.")
    parser.add_argument("--no-merge", action="store_true", help="Do not merge duplicate detections.")
    parser.add_argument("--no-kit-check", action="store_true", help="Keep the network's roles.")
    parser.add_argument("--no-odd-kit", action="store_true", help="Kit check without the odd-kit rule.")
    parser.add_argument("--role-limits", default=None, help='Per-frame limits, e.g. "referee=2,goalkeeper=2".')
    parser.add_argument("--held-out-clips", type=Path, default=None, metavar="RECORD",
                        help="Score only the clips a model record lists as held out from its training "
                             "(e.g. models/rf_detr/rf-detr-roles-v2.json).")
    parser.add_argument("--positions", action="store_true",
                        help="Give the kit check pitch positions (from GSR's annotations, standing in for a calibration).")
    parser.add_argument("--thresholds-from", type=Path, default=None,
                        help="A processed report (written with --out) whose best-F1 thresholds to use.")
    parser.add_argument("--out", type=Path, default=None, help="Write the processed report here.")


def main(args) -> int:
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report.get("split") not in ("train", "valid", "test"):
        print("The report does not say which GSR split it was run on.", file=sys.stderr)
        return 1
    log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731
    if args.held_out_clips is not None:
        held = set(json.loads(args.held_out_clips.read_text(encoding="utf-8")).get("held_out_clips") or [])
        if not held:
            print(f"{args.held_out_clips} lists no held-out clips.", file=sys.stderr)
            return 1
        report = {**report, "frames": [r for r in report["frames"] if r["key"].split("/")[0] in held],
                  "held_out_clips": sorted(held)}
    processed = process(report, args.data, merge=not args.no_merge, kit_check=not args.no_kit_check,
                        odd_kit=not args.no_odd_kit, limits=parse_limits(args.role_limits),
                        positions=args.positions, log=log)
    if args.thresholds_from is not None:
        source = json.loads(args.thresholds_from.read_text(encoding="utf-8"))
        ignore = ("positions",)  # thresholds are on detection scores, which positions do not change
        if ({k: v for k, v in (source.get("processing") or {}).items() if k not in ignore}
                != {k: v for k, v in processed["processing"].items() if k not in ignore}):
            print("--thresholds-from was processed differently; use one made with the same options.",
                  file=sys.stderr)
            return 1
        thresholds = chosen_thresholds(source)
        processed["thresholds_from"] = str(args.thresholds_from)
    else:
        thresholds = chosen_thresholds(processed)
    summaries = by_game(processed, thresholds)
    processed["summary"] = summaries["all"]
    processed["by_game"] = {g: s["offside"] for g, s in summaries.items()}
    print(f"{processed.get('split')} split, {json.dumps(processed['processing'])}; thresholds "
          f"{'from ' + str(args.thresholds_from) if args.thresholds_from else 'best F1 on this report (selection only)'}")
    print(format_summary(summaries["all"]))
    print(format_games(summaries))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(processed), encoding="utf-8")
    return 0
