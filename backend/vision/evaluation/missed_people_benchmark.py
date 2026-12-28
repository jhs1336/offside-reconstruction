"""Who the detector misses, and how many of them the tracks bring back
(``tracking.missing``), on SoccerNet GSR clips.

Every ``--every``-th frame of each cached clip (``tracking_cache``) is taken as an
incident frame and tracked over 100 frames either side, as the app does
(BoT-SORT and its second pass). A player or goalkeeper is **missed** when no
person shown at the app's thresholds, whatever their role, can be paired with
them one to one at an overlap (IoU) of ``--iou``. Reported:

- the share of players missed: in clear view, at least half covered by someone
  else, at the picture's edge, small;
- the share of frames missing anyone, and missing someone who **moves the
  line**: the second-last opponent in view, by the annotated pitch positions,
  is more than 0.5 m elsewhere without them;
- the suggestions: how many are a missed player, by the length of the gap, and
  what is left missing when those are added.

- the players **put back**: boxes the detector had merged into someone else's and the
  tracks have a person for (``tracking.missing.find_merged``), those the app brings back
  by itself (``sure``) and all it suggests: how many are a person who was not shown, and
  how many more people are then shown twice. Beside them, what bringing back every
  merged box of a shown score, without asking the tracks, would do (``blind``).

``--closer`` looks at the incident frames again with the app's detector, which
also looks at their parts larger (``detection.closer``). The players only that
shows are suggested too, when they stand on the pitch (by a mapping fitted to the
annotated people, in place of a calibration). What it finds is kept (``data/reports/closer-look-cache``), so that a second run needs
no network.

Some annotated boxes at the picture's edge, or in motion blur, have nobody in
them (docs/experiments/missed-players.md), so nothing gets to zero here.

Command line: ``python -m backend.vision.evaluation missed-people --split valid``
(the held-out clips). Choices were made on ``valid``; ``test`` is scored once.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..detection.classes import DETECTION_CLASSES
from .soccernet_gsr import DEFAULT_GSR, GsrSplit, read_sequence
from .tracking_cache import DEFAULT_CACHE, load_embeddings, load_split

#: Frames tracked either side, as the app's four seconds.
WINDOW = 100
#: An incident frame has at least this many on both sides.
MARGIN = 20
PLAYERS = ("player", "goalkeeper")
#: The line has moved when it is this much elsewhere (m).
MOVED_M = 0.5
HALF_M = 52.5
KINDS = ("clear", "covered", "edge", "small")
GAPS = ((0, 1), (1, 4), (4, 9), (9, 16), (16, 31), (31, 201))


def _pairs(a: np.ndarray, b: np.ndarray, minimum: float) -> dict[int, int]:
    """Each of ``b`` paired with one of ``a``."""
    from scipy.optimize import linear_sum_assignment

    from ..tracking.matching import iou

    if not len(a) or not len(b):
        return {}
    overlap = iou(a, b)
    return {int(c): int(r) for r, c in zip(*linear_sum_assignment(-overlap)) if overlap[r, c] >= minimum}


def _lines(people: list, without: set[int]) -> list[float | None]:
    """The second-last opponent's place for each team defending its own half."""
    out = []
    for team, sign in (("left", -1), ("right", 1)):
        def second(skip: set[int]) -> float | None:
            xs = sorted((min(sign * b.pitch[0], HALF_M) for k, b in enumerate(people)
                         if b.class_name in PLAYERS and b.team == team and b.pitch is not None and k not in skip), reverse=True)
            return xs[1] if len(xs) > 1 else None

        everyone = second(set())
        if everyone is not None and everyone >= 0:
            now = second(without)
            out.append(None if now is None else now - everyone)
    return out


def _moves(people: list, without: set[int]) -> bool:
    return any(d is None or abs(d) > MOVED_M for d in _lines(people, without))


def _kinds(boxes: np.ndarray, k: int, width: int, height: int) -> list[str]:
    b = boxes[k]
    wide = np.clip(np.minimum(boxes[:, 2], b[2]) - np.maximum(boxes[:, 0], b[0]), 0, None)
    tall = np.clip(np.minimum(boxes[:, 3], b[3]) - np.maximum(boxes[:, 1], b[1]), 0, None)
    shares = wide * tall / max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
    shares[k] = 0
    covered = float(shares.max())
    edge = b[0] <= 3 or b[1] <= 3 or b[2] >= width - 3 or b[3] >= height - 3
    small = b[3] - b[1] < 0.05 * height
    return [n for n, on in (("clear", covered < 0.2 and not edge and not small), ("covered", covered >= 0.5),
                            ("edge", edge), ("small", small)) if on]


def look_closer(split: str, clips: dict[str, int], every: int, data: Path, cache: Path) -> dict[str, dict[str, list]]:
    """The people the app's detector finds in each incident frame of the clips
    (each with how many frames of it are cached), by clip and
    frame: ``[role, score, x_min, y_min, x_max, y_max, closer]``, ``closer`` for
    those only the closer look found."""
    from dataclasses import replace

    from ..detection import PERSON_CLASSES, RFDetrDetector
    from ..detection.detector import default_settings
    from .detection_benchmark import _read_rgb

    path = cache / f"{split}.json"
    kept = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    detector = RFDetrDetector(replace(default_settings(), masks=False))
    path.parent.mkdir(parents=True, exist_ok=True)
    for name, frames in clips.items():
        sequence, done = read_sequence(GsrSplit(data, split).folder / name), kept.setdefault(name, {})
        due = [f for f in range(MARGIN, frames - MARGIN, every) if str(f) not in done]
        for f in due:
            found = detector.detect(_read_rgb(sequence[f].path))
            done[str(f)] = [[d.class_name, round(d.confidence, 4), *(round(v, 1) for v in d.box.as_list()), d.closer_look]
                            for d in (*found.detections, *found.closer) if d.class_name in PERSON_CLASSES]
        if due:
            path.write_text(json.dumps(kept), encoding="utf-8")
            print(f"  {name}: {len(due)} frames looked at", file=sys.stderr, flush=True)
    return kept


def _on_the_pitch(frame, boxes: np.ndarray) -> np.ndarray:
    """Whether each box's person stands on the pitch, or within a metre of it."""
    from .role_benchmark import gsr_pitch_frame

    pitch = gsr_pitch_frame(frame)
    if pitch is None or not len(boxes):
        return np.ones(len(boxes), bool)
    at = np.abs(pitch.to_pitch(np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])))
    return (at[:, 0] <= HALF_M + 1) & (at[:, 1] <= 35)


def _extra(shown: np.ndarray, boxes: np.ndarray, minimum: float) -> tuple[int, int]:
    """How many people shown are nobody annotated, and how many of those lie on
    someone who is: shown twice."""
    from ..tracking.matching import iou

    left = sorted(set(range(len(shown))) - set(_pairs(shown, boxes, minimum).values()))
    twice = int((iou(shown[left], boxes).max(axis=1) >= 0.5).sum()) if left and len(boxes) else 0
    return len(left), twice


def _merged_in(clip, f: int, thresholds: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The boxes of people merged into others in a frame, and of each whether its
    score is one people are shown from, and whether it is a player's."""
    from ..detection.classes import PERSON_CLASSES
    from ..detection.duplicates import merge_and_keep
    from ..detection.models import BoundingBox, Detection

    rows = np.flatnonzero(clip.det_frame == f)
    found = [Detection(id=str(r), class_name=DETECTION_CLASSES[clip.det_class[r]], model_label="",
                       confidence=float(np.clip(clip.det_confidence[r], 0, 1)),
                       box=BoundingBox(**dict(zip(("x_min", "y_min", "x_max", "y_max"), map(float, clip.det_box[r])))))
             for r in rows]
    merged = [d for d in merge_and_keep(found)[1] if d.class_name in PERSON_CLASSES]
    return (np.array([d.box.as_list() for d in merged]).reshape(-1, 4),
            np.array([d.confidence >= thresholds.get(d.class_name, 0.5) for d in merged], bool),
            np.array([d.class_name in PLAYERS for d in merged], bool))


def _put_back(shown: np.ndarray, back: np.ndarray, boxes: np.ndarray, twice: int, minimum: float) -> dict:
    """What showing the ``back`` boxes too does: how many are someone new, and how many
    more are shown twice."""
    both = np.vstack([shown, back])
    new = len(_pairs(both, boxes, minimum)) - len(_pairs(shown, boxes, minimum))
    return {"back": len(back), "right": new, "twice": _extra(both, boxes, minimum)[1] - twice}


def score_clip(job) -> dict:
    from ..tracking.appearance import DEFAULT_HEAD
    from ..tracking.missing import SURE_GAP_S, Sighting, find_merged, find_missing
    from ..tracking.refine import APP_EMBED_EVERY, APP_REFINE, Refiner
    from ..tracking.reid_head import ReidHead
    from ..tracking.trackers import BOTSORT_TUNED, Tracker
    from .player_tracking_benchmark import prepare
    from .team_benchmark import _people_roles

    split, name, data, cache, every, minimum, thresholds, closer = job
    (clip,) = load_split(cache, split, [name])
    c = prepare(clip, embeddings=load_embeddings(cache, split, name))
    roles, scores = _people_roles(clip)
    head, n = ReidHead.load(DEFAULT_HEAD), len(c.boxes)
    looks = [head.apply(e) if len(e) else np.zeros((0, head.out_dim), np.float32) for e in c.embeddings]
    sequence = read_sequence(GsrSplit(data, split).folder / name)
    shown_from = np.array([thresholds.get(r, 0.5) for r in DETECTION_CLASSES])
    tally, rows = Counter(), []
    for f in range(MARGIN, n - MARGIN, every):
        frame = sequence[int(clip.frames[f])]
        people = [b for b in frame.boxes if b.class_name != "ball"]
        if not people:
            continue
        first, last = max(0, f - WINDOW), min(n, f + WINDOW + 1)
        tracker = Tracker(BOTSORT_TUNED, c.fps)
        for k in range(first, last):
            tracker.update(c.boxes[k], c.scores[k], c.kits[k], c.kit_valid[k], c.gmc[k])
        histories = [[(at - 1, i) for at, i in t.history] for t in tracker.finish()]
        seen = [np.full(len(e), k % APP_EMBED_EVERY == 0) for k, e in enumerate(looks[first:last])]
        histories = Refiner(c.boxes[first:last], looks[first:last], seen, list(c.gmc[first:last]), c.fps, APP_REFINE, []).run(histories)
        tracks = {t: [Sighting(first + k, tuple(c.boxes[first + k][i]), {DETECTION_CLASSES[roles[first + k][i]]: float(scores[first + k][i])})
                      for k, i in rows_] for t, rows_ in enumerate(histories)}
        shown = c.boxes[f][scores[f] >= shown_from[roles[f]]] if len(c.boxes[f]) else np.zeros((0, 4))
        boxes = np.array([b.as_list() for b in people])
        larger = np.zeros((0, 4))
        if closer is not None:
            kept = [d for d in closer[str(f)] if d[1] >= thresholds.get(d[0], 0.5)]
            shown = np.array([d[2:6] for d in kept if not d[6]], np.float64).reshape(-1, 4)
            larger = np.array([d[2:6] for d in kept if d[6] and d[0] in PLAYERS], np.float64).reshape(-1, 4)
            larger = larger[_on_the_pitch(frame, larger)]
        extra, twice = _extra(shown, boxes, minimum)
        found = _pairs(shown, boxes, minimum)
        merged, strong, player = _merged_in(clip, f, thresholds)
        back = find_merged(tracks, f, shown, merged, frame.width, frame.height, c.fps)
        sure = [m.box for m in back if strong[m.box] and player[m.box] and m.gap_s <= SURE_GAP_S]
        put_back = {name: _put_back(shown, merged[rows_], boxes, twice, minimum) for name, rows_ in (
            ("sure", sure), ("all", [m.box for m in back]), ("blind", np.flatnonzero(strong)))}
        players = [k for k, b in enumerate(people) if b.class_name in PLAYERS]
        missed = [k for k in players if k not in found]
        tracked = find_missing(tracks, f, np.vstack([shown, larger]), frame.width, frame.height, c.fps)
        suggested = [("closer", 0)] * len(larger) + [(m.kind, m.before + m.after) for m in tracked]
        at = np.vstack([larger, np.array([m.box for m in tracked]).reshape(-1, 4)])
        right = {i: missed[k] for k, i in _pairs(at, boxes[missed], minimum).items()} if missed else {}
        for k in players:
            for kind in _kinds(boxes, k, frame.width, frame.height):
                tally[kind, "all"] += 1
                tally[kind, "missed"] += k in missed
        rows.append({"frame": f, "put_back": put_back, "extra": extra, "twice": twice, "players": len(players), "missed": len(missed), "left": len(missed) - len(right),
                     "moves": _moves(people, set(missed)), "still_moves": _moves(people, set(missed) - set(right.values())),
                     "suggested": [{"kind": kind, "gap": gap, "right": i in right} for i, (kind, gap) in enumerate(suggested)]})
    return {"clip": name, "match": clip.match, "rows": rows, "kinds": {k: [tally[k, "missed"], tally[k, "all"]] for k in KINDS}}


def summarise(clips: list[dict]) -> dict:
    rows = [r for c in clips for r in c["rows"]]
    suggested = [s for r in rows for s in r["suggested"]]

    def share(values) -> float:
        return float(np.mean([bool(v) for v in values])) if values else 0.0

    return {
        "frames": len(rows), "players": sum(r["players"] for r in rows), "missed": sum(r["missed"] for r in rows),
        "kinds": {k: [sum(c["kinds"][k][i] for c in clips) for i in (0, 1)] for k in KINDS},
        "frames_missing": share([r["missed"] for r in rows]), "frames_missing_after": share([r["left"] for r in rows]),
        "line_moves": share([r["moves"] for r in rows]), "line_moves_after": share([r["still_moves"] for r in rows]),
        "extra": sum(r["extra"] for r in rows), "frames_twice": share([r["twice"] for r in rows]),
        "put_back": {name: {k: sum(r["put_back"][name][k] for r in rows) for k in ("back", "right", "twice")}
                     for name in ("sure", "all", "blind")},
        "suggested": len(suggested), "right": sum(s["right"] for s in suggested),
        "frames_wrong": share([any(not s["right"] for s in r["suggested"]) for r in rows]),
        "closer": [sum(s["right"] for s in suggested if s["kind"] == "closer"), sum(s["kind"] == "closer" for s in suggested)],
        "by_gap": [{"from": a, "to": b, "suggested": len(z), "right": sum(s["right"] for s in z)}
                   for a, b in GAPS if (z := [s for s in suggested if s["kind"] != "closer" and a <= s["gap"] < b])],
    }


def format_summary(s: dict) -> str:
    lines = [f"  {s['frames']} frames; missed {s['missed']} of {s['players']} players ({100 * s['missed'] / max(s['players'], 1):.1f}%): "
             + ", ".join(f"{k} {100 * a / max(b, 1):.1f}% of {b}" for k, (a, b) in s["kinds"].items()),
             f"  frames missing someone {100 * s['frames_missing']:.1f}% -> {100 * s['frames_missing_after']:.1f}% with the suggestions; "
             f"whose line moves {100 * s['line_moves']:.1f}% -> {100 * s['line_moves_after']:.1f}%",
             f"  shown but nobody: {s['extra']}; frames with someone shown twice {100 * s['frames_twice']:.1f}%",
             "  merged boxes put back: " + "; ".join(
                 f"{name} {v['right']} of {v['back']} right, {v['twice']:+d} shown twice"
                 for name, v in (("by themselves", s["put_back"]["sure"]), ("with those suggested", s["put_back"]["all"]),
                                 ("all, without the tracks", s["put_back"]["blind"]))),
             f"  {s['suggested']} suggested, {s['right']} right ({100 * s['right'] / max(s['suggested'], 1):.0f}%); a wrong one in "
             f"{100 * s['frames_wrong']:.1f}% of frames; closer look {s['closer'][0]}/{s['closer'][1]}; by gap: "
             + ", ".join(f"{'faint' if g['to'] == 1 else str(g['from']) + '-' + str(g['to'] - 1)} {g['right']}/{g['suggested']}" for g in s["by_gap"])]
    return "\n".join(lines)


def add_arguments(parser) -> None:
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--every", type=int, default=10, help="Take every Nth frame as an incident frame.")
    parser.add_argument("--iou", type=float, default=0.3, help="The overlap from which a box is of the same person.")
    parser.add_argument("--closer", action="store_true", help="With the closer look at the frame's parts, as the app detects.")
    parser.add_argument("--closer-cache", type=Path, default=DEFAULT_CACHE.parent / "closer-look-cache")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--data", type=Path, default=DEFAULT_GSR)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--report", type=Path, default=None)


def main(args) -> int:
    from ..detection.detector import default_settings

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    folder = args.cache / args.split
    names = sorted(p.stem for p in folder.glob("*.npz") if not p.name.endswith(".emb.npz") and (folder / f"{p.stem}.emb.npz").is_file())
    if not names:
        print("No cached clips with embeddings: run player-tracking --build --embeddings first.", file=sys.stderr)
        return 1
    start, thresholds = time.perf_counter(), default_settings().thresholds or {}
    closer = look_closer(args.split, {c.name: len(c.frames) for c in load_split(args.cache, args.split, names)}, args.every, args.data, args.closer_cache) if args.closer else {}
    with Pool(args.workers) as pool:
        clips = list(pool.imap(score_clip, [(args.split, n, args.data, args.cache, args.every, args.iou, thresholds, closer.get(n))
                                            for n in names]))
    summary = {"split": args.split, "iou": args.iou, "closer": args.closer, "all": summarise(clips),
               "matches": {m: summarise([c for c in clips if c["match"] == m]) for m in sorted({c["match"] for c in clips})}}
    print(f"{args.split}: {len(clips)} clips, {time.perf_counter() - start:.0f} s, overlap from {args.iou}{', with the closer look' if args.closer else ''}")
    print(format_summary(summary["all"]))
    for match, s in summary["matches"].items():
        print(f" match {match}\n{format_summary(s)}")
    if args.report is not None:
        args.report.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0
