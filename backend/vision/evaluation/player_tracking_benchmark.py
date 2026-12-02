"""Benchmark the player trackers on SoccerNet GSR clips, from cached detections.

Every frame of a GSR clip is labelled with a box and a track ID for each
person, so tracking can be scored frame by frame with HOTA, MOTA and IDF1
(``tracking_metrics``). The detector's output is cached once
(``tracking_cache``); each tracker then runs on exactly the same
detections, prepared as the app prepares them: duplicates merged at IoU
0.6 (``detection.duplicates``), then every person, whatever their role, as
one kind of object. The ball is not tracked and its annotations are left
out.

People are scored regardless of role, since a track follows a person
whatever role each frame's detection gives them. A tracked person's box
is the detection the track took (what the app stores), not the Kalman
filter's smoothed box.

Two answers are scored: ``online``, what the tracker reports frame by
frame (a track is reported from its second frame on), and ``offline``,
every confirmed track's whole history, which is what the app stores.

Settings are chosen on the ``valid`` clips the detector was not trained on
(``tracking_cache.held_out_clips``) and the chosen ones scored once on
``test``. A GSR split holds clips of three matches, so results are also
given per match.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..detection.classes import DETECTION_CLASSES, PERSON_CLASSES
from ..tracking.refine import RefineSettings, Refiner
from ..tracking.trackers import BOTSORT, BOTSORT_TUNED, BYTETRACK, BYTETRACK_TUNED, Tracker, TrackerSettings
from .tracking_cache import DEFAULT_CACHE, CachedClip, build_embeddings, held_out_clips, load_embeddings, load_split
from .tracking_metrics import ClipTally, FrameIds, combine, score_clip

PERSON_CODES = np.array([DETECTION_CLASSES.index(c) for c in DETECTION_CLASSES if c in PERSON_CLASSES])
DUPLICATE_IOU = 0.6

#: Named trackers to compare: the two published ones, then BoT-SORT's
#: three changes to ByteTrack one at a time, BoT-SORT with kit colour
#: as its appearance cue, either tracker with the kit gate, and both as
#: tuned on the held-out ``valid`` clips (the app's settings).
VARIANTS: dict[str, TrackerSettings] = {
    "bytetrack": BYTETRACK,
    "botsort": BOTSORT,
    "bytetrack+xywh": replace(BYTETRACK, kalman="xywh"),
    "bytetrack+cmc": replace(BYTETRACK, kalman="xywh", camera_motion=True),
    "botsort-cmc": replace(BOTSORT, camera_motion=False),
    "botsort+kit": replace(BOTSORT, appearance=True),
    "bytetrack+gate": replace(BYTETRACK, kit_gate=0.5),
    "botsort+gate": replace(BOTSORT, kit_gate=0.5),
    "bytetrack-tuned": BYTETRACK_TUNED,
    "botsort-tuned": BOTSORT_TUNED,
    "botsort-tuned+kit": replace(BOTSORT_TUNED, appearance=True),
}


@dataclass
class PreparedClip:
    """A clip's per-frame tracker inputs and annotated people."""

    name: str
    match: str
    fps: float
    boxes: list[np.ndarray]
    scores: list[np.ndarray]
    kits: list[np.ndarray]
    kit_valid: list[np.ndarray]
    gmc: np.ndarray
    gmc_ok: np.ndarray
    gt_ids: list[np.ndarray]
    gt_boxes: list[np.ndarray]
    #: Per annotated person: team code (``tracking_cache.TEAMS``, -1 for
    #: none) and class index.
    gt_team: list[np.ndarray]
    gt_class: list[np.ndarray]
    #: Per frame: each detection's appearance features (raw DINOv2,
    #: ``tracking.appearance``), when built (``tracking_cache.build_embeddings``).
    embeddings: list[np.ndarray] | None = None


def prepare(clip: CachedClip, duplicate_iou: float | None = DUPLICATE_IOU,
            embeddings: np.ndarray | None = None) -> PreparedClip:
    """Merge each frame's duplicate queries as the app does and keep the people."""
    from ..detection.duplicates import merge_duplicates
    from ..detection.models import BoundingBox, Detection

    n = len(clip.frames)
    boxes, scores, kits, valid, gt_ids, gt_boxes, gt_team, gt_class = [], [], [], [], [], [], [], []
    emb: list[np.ndarray] = []
    by_frame = np.searchsorted(clip.det_frame, np.arange(n + 1))
    gt_by_frame = np.searchsorted(clip.gt_frame, np.arange(n + 1))
    for f in range(n):
        rows = np.arange(by_frame[f], by_frame[f + 1])
        detections = [
            Detection(id=str(r), class_name=DETECTION_CLASSES[clip.det_class[r]],
                      confidence=float(np.clip(clip.det_confidence[r], 0, 1)), model_label="",
                      box=BoundingBox(x_min=float(clip.det_box[r, 0]), y_min=float(clip.det_box[r, 1]),
                                      x_max=float(clip.det_box[r, 2]), y_max=float(clip.det_box[r, 3])),
                      class_scores={c: float(v) for c, v in zip(DETECTION_CLASSES, clip.det_scores[r]) if v > 0})
            for r in rows]
        if duplicate_iou is not None:
            detections = merge_duplicates(detections, duplicate_iou)
        people = [d for d in detections if d.class_name in PERSON_CLASSES]
        index = np.array([int(d.id) for d in people], np.int64)
        boxes.append(clip.det_box[index].astype(np.float64).reshape(-1, 4))
        scores.append(np.array([d.confidence for d in people], np.float64))
        kits.append(clip.det_kit[index].astype(np.float64))
        valid.append(clip.det_kit_valid[index])
        if embeddings is not None:
            emb.append(embeddings[index])
        g = np.arange(gt_by_frame[f], gt_by_frame[f + 1])
        g = g[np.isin(clip.gt_class[g], PERSON_CODES)]
        gt_ids.append(clip.gt_track[g].astype(np.int64))
        gt_boxes.append(clip.gt_box[g].astype(np.float64))
        gt_team.append(clip.gt_team[g].astype(np.int64))
        gt_class.append(clip.gt_class[g].astype(np.int64))
    return PreparedClip(clip.name, clip.match, clip.fps, boxes, scores, kits, valid, clip.gmc, clip.gmc_ok,
                        gt_ids, gt_boxes, gt_team, gt_class, emb if embeddings is not None else None)


def jumps(clip: PreparedClip, answer: list[list[tuple[int, int]]]) -> dict[str, int]:
    """Times a track moves from one annotated person to another (matched
    at IoU 0.5 in each frame), by kind: between two players of the same
    team, between the two teams, or involving a goalkeeper, referee or
    other person. A jump between the teams swaps an attacker and a
    defender, the error that matters most for offside."""
    from scipy.optimize import linear_sum_assignment

    from ..tracking.matching import iou

    player = DETECTION_CLASSES.index("player")
    last: dict[int, tuple[int, int, int]] = {}
    out = {"same_team": 0, "other_team": 0, "official_or_keeper": 0}
    for f, pairs in enumerate(answer):
        if not pairs or not len(clip.gt_ids[f]):
            continue
        ids = [p[0] for p in pairs]
        boxes = clip.boxes[f][[p[1] for p in pairs]].reshape(-1, 4)
        overlap = iou(boxes, clip.gt_boxes[f])
        rows, cols = linear_sum_assignment(-overlap)
        for r, c in zip(rows, cols):
            if overlap[r, c] < 0.5:
                continue
            person = (int(clip.gt_ids[f][c]), int(clip.gt_team[f][c]), int(clip.gt_class[f][c]))
            before = last.get(ids[r])
            if before is not None and before[0] != person[0]:
                if before[2] != player or person[2] != player:
                    out["official_or_keeper"] += 1
                elif before[1] == person[1]:
                    out["same_team"] += 1
                else:
                    out["other_team"] += 1
            last[ids[r]] = person
    return out


#: Two annotated people overlap when their boxes do by at least this much.
OCCLUSION_IOU = 0.3
#: Overlaps of one pair this few frames apart are one episode.
OCCLUSION_JOIN = 5
#: Each person's track is read up to this many frames before and after.
OCCLUSION_LOOK = 10


def _matched_ids(clip: PreparedClip, answer: list[list[tuple[int, int]]]) -> list[dict[int, int]]:
    """Per frame: annotated person ID to the track matched to them (IoU 0.5)."""
    from scipy.optimize import linear_sum_assignment

    from ..tracking.matching import iou

    out = []
    for f, pairs in enumerate(answer):
        here: dict[int, int] = {}
        if pairs and len(clip.gt_ids[f]):
            boxes = clip.boxes[f][[p[1] for p in pairs]].reshape(-1, 4)
            overlap = iou(boxes, clip.gt_boxes[f])
            rows, cols = linear_sum_assignment(-overlap)
            for r, c in zip(rows, cols):
                if overlap[r, c] >= 0.5:
                    here[int(clip.gt_ids[f][c])] = pairs[r][0]
        out.append(here)
    return out


def occlusion_episodes(clip: PreparedClip) -> list[tuple[int, int, int, int, bool]]:
    """Every time two annotated people overlap (``OCCLUSION_IOU``):
    ``(person a, person b, first frame, last frame, opponents)``, where
    opponents means players of the two teams."""
    from ..tracking.matching import iou

    player = DETECTION_CLASSES.index("player")
    spans: dict[tuple[int, int], list[list[int]]] = {}
    kind: dict[tuple[int, int], bool] = {}
    for f in range(len(clip.gt_ids)):
        g = clip.gt_boxes[f]
        if len(g) < 2:
            continue
        overlap = iou(g, g)
        for i, j in zip(*np.nonzero(np.triu(overlap, 1) >= OCCLUSION_IOU)):
            a, b = int(clip.gt_ids[f][i]), int(clip.gt_ids[f][j])
            key = (min(a, b), max(a, b))
            kind[key] = bool(clip.gt_class[f][i] == player and clip.gt_class[f][j] == player
                             and clip.gt_team[f][i] >= 0 and clip.gt_team[f][j] >= 0
                             and clip.gt_team[f][i] != clip.gt_team[f][j])
            runs = spans.setdefault(key, [])
            if runs and f - runs[-1][1] <= OCCLUSION_JOIN:
                runs[-1][1] = f
            else:
                runs.append([f, f])
    return [(a, b, s, e, kind[(a, b)]) for (a, b), runs in spans.items() for s, e in runs]


def occlusions(clip: PreparedClip, answer: list[list[tuple[int, int]]]) -> dict[str, int]:
    """How each overlap of two annotated people came out (see
    ``occlusion_episodes``): the track that followed each person just before
    the overlap is compared with the one just after. ``kept``: both people
    have their tracks again; ``swapped``: one or both now carries the other's;
    ``changed``: otherwise someone has a new or no track; episodes where a
    person was not tracked just before are ``untracked``. Also by
    ``opponents_*`` for overlaps of players of the two teams."""
    ids = _matched_ids(clip, answer)
    n = len(ids)
    out = {k: 0 for k in ("episodes", "kept", "swapped", "changed", "untracked",
                          "opponents", "opponents_kept", "opponents_swapped", "opponents_changed")}

    def before(person: int, frame: int) -> int | None:
        for f in range(frame - 1, max(-1, frame - 1 - OCCLUSION_LOOK), -1):
            if person in ids[f]:
                return ids[f][person]
        return None

    def after(person: int, frame: int) -> int | None:
        for f in range(frame + 1, min(n, frame + 1 + OCCLUSION_LOOK)):
            if person in ids[f]:
                return ids[f][person]
        return None

    for a, b, s, e, opponents in occlusion_episodes(clip):
        if s == 0 or e >= n - 1:
            continue
        out["episodes"] += 1
        ta, tb = before(a, s), before(b, s)
        if ta is None or tb is None:
            out["untracked"] += 1
            continue
        ua, ub = after(a, e), after(b, e)
        if ua == ta and ub == tb:
            result = "kept"
        elif ua == tb or ub == ta:
            result = "swapped"
        else:
            result = "changed"
        out[result] += 1
        if opponents:
            out["opponents"] += 1
            out[f"opponents_{result}"] += 1
    return out


def windows(clip: PreparedClip, size: int) -> list[PreparedClip]:
    """``clip`` cut into independent runs of ``size`` frames (the app tracks
    ±4 s, 201 frames); a remainder shorter than half a window is dropped."""
    out = []
    for start in range(0, len(clip.boxes), size):
        stop = min(len(clip.boxes), start + size)
        if stop - start < size // 2:
            break
        part = {f: getattr(clip, f)[start:stop] for f in ("boxes", "scores", "kits", "kit_valid", "gmc", "gmc_ok",
                                                           "gt_ids", "gt_boxes", "gt_team", "gt_class")}
        if clip.embeddings is not None:
            part["embeddings"] = clip.embeddings[start:stop]
        out.append(replace(clip, name=f"{clip.name}@{start}", **part))
    return out


def _features(clip: PreparedClip, metric: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Each frame's features for ``metric``: embeddings for ``cosine``, kits for ``kit``."""
    if metric == "cosine":
        if clip.embeddings is None:
            raise ValueError(f"{clip.name} has no embeddings; build them first (--embeddings).")
        # A zero row is a person not embedded (e.g. a frame skipped).
        return clip.embeddings, [np.linalg.norm(e, axis=1) > 0 if len(e) else np.zeros(0, bool)
                                 for e in clip.embeddings]
    return clip.kits, clip.kit_valid


def run_clip(clip: PreparedClip, settings: TrackerSettings, reset_on_cut: bool = False,
             refine: RefineSettings | None = None) -> tuple[ClipTally, ClipTally, dict]:
    """Track one clip (then refine its tracks, with ``refine``); the online
    and offline tallies and some counts."""
    tracker = Tracker(settings, clip.fps)
    features, valid = _features(clip, settings.feature_metric)
    online: list[list[tuple[int, int]]] = []
    resets = 0
    cuts = []
    start = time.perf_counter()
    for f in range(len(clip.boxes)):
        if reset_on_cut and f > 0 and not clip.gmc_ok[f]:
            tracker.reset()
            resets += 1
            cuts.append(f)
        online.append(tracker.update(clip.boxes[f], clip.scores[f], features[f], valid[f], clip.gmc[f]))
    offline: list[list[tuple[int, int]]] = [[] for _ in clip.boxes]
    tracks = tracker.finish()
    histories = [[(frame - 1, index) for frame, index in t.history] for t in tracks]
    if refine is not None:
        rf, rv = _features(clip, refine.feature_metric)
        histories = Refiner(clip.boxes, rf, rv, list(clip.gmc), clip.fps, refine, cuts).run(histories)
    seconds = time.perf_counter() - start
    for k, rows in enumerate(histories):
        for frame, index in rows:
            offline[frame].append((k + 1, index))

    def frames(answer) -> list[FrameIds]:
        out = []
        for f, pairs in enumerate(answer):
            ids = np.array([p[0] for p in pairs], np.int64)
            index = np.array([p[1] for p in pairs], np.int64)
            out.append(FrameIds(clip.gt_ids[f], clip.gt_boxes[f], ids, clip.boxes[f][index].reshape(-1, 4)))
        return out

    lengths = [len(rows) for rows in histories]
    info = {"tracks": len(histories), "resets": resets, "ms_per_frame": 1000 * seconds / max(1, len(clip.boxes)),
            "median_track_frames": float(np.median(lengths)) if lengths else 0.0, "jumps": jumps(clip, offline),
            "occlusions": occlusions(clip, offline)}
    return score_clip(frames(online)), score_clip(frames(offline)), info


def evaluate(clips: Sequence[PreparedClip], settings: TrackerSettings, reset_on_cut: bool = False,
             refine: RefineSettings | None = None) -> dict:
    """Pooled and per-match scores of one tracker over prepared clips."""
    per_clip = []
    for clip in clips:
        on, off, info = run_clip(clip, settings, reset_on_cut, refine)
        per_clip.append((clip, on, off, info))
    matches = sorted({c.match for c, *_ in per_clip})

    def pooled(rows) -> dict:
        return {"online": combine(r[1] for r in rows).summary(), "offline": combine(r[2] for r in rows).summary(),
                "tracks": int(sum(r[3]["tracks"] for r in rows)), "resets": int(sum(r[3]["resets"] for r in rows)),
                "jumps": {k: int(sum(r[3]["jumps"][k] for r in rows)) for k in rows[0][3]["jumps"]} if rows else {},
                "occlusions": ({k: int(sum(r[3]["occlusions"][k] for r in rows)) for k in rows[0][3]["occlusions"]}
                               if rows else {})}

    return {
        "settings": settings.as_dict(),
        "refine": refine.as_dict() if refine is not None else None,
        "reset_on_cut": reset_on_cut,
        "clips": len(per_clip),
        "all": pooled(per_clip),
        "matches": {m: pooled([r for r in per_clip if r[0].match == m]) for m in matches},
        "per_clip": {c.name: {"match": c.match, "offline": off.summary(), "online": on.summary(), **info}
                     for c, on, off, info in per_clip},
        "ms_per_frame": float(np.mean([r[3]["ms_per_frame"] for r in per_clip])) if per_clip else 0.0,
    }


HEADLINE = ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "Frag")


def format_row(name: str, summary: dict, extra: str = "") -> str:
    values = []
    for key in HEADLINE:
        v = summary[key]
        values.append(f"{v:>7d}" if isinstance(v, int) else f"{100 * v:7.2f}")
    return f"  {name:<22}" + "".join(values) + extra


def format_header() -> str:
    return f"  {'tracker':<22}" + "".join(f"{k:>7}" for k in HEADLINE)


def parse_settings(base, changes: Sequence[str]):
    """``key=value`` overrides of tracker (or refinement) settings."""
    updates = {}
    fields = base.__dataclass_fields__
    for change in changes:
        key, _, value = change.partition("=")
        key = key.strip()
        if key not in fields:
            raise ValueError(f"Unknown setting {key!r}.")
        kind = type(getattr(base, key))
        if value.lower() == "none":
            updates[key] = None
        elif key in ("kit_gate", "isolated_iou", "lost_proximity_cost") or kind is float:
            updates[key] = float(value)
        else:
            updates[key] = (value.lower() in ("1", "true", "yes")) if kind is bool else kind(value)
    return replace(base, **updates)


def add_arguments(parser) -> None:
    from .soccernet_gsr import DEFAULT_GSR

    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--clips", default="held-out",
                        help="'held-out' (valid clips the detector was not trained on), 'all', or names, comma-separated.")
    parser.add_argument("--trackers", default="bytetrack,botsort",
                        help=f"Comma-separated, from: {', '.join(VARIANTS)}.")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="Override a setting of every tracker, e.g. lost_s=2 high_threshold=0.6.")
    parser.add_argument("--reset-on-cut", action="store_true",
                        help="End every track where the camera motion cannot be estimated.")
    parser.add_argument("--build", action="store_true", help="Run the detector on clips not yet cached first.")
    parser.add_argument("--frames", type=int, default=None, help="With --build: the first N frames of each clip.")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--data", type=Path, default=DEFAULT_GSR)
    parser.add_argument("--device", default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--embeddings", action="store_true",
                        help="Build the detections' appearance features first where missing (needs the images).")
    parser.add_argument("--refine", nargs="*", default=None, metavar="KEY=VALUE",
                        help="Refine every tracker's tracks afterwards (tracking.refine); optional overrides.")
    parser.add_argument("--window", type=int, default=None,
                        help="Score independent runs of this many frames (the app tracks 201) instead of whole clips.")
    parser.add_argument("--reid-head", type=Path, default=None,
                        help="Project the appearance features with this re-identification head (reid_train).")
    parser.add_argument("--embed-every", type=int, default=1,
                        help="Use the appearance features of every Nth frame only (as the app embeds).")


def _clip_names(text: str, split: str) -> list[str] | None:
    if text == "all":
        return None
    if text == "held-out":
        if split != "valid":
            return None
        return held_out_clips()
    return [c.strip() for c in text.split(",") if c.strip()]


def main(args) -> int:
    clips = _clip_names(args.clips, args.split)
    if args.build:
        from .tracking_cache import build

        build(args.split, clips, args.frames, args.cache, args.data, args.device)
    cached = load_split(args.cache, args.split, clips)
    if not cached:
        print(f"No cached clips in {args.cache / args.split}; run with --build first.", file=sys.stderr)
        return 1
    if args.embeddings:
        build_embeddings(args.split, clips, args.cache, args.data, args.device)
    head = None
    if args.reid_head is not None:
        from ..tracking.reid_head import ReidHead

        head = ReidHead.load(args.reid_head)

    def features(name: str):
        raw = load_embeddings(args.cache, args.split, name)
        return raw if raw is None or head is None else head.apply(raw)

    prepared = [prepare(c, embeddings=features(c.name)) for c in cached]
    if args.embed_every > 1:
        prepared = [replace(c, embeddings=None if c.embeddings is None else [
            e if f % args.embed_every == 0 else np.zeros_like(e) for f, e in enumerate(c.embeddings)])
            for c in prepared]
    if args.window:
        prepared = [w for c in prepared for w in windows(c, args.window)]
    refine = None if args.refine is None else parse_settings(RefineSettings(), args.refine)
    frames = sum(len(c.boxes) for c in prepared)
    print(f"{args.split}: {len(prepared)} clips, {frames} frames, matches "
          f"{', '.join(sorted({c.match for c in prepared}))}; camera motion unknown in "
          f"{int(sum((~c.gmc_ok[1:]).sum() for c in prepared))} frames")
    report = {"split": args.split, "clips": [c.name for c in prepared], "frames": frames, "window": args.window,
              "trackers": {}}
    for name in [n.strip() for n in args.trackers.split(",") if n.strip()]:
        if name not in VARIANTS:
            print(f"Unknown tracker {name!r}; expected one of {', '.join(VARIANTS)}.", file=sys.stderr)
            return 2
        settings = parse_settings(VARIANTS[name], args.set)
        report["trackers"][name] = evaluate(prepared, settings, args.reset_on_cut, refine)
    for mode in ("offline", "online"):
        print(f"{mode} (people, all roles; offline jumps: same team / other team / official or keeper):")
        print(format_header())
        for name, r in report["trackers"].items():
            j, o = r["all"]["jumps"], r["all"]["occlusions"]
            extra = (f"   jumps {j['same_team']}/{j['other_team']}/{j['official_or_keeper']}"
                     f"   overlaps kept/swapped/changed {o['kept']}/{o['swapped']}/{o['changed']}"
                     f" (opponents {o['opponents_kept']}/{o['opponents_swapped']}/{o['opponents_changed']})"
                     f"   {r['ms_per_frame']:.1f} ms/frame") if mode == "offline" else ""
            print(format_row(name, r["all"][mode], extra))
        for match in sorted({c.match for c in prepared}):
            for name, r in report["trackers"].items():
                print(format_row(f"{name} (match {match})", r["matches"][match][mode]))
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0
