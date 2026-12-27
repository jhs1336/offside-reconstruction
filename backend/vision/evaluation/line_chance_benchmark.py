"""Check the chance that the offside line is at the right person
(``quality.line``) on SoccerNet GSR clips.

Every tenth frame of the clips of ``team_tracks_benchmark`` is taken as an
incident frame. The second-last opponent *in view* is found twice: from the
annotated players, and from the app's detections with the app's teams (settled
by the tracks), a goalkeeper belonging to the goal they are nearer. Both are
measured with the annotated pitch positions, so that only who is taken for
whom can differ, and not where anyone stands. The line is right when the two
are within ``TOLERANCE_M``; the predicted chance should be how often it is.

Detections that match nobody are placed with the frame's own mapping, fitted to
the annotated people's feet. Left out: frames with fewer than two annotated
opponents in view, or with their second-last in the other half.

``--unseen`` measures something else, from the annotations alone: how often a
defending player other than the goalkeeper is out of the picture and nearer the
goal than the line, by the share in view of the pitch behind it. Whoever the
camera shows within ``UNSEEN_FRAMES`` is taken to stand where they were seen
nearest in time.

Command line: ``python -m backend.vision.evaluation line-chance --split valid``.
The rates it prints for missed opponents and unsure teams are the constants in
``quality.scores`` and ``teams.along``; they were read off ``valid``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..detection.classes import DETECTION_CLASSES
from .soccernet_gsr import DEFAULT_GSR, GsrSplit, read_sequence
from .team_tracks_benchmark import DEFAULT_TEAMS_CACHE, INCIDENT_EVERY, PLAYER, SHOWN, _classified, windows
from .tracking_cache import DEFAULT_CACHE, load_split

KEEPER = DETECTION_CLASSES.index("goalkeeper")
HALF_M = 52.5
OUTSIDE_M = 0.5
#: Two lines this near are the same: about the ± of a good answer.
TOLERANCE_M = 0.5
UNSEEN_FRAMES = 50


def _mapping(boxes: np.ndarray, pitch: np.ndarray):
    """From the bottom of a box to the pitch, by the frame's annotations."""
    import cv2

    if len(boxes) < 5:
        return None
    feet = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
    h, _ = cv2.findHomography(feet.astype(np.float64), pitch.astype(np.float64), cv2.RANSAC, 1.0)
    return h


def _place(h, box) -> tuple[float, float]:
    p = h @ np.array([(box[0] + box[2]) / 2, box[3], 1.0])
    return (float(p[0] / p[2]), float(p[1] / p[2])) if abs(p[2]) > 1e-9 else (np.nan, np.nan)


def score_clip(job) -> dict:
    from scipy.optimize import linear_sum_assignment

    from ..quality import scores
    from ..quality.line import Someone, line_at, mistakes, nobody_missed
    from ..teams import Candidate, chance_of, classify, settle_teams
    from ..tracking.matching import iou
    from .player_tracking_benchmark import prepare

    split, path, data, tracking_cache = job
    (clip,) = load_split(tracking_cache, split, [path.stem])
    boxes_of = prepare(clip).boxes
    sequence = read_sequence(GsrSplit(data, split).folder / path.stem)
    rows, missed, unsure, shown = [], [], [], []
    for w in windows(path):
        result, _ = _classified(w, True)
        for f in np.unique(w["frame"])[::INCIDENT_EVERY]:
            frame = sequence[int(clip.frames[f])]
            truth = [b for b in frame.boxes if b.class_name in ("player", "goalkeeper") and b.team and b.pitch is not None]
            anyone = [b for b in frame.boxes if b.class_name != "ball" and b.pitch is not None]
            if len(truth) < 4:
                continue
            h = _mapping(np.array([b.as_list() for b in anyone]), np.array([b.pitch for b in anyone]))
            all_rows = np.flatnonzero(w["frame"] == f)
            boxes, kept = boxes_of[f], w["score"][all_rows] >= SHOWN
            at, boxes = all_rows[kept], boxes[kept]
            if h is None or not len(at):
                continue
            overlap = iou(boxes, np.array([b.as_list() for b in anyone]))
            match = {int(r): int(c) for r, c in zip(*linear_sum_assignment(-overlap)) if overlap[r, c] >= 0.3}
            shown += [(float(w["score"][i]), k in match and anyone[match[k]].class_name in ("player", "goalkeeper"))
                      for k, i in enumerate(at) if w["role"][i] in (PLAYER, KEEPER)]
            members = classify([Candidate(key=str(i), class_name=DETECTION_CLASSES[int(w["role"][i])],
                                          confidence=float(w["score"][i]), feature=w["feature"][i] if w["valid"][i] else None,
                                          covered=float(w["covered"][i])) for i in at]).model_copy()
            settled = settle_teams(members, result, {str(i): int(w["track"][i]) for i in at if w["track"][i] >= 0}, int(f))
            team = [settled[m.key].team if m.key in settled else m.team for m in members.members]
            # Which number is which side, as the user sees it: by the colours.
            sides = [(t, anyone[match[k]].team == "right") for k, t in enumerate(team)
                     if t is not None and k in match and anyone[match[k]].team]
            if not sides:
                continue
            flip = sum(t == r for t, r in sides) < len(sides) / 2
            for k, m in enumerate(members.members):
                s = settled.get(m.key)
                if s is not None and not s.sure and k in match and anyone[match[k]].team and anyone[match[k]].class_name == "player":
                    unsure.append((m.uncertain, ((s.team == 1) != flip) == (anyone[match[k]].team == "right")))
            places = [anyone[match[k]].pitch if k in match else _place(h, boxes[k]) for k in range(len(at))]
            for right in (False, True):  # the team that defends
                sign = 1 if right else -1
                real = sorted((min(sign * b.pitch[0], HALF_M), k) for k, b in enumerate(truth) if (b.team == "right") == right)[::-1]
                if len(real) < 2 or real[1][0] < 0:
                    continue
                found = {id(anyone[c]) for c in match.values()}
                for _, k in real[:2]:
                    b = truth[k].as_list()
                    missed.append(((b[3] - b[1]) / clip_height(frame), id(truth[k]) not in found))
                people = []
                for k, m in enumerate(members.members):
                    x, z = places[k]
                    role = int(w["role"][at[k]])
                    if role not in (PLAYER, KEEPER) or not np.isfinite(x):
                        continue
                    if role == PLAYER and (abs(x) > HALF_M + OUTSIDE_M or abs(z) > 34 + OUTSIDE_M):
                        continue
                    if role == KEEPER:
                        ours, sure = sign * x > 0, 1.0
                    elif team[k] is None:
                        continue
                    else:
                        ours, sure = ((team[k] == 1) != flip) == right, chance_of(m, settled.get(m.key)) or 0.5
                    people.append(Someone(m.key, min(sign * x, HALF_M), ours, scores.detected(float(w["score"][at[k]])), sure))
                line = line_at([p.x for p in people if p.opponent], 0, None)
                if line is None:
                    rows.append((0.0, False, "none"))
                    continue
                tall = np.median([(boxes[k][3] - boxes[k][1]) for k in range(len(at))]) / clip_height(frame)
                wrong = mistakes(people, 0, None, lambda by: by is None or abs(by) > TOLERANCE_M)
                chance = float(np.prod([m.right for m in wrong])) * nobody_missed(scores.found(float(tall)), 0)
                weakest = min([m.right for m in wrong], default=1.0)
                rows.append((chance, abs(line - real[1][0]) <= TOLERANCE_M, weakest))
    return {"rows": rows, "missed": missed, "unsure": unsure, "shown": shown, "match": clip.match}


def clip_height(frame) -> int:
    return 1080


def _share_in_view(anyone: list, line: float, sign: int) -> float:
    """Of the pitch between the line and the goal line."""
    h = _mapping(np.array([b.as_list() for b in anyone]).reshape(-1, 4), np.array([b.pitch for b in anyone]).reshape(-1, 2))
    if h is None or abs(np.linalg.det(h)) < 1e-15:
        return np.nan
    back = np.linalg.inv(h)
    x, z = np.meshgrid(np.linspace(line, HALF_M, 12), np.linspace(-34, 34, 15))
    p = back @ np.stack([sign * x.ravel(), z.ravel(), np.ones(x.size)])
    front = (back @ np.array([*anyone[0].pitch, 1.0]))[2]
    u, v = p[0] / p[2], p[1] / p[2]
    return float(((p[2] * front > 0) & (u >= 0) & (u < 1920) & (v >= 0) & (v < 1080)).mean())


def unseen_in_clip(folder: Path) -> list[tuple[float, bool]]:
    sequence = read_sequence(folder)
    paths: dict[int, tuple[str, str, dict]] = {}
    for f, frame in enumerate(sequence):
        for b in frame.boxes:
            if b.class_name in ("player", "goalkeeper") and b.team and b.pitch is not None and b.track_id is not None:
                paths.setdefault(b.track_id, (b.team, b.class_name, {}))[2][f] = b.pitch[0]
    out = []
    for f in range(UNSEEN_FRAMES, len(sequence) - UNSEEN_FRAMES, 10):
        anyone = [b for b in sequence[f].boxes if b.class_name != "ball" and b.pitch is not None]
        for team, sign in (("left", -1), ("right", 1)):
            seen, away = [], []
            for side, role, path in paths.values():
                if side != team:
                    continue
                if f in path:
                    seen.append((sign * path[f], role))
                elif role == "player" and (near := [g for g in path if abs(g - f) <= UNSEEN_FRAMES]):
                    away.append(sign * path[min(near, key=lambda g: abs(g - f))])
            if len(seen) < 2:
                continue
            # Without the goalkeeper in view, the last one in view is the second-last.
            line = sorted((x for x, _ in seen), reverse=True)[int(any(r == "goalkeeper" for _, r in seen))]
            if line >= 0 and np.isfinite(share := _share_in_view(anyone, line, sign)):
                out.append((share, any(x > line + TOLERANCE_M for x in away)))
    return out


def add_arguments(parser) -> None:
    parser.add_argument("--unseen", action="store_true", help="How often a defender out of the picture is nearer the goal.")
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--data", type=Path, default=DEFAULT_GSR)
    parser.add_argument("--tracking-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--cache", type=Path, default=DEFAULT_TEAMS_CACHE)
    parser.add_argument("--report", type=Path, default=None)


def main(args) -> int:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if args.unseen:
        with Pool(args.workers) as pool:
            rows = np.array([x for c in pool.imap(unseen_in_clip, GsrSplit(args.data, args.split).sequences(), chunksize=2) for x in c], np.float64)
        for low, high in ((0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)):
            at = rows[(rows[:, 0] >= low) & (rows[:, 0] < high), 1]
            if len(at):
                print(f"{low}-{high} of the pitch behind the line in view: {len(at)} frames, someone unseen is nearer in {100 * at.mean():.1f}%")
        return 0
    paths = sorted((args.cache / args.split).glob("*.npz"))
    if not paths:
        print("Nothing described: run team-tracks first.", file=sys.stderr)
        return 1
    start = time.perf_counter()
    with Pool(args.workers) as pool:
        clips = pool.map(score_clip, [(args.split, p, args.data, args.tracking_cache) for p in paths], chunksize=1)
    rows = [r for c in clips for r in c["rows"]]
    chance, right = np.array([r[0] for r in rows]), np.array([r[1] for r in rows], bool)
    weakest = np.array([0.0 if r[2] == "none" else r[2] for r in rows])
    print(f"{args.split}: {len(paths)} clips, {len(rows)} lines, {time.perf_counter() - start:.0f} s; right {100 * right.mean():.1f}%, "
          f"predicted {100 * chance.mean():.1f}%")
    report: dict = {"split": args.split, "lines": len(rows), "right": float(right.mean()), "predicted": float(chance.mean()), "bins": []}
    for low, high in ((0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 1.01)):
        at = (chance >= low) & (chance < high)
        if at.any():
            report["bins"].append({"from": low, "to": high, "lines": int(at.sum()), "predicted": float(chance[at].mean()), "right": float(right[at].mean())})
            print(f"  said {low}-{high}: {at.sum():5d} lines, predicted {100 * chance[at].mean():5.1f}%, right {100 * right[at].mean():5.1f}%")

    def auc(score: np.ndarray) -> float:
        """How often a right line scores higher than a wrong one."""
        ranks = np.searchsorted(np.sort(score), score, "left") + np.searchsorted(np.sort(score), score, "right")
        n = right.sum()
        return float((ranks[right].sum() / 2 + n / 2 - n * (n + 1) / 2) / max(n * (~right).sum(), 1))

    report |= {"auc_all": auc(chance), "auc_weakest": auc(weakest)}
    print(f"tells right from wrong lines: all mistakes together {report['auc_all']:.3f}, the weakest alone {report['auc_weakest']:.3f}")
    m = np.array([x for c in clips for x in c["missed"]], np.float64)
    print("missed, of the last two opponents, by height:", ", ".join(
        f"{a}-{b}: {100 * m[s, 1].mean():.1f}% of {s.sum()}" for a, b in ((0, 0.05), (0.05, 0.07), (0.07, 0.09), (0.09, 0.12), (0.12, 1))
        if (s := (m[:, 0] >= a) & (m[:, 0] < b)).any()))
    d = np.array([x for c in clips for x in c["shown"]], np.float64)
    print("someone shown as a player or goalkeeper is one, by score:", ", ".join(
        f"{a}-{b}: {100 * d[s, 1].mean():.1f}% of {s.sum()}" for a, b in ((0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01))
        if (s := (d[:, 0] >= a) & (d[:, 0] < b)).any()))
    u = np.array([x for c in clips for x in c["unsure"]], bool).reshape(-1, 2)
    print("a team left to check is right:", ", ".join(
        f"{name} {100 * u[s, 1].mean():.0f}% of {s.sum()}" for name, s in (("frame unsure", u[:, 0]), ("frame and track disagree", ~u[:, 0])) if s.any()))
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0
