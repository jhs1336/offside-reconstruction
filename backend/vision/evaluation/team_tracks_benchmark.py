"""Benchmark the teams of tracked players, and what they do for the incident
frame, on SoccerNet GSR clips.

``team_benchmark`` chose the colours. This one scores the app's own classes
over the detector's boxes and the app's tracks (BoT-SORT and its second
pass), in windows of 200 frames as the app follows 8 s around an incident:

- **tracks**: every described observation's team
  (``teams.TrackColours.classify_tracks``), by three methods: ``smoothed``,
  the one used until 2026-12-26 (the colours averaged along the track over a
  second either side); ``colours``, the chain along the track on colours
  alone (no embeddings); and ``app``, with the classifier the clip teaches;
- **frames**: every tenth frame classified on its own, as the incident frame
  is (without its masks, which the cache does not have), and then with its
  teams settled by the tracks (``teams.settle_teams``): as the app does
  (``helped``), and as it did with ``smoothed`` tracks (``former``: close
  calls only).

Players are scored against the annotated team of the person they overlap,
under the better pairing of the two team numbers, per window or per frame.

``describe`` caches what the scores need (tracks, colours, embeddings and
annotations of every other frame) in ``data/reports/teams-cache``, from the
tracking cache with its embeddings (``player-tracking --embeddings``).

Command line: ``python -m backend.vision.evaluation team-tracks --split
valid``. Choices were made on the held-out ``valid`` clips; ``test`` is
scored once.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..detection.classes import DETECTION_CLASSES
from .soccernet_gsr import DEFAULT_GSR, GsrSplit, read_sequence
from .tracking_cache import DEFAULT_CACHE, embeddings_path, held_out_clips, load_embeddings, load_split

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TEAMS_CACHE = REPO_ROOT / "data" / "reports" / "teams-cache"
WINDOW = 200
STEP = 2
#: Of the described frames, every this many is taken for an incident frame.
INCIDENT_EVERY = 5
#: Players scoring at least this are shown in the app, and scored here.
SHOWN = 0.3081
PLAYER = DETECTION_CLASSES.index("player")
FPS = 25.0
METHODS = ("smoothed", "colours", "app")
FRAMES = ("alone", "former", "helped")


# --- describing the clips --------------------------------------------------------


def describe_clip(job: tuple[str, str, Path, Path, Path]) -> str:
    """One clip's observations, saved as ``<cache>/<split>/<clip>.npz``."""
    from scipy.optimize import linear_sum_assignment

    from ..detection.roles import covered_share
    from ..teams.colours import describe
    from ..tracking.appearance import DEFAULT_HEAD
    from ..tracking.matching import iou
    from ..tracking.refine import APP_REFINE, Refiner
    from ..tracking.reid_head import ReidHead
    from ..tracking.trackers import BOTSORT_TUNED, Tracker
    from .player_tracking_benchmark import prepare
    from .team_benchmark import _people_roles, _read_rgb

    split, name, data, tracking_cache, cache = job
    path = cache / split / f"{name}.npz"
    if path.is_file():
        return f"{name}: cached"
    start = time.perf_counter()
    (clip,) = load_split(tracking_cache, split, [name])
    clip_people = prepare(clip, embeddings=load_embeddings(tracking_cache, split, name))
    roles, scores = _people_roles(clip)
    head = ReidHead.load(DEFAULT_HEAD)
    n = len(clip_people.boxes)
    looks = [head.apply(e) if len(e) else np.zeros((0, head.out_dim), np.float32) for e in clip_people.embeddings]
    seen = [np.full(len(e), f % STEP == 0) for f, e in enumerate(looks)]
    tracks = [np.full(len(b), -1, np.int64) for b in clip_people.boxes]
    for first in range(0, n, WINDOW):
        last = min(n, first + WINDOW)
        tracker = Tracker(BOTSORT_TUNED, clip_people.fps)
        for f in range(first, last):
            tracker.update(clip_people.boxes[f], clip_people.scores[f], clip_people.kits[f], clip_people.kit_valid[f],
                           clip_people.gmc[f])
        found = [[(frame - 1, i) for frame, i in t.history] for t in tracker.finish()]
        found = Refiner(clip_people.boxes[first:last], looks[first:last], seen[first:last],
                        list(clip_people.gmc[first:last]), clip_people.fps, APP_REFINE, []).run(found)
        for k, rows in enumerate(found):
            for f, i in rows:
                tracks[first + f][i] = k + 1
    sequence = read_sequence(GsrSplit(data, split).folder / name)
    out: dict[str, list] = defaultdict(list)
    for f in range(0, n, STEP):
        boxes = clip_people.boxes[f]
        if not len(boxes):
            continue
        truth = np.full((2, len(boxes)), -1, np.int64)
        if len(clip_people.gt_boxes[f]):
            overlap = iou(boxes, clip_people.gt_boxes[f])
            for r, c in zip(*linear_sum_assignment(-overlap)):
                if overlap[r, c] >= 0.5:
                    truth[:, r] = clip_people.gt_team[f][c], clip_people.gt_class[f][c]
        colours = describe(_read_rgb(sequence[int(clip.frames[f])].path), boxes)
        for key, value in {
            "frame": np.full(len(boxes), f), "score": scores[f], "role": roles[f], "track": tracks[f],
            "covered": covered_share(boxes, scores[f] >= 0.3), "feature": colours.features, "valid": colours.valid,
            "look": looks[f].astype(np.float32), "team": truth[0], "truth_role": truth[1],
        }.items():
            out[key].append(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, match=clip.match, **{k: np.concatenate(v) for k, v in out.items()})
    return f"{name}: {time.perf_counter() - start:.0f} s"


def windows(path: Path) -> list[dict]:
    with np.load(path) as data:
        clip = {k: data[k] for k in data.files}
    match = str(clip.pop("match"))
    out = []
    for w in np.unique(clip["frame"] // WINDOW):
        rows = clip["frame"] // WINDOW == w
        if len(np.unique(clip["frame"][rows])) >= WINDOW / STEP / 2:
            out.append({k: v[rows] for k, v in clip.items()} | {"match": match, "name": f"{path.stem}@{w * WINDOW}"})
    return out


# --- scoring one window ------------------------------------------------------------


def _wrong(teams: np.ndarray, truth: np.ndarray, scored: np.ndarray) -> np.ndarray:
    """Who is in the wrong team, under the better pairing of the numbers."""
    given = scored & (teams >= 0)
    swapped = (teams[given] != truth[given]).sum() > given.sum() / 2
    return given & (teams != (1 - truth if swapped else truth))


def _classified(w: dict, embeddings: bool):
    """The window through the app's own class, and each observation's odds."""
    from ..teams import TrackColours

    colours, people = TrackColours(every=1), []
    votes: dict[int, np.ndarray] = {}
    for i in np.flatnonzero(w["track"] >= 0):
        t, f, key = int(w["track"][i]), int(w["frame"][i]), str(i)
        votes.setdefault(t, np.zeros(len(DETECTION_CLASSES)))[w["role"][i]] += w["score"][i]
        people.append(SimpleNamespace(track_id=t, frame_index=f,
                                      detection=SimpleNamespace(id=key, confidence=float(w["score"][i]))))
        if w["valid"][i]:
            colours._seen[(f, key)] = (w["feature"][i], np.zeros(3), float(w["covered"][i]))
        if embeddings:
            colours._looks[(f, key)] = w["look"][i]
    tracks = [SimpleNamespace(track_id=t, class_name=DETECTION_CLASSES[int(v.argmax())], mean_confidence=0.9)
              for t, v in votes.items()]
    result = colours.classify_tracks(SimpleNamespace(tracks=tracks, observations=people), fps=FPS)
    at = {(m.key, a.frame): a.odds for m in result.members for a in m.along or ()}
    return result, np.array([at.get((str(t), int(f)), 0.0) for t, f in zip(w["track"], w["frame"])])


def _smoothed(w: dict) -> np.ndarray:
    """The former method: positive for team 0."""
    from ..teams import fit_teams

    player = w["role"] == PLAYER
    fit = fit_teams(w["feature"], w["valid"], player & (w["score"] >= 0.3) & (w["covered"] <= 0.3), player)
    lean = np.zeros(len(player)) if fit.centres is None else np.nan_to_num(fit.distances[:, 1] - fit.distances[:, 0])
    out = lean.copy()
    for t in np.unique(w["track"][w["track"] >= 0]):
        rows = np.flatnonzero((w["track"] == t) & w["valid"])
        near = np.abs(w["frame"][rows][:, None] - w["frame"][rows][None]) <= FPS
        out[rows] = (near * lean[rows]).sum(1) / np.maximum(near.sum(1), 1)
    return np.where(player, out, 0)


def _as_before(result, w: dict, says: np.ndarray):
    """``result`` with the former method's teams, as it was kept: without odds."""
    from ..teams.assign import _runs
    from ..teams.classify import DEFAULT_TEAMS

    members = []
    for m in result.members:
        rows = np.flatnonzero((w["track"] == int(m.key)) & w["valid"])
        rows = rows[np.argsort(w["frame"][rows], kind="stable")]
        if m.automatic_team is None or not len(rows):
            members.append(m)
            continue
        teams = np.where(says[rows] > 0, 0, 1)
        segments, team = _runs(w["frame"][rows], teams), int(np.bincount(teams, minlength=2).argmax())
        members.append(m.model_copy(update={
            "team": team, "automatic_team": team, "segments": segments, "chance": None, "along": None,
            "uncertain": len(segments) > 1 or (m.margin or 0.0) < DEFAULT_TEAMS.uncertain_margin}))
    return result.model_copy(update={"members": members})


def score_window(w: dict) -> dict:
    from ..teams import Candidate, classify, settle_teams

    player = (w["team"] >= 0) & (w["truth_role"] == PLAYER) & (w["score"] >= SHOWN)
    out: dict = {"name": w["name"], "match": w["match"], "tracks": {}, "frames": {}}
    result, odds = _classified(w, True)
    smoothed = _smoothed(w)
    former = _as_before(result, w, smoothed)
    for method, says in (("smoothed", smoothed), ("colours", _classified(w, False)[1]), ("app", odds)):
        teams = np.where(says == 0, -1, np.where(says > 0, 0, 1))
        wrong = _wrong(teams, w["team"], player)
        out["tracks"][method] = [int(player.sum()), int(wrong.sum()), int((player & (teams < 0)).sum()),
                                 len(np.unique(w["frame"][player])), len(np.unique(w["frame"][wrong]))]
        if method == "app":
            given = player & (teams >= 0)
            out["odds"] = np.stack([np.abs(odds[given]), ~wrong[given]], 1)

    # Every tenth frame as the incident frame.
    tally = {k: np.zeros(7, np.int64) for k in FRAMES}
    margins = []
    for f in np.unique(w["frame"])[::INCIDENT_EVERY]:
        rows = np.flatnonzero((w["frame"] == f) & (w["score"] >= SHOWN))
        truth, scored = w["team"][rows], player[rows]
        if not scored.any():
            continue
        frame = classify([Candidate(key=str(i), class_name=DETECTION_CLASSES[int(w["role"][i])],
                                    confidence=float(w["score"][i]), feature=w["feature"][i] if w["valid"][i] else None,
                                    covered=float(w["covered"][i])) for i in rows])
        on = {str(i): int(w["track"][i]) for i in rows if w["track"][i] >= 0}
        for name, by in (("alone", {}), ("former", settle_teams(frame, former, on, int(f))),
                         ("helped", settle_teams(frame, result, on, int(f)))):
            teams = np.array([by[m.key].team if m.key in by else -1 if m.team is None else m.team for m in frame.members])
            check = np.array([not by[m.key].sure if m.key in by else m.uncertain for m in frame.members])
            wrong = _wrong(teams, truth, scored)
            tally[name] += [scored.sum(), wrong.sum(), (scored & (teams < 0)).sum(), 1, wrong.any(),
                            (scored & check).sum(), (wrong & ~check).sum()]
            if name == "alone":
                margins += [(m.margin, not bad) for m, bad, s in zip(frame.members, wrong, scored) if s and m.margin is not None]
    out["frames"] = {k: v.tolist() for k, v in tally.items()}
    out["margins"] = margins
    return out


# --- the command ----------------------------------------------------------------------


def _table(values: np.ndarray, edges: tuple[float, ...]) -> list[dict]:
    out = []
    for low, high in zip(edges[:-1], edges[1:]):
        rows = values[(values[:, 0] >= low) & (values[:, 0] < high)]
        out.append({"from": low, "to": high, "players": len(rows), "right": float(rows[:, 1].mean()) if len(rows) else None})
    return out


def add_arguments(parser) -> None:
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--clips", default=None, help="Names, comma-separated (default: valid's held-out clips, all of test).")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data", type=Path, default=DEFAULT_GSR)
    parser.add_argument("--tracking-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--cache", type=Path, default=DEFAULT_TEAMS_CACHE)
    parser.add_argument("--report", type=Path, default=None)


def main(args) -> int:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # the workers', which start after this
    names = ([c.strip() for c in args.clips.split(",") if c.strip()] if args.clips
             else held_out_clips() if args.split == "valid"
             else sorted(p.stem for p in (args.tracking_cache / args.split).glob("*.json")))
    names = [n for n in names if embeddings_path(args.tracking_cache, args.split, n).is_file()]
    if not names:
        print("No clips with cached embeddings: run player-tracking --embeddings first.", file=sys.stderr)
        return 1
    start = time.perf_counter()
    with Pool(args.workers) as pool:
        for line in pool.imap(describe_clip, [(args.split, n, args.data, args.tracking_cache, args.cache) for n in names]):
            if not line.endswith("cached"):
                print(f"  {line}", file=sys.stderr, flush=True)
        jobs = [w for n in names for w in windows(args.cache / args.split / f"{n}.npz")]
        results = list(pool.imap(score_window, jobs, chunksize=2))
    matches = sorted({r["match"] for r in results})
    report: dict = {"split": args.split, "clips": names, "windows": len(results), "tracks": {}, "frames": {}}
    print(f"{args.split}: {len(names)} clips, {len(results)} windows, {time.perf_counter() - start:.0f} s")
    print(f"{'tracks':<10} {'right%':>7} {'wrong':>6} {'none':>5} {'frames with an error%':>22}  wrong by match")
    for method in METHODS:
        rows = np.array([r["tracks"][method] for r in results])
        n, wrong, none, frames, bad = rows.sum(0)
        by = {m: int(sum(r["tracks"][method][1] for r in results if r["match"] == m)) for m in matches}
        report["tracks"][method] = {"players": int(n), "wrong": int(wrong), "none": int(none),
                                    "right": 1 - (wrong + none) / n, "frames_with_error": bad / frames, "wrong_by_match": by}
        print(f"{method:<10} {100 * (1 - (wrong + none) / n):7.2f} {wrong:6d} {none:5d} {100 * bad / frames:22.1f}  {by}")
    print(f"{'frame':<10} {'right%':>7} {'wrong':>6} {'none':>5} {'frames with an error%':>22} {'to check':>9} {'wrong, not marked':>18}")
    for name in FRAMES:
        n, wrong, none, frames, bad, check, silent = np.array([r["frames"][name] for r in results]).sum(0)
        report["frames"][name] = {"players": int(n), "wrong": int(wrong), "none": int(none),
                                  "right": 1 - (wrong + none) / n, "frames_with_error": bad / frames,
                                  "to_check": int(check), "wrong_not_marked": int(silent)}
        print(f"{name:<10} {100 * (1 - (wrong + none) / n):7.2f} {wrong:6d} {none:5d} {100 * bad / frames:22.1f} {check:9d} {silent:18d}")
    report["odds"] = _table(np.concatenate([r["odds"] for r in results]), (0, 1, 2, 4, 6, 8, 12, 16, 99))
    report["margins"] = _table(np.array([m for r in results for m in r["margins"]], np.float64),
                               (0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.01))
    for key, title in (("odds", "log-odds of a track's team"), ("margins", "a frame's margin")):
        print(f"right, by {title}: " + ", ".join(
            f"{r['from']}-{r['to']}: {100 * r['right']:.1f}% of {r['players']}" for r in report[key] if r["players"]))
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0
