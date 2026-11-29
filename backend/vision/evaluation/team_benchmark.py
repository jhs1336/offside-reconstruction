"""Benchmark team classification on SoccerNet GSR clips.

GSR labels every player and goalkeeper with a team (``left`` or
``right``), so the clothing-colour clustering (``backend.vision.teams``)
can be scored person by person. Team numbers from clustering are
arbitrary, so each frame (or, for tracks, each window) is scored under
whichever pairing of clusters to teams agrees best, as the user sees it:
two kits, "team A" and "team B".

Three kinds of boxes:

- ``gt``: the annotated boxes and roles, which measures the colours and
  the clustering alone (any split; images are read from the GSR folder);
- ``detections``: the detector's boxes and roles as the app gets them,
  from the tracking cache (``tracking_cache``, ``valid`` and ``test``),
  duplicates merged; each detection takes the team of the annotated person
  it overlaps (IoU at least 0.5), and only those are scored;
- ``masks``: the app's detector run here with its segmentation masks, as
  for the incident frame, on every ``step``-th frame; the default colours
  are compared with (``mask``) and without (``box``) the masks.

Four ways of pooling (``--poolings``):

- ``frame``: each sampled frame on its own, as for the incident frame;
- ``track``: windows of ``window`` frames (the app tracks 8 s around an
  incident); each track's features are averaged over its sampled frames
  and the tracks are clustered, so a person keeps one team. With ``gt``
  boxes, tracks are the annotated identities; with ``detections``, the
  app's tracker (BoT-SORT, tuned) runs over each window;
- ``window``: the two kits fitted once on every observation of the
  window, each observation then given the nearer kit on its own, so the
  team numbers hold through the window but a track's identity switch
  cannot carry one player's team to another;
- ``smooth``: as ``window``, with each observation's kit distances
  averaged along its track over ``half`` frames either side.

Several colour descriptors (``VARIANTS``) are scored on the same frames.
Also measured: how well the margin flags errors, how far apart the two
kits are when one or two teams are in view, and (``gt`` only) rules for a
goalkeeper's team, whose kit matches neither team.

Choices are made on ``train`` (``gt``) and the held-out ``valid`` clips,
then ``test`` is scored once. A split has three matches, so results are
given per match too.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from ..detection.classes import DETECTION_CLASSES
from ..detection.roles import covered_share
from ..teams.classify import TeamSettings, fit_teams
from ..teams.colours import ColourSettings, describe, grass_colour
from .soccernet_gsr import DEFAULT_GSR, GsrSplit, read_sequence
from .tracking_cache import DEFAULT_CACHE, TEAMS, held_out_clips, load_split

PLAYER = DETECTION_CLASSES.index("player")
GOALKEEPER = DETECTION_CLASSES.index("goalkeeper")
PERSON_CODES = [DETECTION_CLASSES.index(c) for c in ("player", "goalkeeper", "referee", "other_person", "person")]

_BASE = ColourSettings(space="hue_value")
#: Colour descriptors compared (the default, ``teams.colours``, is
#: ``hue``). ``hue-grass_hue`` is the kit check's descriptor
#: (``detection.kit``).
VARIANTS: dict[str, ColourSettings] = {
    "hue": replace(_BASE, space="hue"),
    "hue_value": _BASE,
    "rgb": replace(_BASE, space="rgb"),
    "hue_value-shirt": replace(_BASE, regions=((0.15, 0.50, 1.0),)),
    "hue_value-upper": replace(_BASE, regions=((0.10, 0.45, 0.65), (0.45, 0.70, 0.35))),
    "hue_value-wide": replace(_BASE, columns=(0.1, 0.9)),
    "hue_value-narrow": replace(_BASE, columns=(0.3, 0.7)),
    "hue_value-grass_hue": replace(_BASE, grass="hue"),
    "hue_value-no_grass": replace(_BASE, grass="none"),
    "hue-grass_hue": replace(_BASE, space="hue", grass="hue"),
    "rgb-no_grass": replace(_BASE, space="rgb", grass="none"),
}
#: Fitting uses people at least this confident and at most this hidden.
FIT_CONFIDENCE = 0.3
FIT_MAX_COVERED = 0.3


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Cannot read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


@dataclass
class FramePeople:
    """The people of one sampled frame."""

    position: int
    boxes: np.ndarray  # (P, 4)
    role: np.ndarray  # (P,) class index: annotated, or the detector's
    confidence: np.ndarray  # (P,)
    gt_team: np.ndarray  # (P,) 0/1, -1 for none or unmatched
    gt_class: np.ndarray  # (P,) annotated class, -1 unmatched
    track: np.ndarray  # (P,) track ID (annotated or tracker), -1 for none
    pitch: np.ndarray  # (P, 2) annotated pitch position of the feet, nan for none
    covered: np.ndarray  # (P,)
    features: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)


@dataclass
class ClipPeople:
    name: str
    match: str
    frames: list[FramePeople]


def _features(rgb: np.ndarray, boxes: np.ndarray, variants: dict[str, ColourSettings]) -> dict:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    grass = {rule: grass_colour(hsv, replace(_BASE, grass=rule)) for rule in {s.grass for s in variants.values()}}
    out = {}
    for name, settings in variants.items():
        c = describe(rgb, boxes, settings=settings, hsv=hsv, grass=grass[settings.grass])
        out[name] = (c.features, c.valid)
    return out


def gt_clip(folder: Path, step: int, variants: dict[str, ColourSettings], max_frames: int | None) -> ClipPeople:
    info = json.loads((folder / "Labels-GameState.json").read_text(encoding="utf-8")).get("info", {})
    frames = read_sequence(folder)[:max_frames]
    out = []
    for position, frame in enumerate(frames):
        if position % step:
            continue
        people = [b for b in frame.boxes if b.class_name != "ball"]
        boxes = np.array([b.as_list() for b in people], np.float64).reshape(-1, 4)
        role = np.array([DETECTION_CLASSES.index(b.class_name) for b in people], np.int64)
        p = FramePeople(
            position=position, boxes=boxes, role=role, confidence=np.ones(len(people)),
            gt_team=np.array([TEAMS.get(b.team or "", -1) for b in people], np.int64),
            gt_class=role.copy(),
            track=np.array([-1 if b.track_id is None else int(b.track_id) for b in people], np.int64),
            pitch=np.array([b.pitch if b.pitch is not None else (np.nan, np.nan) for b in people],
                           np.float64).reshape(-1, 2),
            covered=covered_share(boxes, np.ones(len(people), bool)))
        if len(people):
            p.features = _features(_read_rgb(frame.path), boxes, variants)
        out.append(p)
    return ClipPeople(folder.name, str(info.get("game_id", folder.name)), out)


def detection_clips(split: str, clips: list[str] | None, data: Path, cache: Path, step: int, window: int,
                    variants: dict[str, ColourSettings], max_frames: int | None, workers: int) -> list[ClipPeople]:
    """People of the cached detections, with the tracker's IDs per window."""
    from scipy.optimize import linear_sum_assignment

    from ..tracking.matching import iou
    from ..tracking.trackers import BOTSORT_TUNED, Tracker
    from .player_tracking_benchmark import prepare

    cached = load_split(cache, split, clips)
    folder = GsrSplit(data, split).folder

    def one(clip) -> ClipPeople:
        prepared = prepare(clip)
        n = len(prepared.boxes) if max_frames is None else min(max_frames, len(prepared.boxes))
        # The cache keeps the classes too; ``prepare`` keeps people only, in order.
        roles, confidences = _people_roles(clip)
        track_ids: list[np.ndarray] = [np.full(len(b), -1, np.int64) for b in prepared.boxes]
        for start in range(0, n, window):
            tracker = Tracker(BOTSORT_TUNED, prepared.fps)
            end = min(n, start + window)
            for f in range(start, end):
                tracker.update(prepared.boxes[f], prepared.scores[f], prepared.kits[f], prepared.kit_valid[f],
                               prepared.gmc[f])
            for t in tracker.finish():
                for frame, index in t.history:
                    track_ids[start + frame - 1][index] = (start // window) * 100000 + t.id
        sequence = read_sequence(folder / clip.name)
        out = []
        for f in range(0, n, step):
            boxes = prepared.boxes[f]
            gt_team = np.full(len(boxes), -1, np.int64)
            gt_class = np.full(len(boxes), -1, np.int64)
            if len(boxes) and len(prepared.gt_boxes[f]):
                overlap = iou(boxes, prepared.gt_boxes[f])
                rows, cols = linear_sum_assignment(-overlap)
                for r, c in zip(rows, cols):
                    if overlap[r, c] >= 0.5:
                        gt_team[r] = prepared.gt_team[f][c]
                        gt_class[r] = prepared.gt_class[f][c]
            p = FramePeople(position=f, boxes=boxes, role=roles[f], confidence=confidences[f], gt_team=gt_team,
                            gt_class=gt_class, track=track_ids[f], pitch=np.full((len(boxes), 2), np.nan),
                            covered=covered_share(boxes, confidences[f] >= FIT_CONFIDENCE))
            if len(boxes):
                p.features = _features(_read_rgb(sequence[int(clip.frames[f])].path), boxes, variants)
            out.append(p)
        return ClipPeople(clip.name, clip.match, out)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, cached))


def mask_clips(split: str, clips: list[str] | None, data: Path, step: int, max_frames: int | None,
               device: str | None) -> list[ClipPeople]:
    """Detect with masks and describe each person with and without them."""
    from scipy.optimize import linear_sum_assignment

    from ..detection import PERSON_CLASSES, RFDetrDetector, decode_mask, default_settings
    from ..tracking.matching import iou

    detector = RFDetrDetector(default_settings(device))
    folders = GsrSplit(data, split).sequences()
    if clips is not None:
        folders = [f for f in folders if f.name in clips]
    info = {f.name: json.loads((f / "Labels-GameState.json").read_text(encoding="utf-8")).get("info", {})
            for f in folders}
    out = []
    for n, folder in enumerate(folders):
        frames = []
        for position, frame in enumerate(read_sequence(folder)[:max_frames]):
            if position % step:
                continue
            rgb = _read_rgb(frame.path)
            people = [d for d in detector.detect(rgb).detections if d.class_name in PERSON_CLASSES]
            boxes = np.array([d.box.as_list() for d in people], np.float64).reshape(-1, 4)
            gt = [b for b in frame.boxes if b.class_name != "ball"]
            gt_team = np.full(len(people), -1, np.int64)
            gt_class = np.full(len(people), -1, np.int64)
            if people and gt:
                overlap = iou(boxes, np.array([b.as_list() for b in gt]))
                for r, c in zip(*linear_sum_assignment(-overlap)):
                    if overlap[r, c] >= 0.5:
                        gt_team[r] = TEAMS.get(gt[c].team or "", -1)
                        gt_class[r] = DETECTION_CLASSES.index(gt[c].class_name)
            confidence = np.array([d.confidence for d in people], np.float64)
            p = FramePeople(position=position, boxes=boxes,
                            role=np.array([DETECTION_CLASSES.index(d.class_name) for d in people], np.int64),
                            confidence=confidence, gt_team=gt_team, gt_class=gt_class,
                            track=np.full(len(people), -1, np.int64), pitch=np.full((len(people), 2), np.nan),
                            covered=covered_share(boxes, confidence >= FIT_CONFIDENCE))
            if people:
                masks = [None if d.mask is None else decode_mask(d.mask) for d in people]
                plain = describe(rgb, boxes)  # the default colours
                masked = describe(rgb, boxes, masks)
                p.features = {"box": (plain.features, plain.valid), "mask": (masked.features, masked.valid)}
                p.masked = int(masked.masked.sum())  # type: ignore[attr-defined]
            frames.append(p)
        out.append(ClipPeople(folder.name, str(info[folder.name].get("game_id", folder.name)), frames))
        print(f"  {n + 1}/{len(folders)} {folder.name}", file=sys.stderr, flush=True)
    return out


def _people_roles(clip) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per frame, the class and score of each person as ``prepare`` keeps them."""
    from ..detection.classes import PERSON_CLASSES
    from ..detection.duplicates import merge_duplicates
    from ..detection.models import BoundingBox, Detection

    roles, confidences = [], []
    by_frame = np.searchsorted(clip.det_frame, np.arange(len(clip.frames) + 1))
    for f in range(len(clip.frames)):
        rows = np.arange(by_frame[f], by_frame[f + 1])
        detections = [
            Detection(id=str(r), class_name=DETECTION_CLASSES[clip.det_class[r]],
                      confidence=float(np.clip(clip.det_confidence[r], 0, 1)), model_label="",
                      box=BoundingBox(x_min=float(clip.det_box[r, 0]), y_min=float(clip.det_box[r, 1]),
                                      x_max=float(clip.det_box[r, 2]), y_max=float(clip.det_box[r, 3])),
                      class_scores={c: float(v) for c, v in zip(DETECTION_CLASSES, clip.det_scores[r]) if v > 0})
            for r in rows]
        people = [d for d in merge_duplicates(detections, 0.6) if d.class_name in PERSON_CLASSES]
        roles.append(np.array([DETECTION_CLASSES.index(d.class_name) for d in people], np.int64))
        confidences.append(np.array([d.confidence for d in people], np.float64))
    return roles, confidences


# --- scoring -----------------------------------------------------------------


@dataclass
class Tally:
    correct: int = 0
    scored: int = 0
    frames: int = 0
    frames_wrong: int = 0
    #: Annotated non-players (goalkeepers, referees, others) given a team.
    non_players_teamed: int = 0
    non_players: int = 0
    unassigned_players: int = 0
    margins: list = field(default_factory=list)  # (margin, correct)
    separations: list = field(default_factory=list)  # (separation, teams in view)

    def add(self, other: Tally) -> None:
        for k in ("correct", "scored", "frames", "frames_wrong", "non_players_teamed", "non_players",
                  "unassigned_players"):
            setattr(self, k, getattr(self, k) + getattr(other, k))
        self.margins += other.margins
        self.separations += other.separations

    def summary(self, uncertain: float) -> dict:
        m = np.array(self.margins, np.float64).reshape(-1, 2)
        low = m[:, 0] < uncertain if len(m) else np.zeros(0, bool)
        wrong = m[:, 1] == 0 if len(m) else np.zeros(0, bool)
        wrong_team = self.scored - self.correct - self.unassigned_players
        return {
            "accuracy": self.correct / max(1, self.scored), "scored": self.scored,
            "errors": self.scored - self.correct,
            # Among the players given a team: how many got the wrong one.
            "wrong_team": wrong_team,
            "accuracy_assigned": 1 - wrong_team / max(1, self.scored - self.unassigned_players),
            "units_with_error": self.frames_wrong / max(1, self.frames), "units": self.frames,
            "non_players_teamed": self.non_players_teamed, "non_players": self.non_players,
            "unassigned_players": self.unassigned_players,
            "uncertain_share": float(low.mean()) if len(m) else 0.0,
            "errors_flagged": float(low[wrong].mean()) if wrong.any() else 0.0,
            "accuracy_when_sure": float((~wrong[~low]).mean()) if (~low).any() else 0.0,
        }


def _score(teams: np.ndarray, gt_team: np.ndarray, gt_class: np.ndarray, margin: np.ndarray,
           tally: Tally) -> None:
    """Score one unit (a frame or a window) under the best pairing of teams."""
    scored = (gt_team >= 0) & (gt_class == PLAYER)
    assigned = scored & (teams >= 0)
    same = int((teams[assigned] == gt_team[assigned]).sum())
    swap = int((teams[assigned] == 1 - gt_team[assigned]).sum())
    flip = swap > same
    right = (teams == (1 - gt_team if flip else gt_team)) & assigned
    tally.correct += int(right.sum())
    tally.scored += int(scored.sum())
    tally.unassigned_players += int((scored & (teams < 0)).sum())
    if scored.any():
        tally.frames += 1
        tally.frames_wrong += int(right.sum() < scored.sum())
    others = (gt_class >= 0) & (gt_class != PLAYER)
    tally.non_players += int(others.sum())
    tally.non_players_teamed += int((others & (teams >= 0)).sum())
    for k in np.flatnonzero(assigned):
        tally.margins.append((float(margin[k]), int(right[k])))


def _teams_in_view(p: FramePeople) -> int:
    players = (p.gt_class == PLAYER) & (p.gt_team >= 0)
    return len({int(t) for t in p.gt_team[players]})


def _eligibility(p: FramePeople, valid: np.ndarray, shown: float) -> tuple[np.ndarray, np.ndarray]:
    players = p.role == PLAYER
    usable = players & (p.confidence >= FIT_CONFIDENCE) & (p.covered < FIT_MAX_COVERED) & valid
    assignable = players & (p.confidence >= shown) & valid
    return usable, assignable


def score_frames(clip: ClipPeople, variant: str, settings: TeamSettings, shown: float) -> Tally:
    tally = Tally()
    for p in clip.frames:
        if not p.features:
            continue
        features, valid = p.features[variant]
        usable, assignable = _eligibility(p, valid, shown)
        fit = fit_teams(features, valid, usable, assignable, settings=settings)
        _score(fit.teams, p.gt_team, p.gt_class, fit.margin, tally)
        if fit.separation is not None:
            tally.separations.append((fit.separation, _teams_in_view(p)))
    return tally


def score_tracks(clip: ClipPeople, variant: str, settings: TeamSettings, shown: float, window: int) -> Tally:
    tally = Tally()
    windows: dict[int, list[FramePeople]] = {}
    for p in clip.frames:
        if p.features:
            windows.setdefault(p.position // window, []).append(p)
    for frames in windows.values():
        rows: dict[int, list[tuple[np.ndarray, bool, bool, int, float]]] = {}
        for p in frames:
            features, valid = p.features[variant]
            usable, assignable = _eligibility(p, valid, shown)
            for k in range(len(p.boxes)):
                if p.track[k] < 0 or not valid[k]:
                    continue
                rows.setdefault(int(p.track[k]), []).append(
                    (features[k], bool(usable[k]), bool(assignable[k]), int(p.role[k]), float(p.confidence[k])))
        ids = sorted(rows)
        if not ids:
            continue
        x, use, assign, weight = [], [], [], []
        for t in ids:
            obs = rows[t]
            clean = [o for o in obs if o[1]] or obs
            x.append(np.mean([o[0] for o in clean], axis=0))
            votes: dict[int, float] = {}
            for o in obs:
                votes[o[3]] = votes.get(o[3], 0.0) + o[4]
            role = max(votes, key=votes.get)
            use.append(role == PLAYER and any(o[1] for o in obs))
            assign.append(role == PLAYER and any(o[2] for o in obs))
            weight.append(len(clean))
        x = np.array(x)
        fit = fit_teams(x, np.ones(len(ids), bool), np.array(use), np.array(assign), weights=np.array(weight),
                        settings=settings)
        team_of = dict(zip(ids, fit.teams))
        margin_of = dict(zip(ids, fit.margin))
        teams = np.concatenate([[team_of.get(int(t), -1) for t in p.track] for p in frames]).astype(np.int64)
        margin = np.concatenate([[margin_of.get(int(t), np.nan) for t in p.track] for p in frames])
        gt_team = np.concatenate([p.gt_team for p in frames])
        gt_class = np.concatenate([p.gt_class for p in frames])
        _score(teams, gt_team, gt_class, margin, tally)
    return tally


def score_window(clip: ClipPeople, variant: str, settings: TeamSettings, shown: float, window: int,
                 half: int | None) -> Tally:
    """``window`` pooling, or ``smooth`` with ``half`` frames."""
    tally = Tally()
    windows: dict[int, list[FramePeople]] = {}
    for p in clip.frames:
        if p.features:
            windows.setdefault(p.position // window, []).append(p)
    for frames in windows.values():
        parts = []
        for p in frames:
            features, valid = p.features[variant]
            usable, assignable = _eligibility(p, valid, shown)
            parts.append((features, valid, usable, assignable, np.full(len(p.boxes), p.position), p.track))
        x, valid, usable, assignable, position, track = (np.concatenate([q[k] for q in parts]) for k in range(6))
        if not len(x):
            continue
        fit = fit_teams(x, valid, usable, assignable, settings=settings)
        teams = fit.teams.copy()
        if half is not None and fit.centres is not None:
            lean = np.nan_to_num(fit.distances[:, 1] - fit.distances[:, 0])  # > 0: nearer team 0
            for t in np.unique(track[track >= 0]):
                rows = np.flatnonzero((track == t) & valid)
                for i in rows:
                    if teams[i] < 0:
                        continue
                    near = rows[np.abs(position[rows] - position[i]) <= half]
                    teams[i] = 0 if lean[near].mean() > 0 else 1
        gt_team = np.concatenate([p.gt_team for p in frames])
        gt_class = np.concatenate([p.gt_class for p in frames])
        _score(teams, gt_team, gt_class, fit.margin, tally)
    return tally


def goalkeeper_rules(clips: Sequence[ClipPeople]) -> dict:
    """With annotated boxes: how often each rule gives a goalkeeper the
    right team, from the annotated teams of the players in the frame."""
    out = {"frames": 0, "pitch_nearest_team": 0, "pitch_counted": 0, "image_nearest_team": 0, "colour_nearest": 0,
           "colour_counted": 0}
    for clip in clips:
        for p in clip.frames:
            if not p.features:
                continue
            players = (p.gt_class == PLAYER) & (p.gt_team >= 0)
            if len({int(t) for t in p.gt_team[players]}) < 2:
                continue
            features, valid = p.features["hue"]
            for k in np.flatnonzero((p.gt_class == GOALKEEPER) & (p.gt_team >= 0)):
                out["frames"] += 1
                truth = int(p.gt_team[k])
                cx = (p.boxes[:, 0] + p.boxes[:, 2]) / 2
                image = [abs(cx[players & (p.gt_team == t)].mean() - cx[k]) for t in (0, 1)]
                out["image_nearest_team"] += int(int(np.argmin(image)) == truth)
                if np.isfinite(p.pitch[k]).all():
                    rows = [players & (p.gt_team == t) & np.isfinite(p.pitch).all(1) for t in (0, 1)]
                    if all(r.any() for r in rows):
                        d = [abs(p.pitch[r, 0].mean() - p.pitch[k, 0]) for r in rows]
                        out["pitch_counted"] += 1
                        out["pitch_nearest_team"] += int(int(np.argmin(d)) == truth)
                if valid[k]:
                    kits = [features[players & (p.gt_team == t) & valid].mean(0) for t in (0, 1)
                            if (players & (p.gt_team == t) & valid).any()]
                    if len(kits) == 2:
                        d = [np.linalg.norm(features[k] - c) for c in kits]
                        out["colour_counted"] += 1
                        out["colour_nearest"] += int(int(np.argmin(d)) == truth)
    return out


def margin_table(margins: list, edges=(0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.01)) -> list[dict]:
    m = np.array(margins, np.float64).reshape(-1, 2)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (m[:, 0] >= lo) & (m[:, 0] < hi)
        rows.append({"from": lo, "to": hi, "people": int(sel.sum()),
                     "accuracy": float(m[sel, 1].mean()) if sel.any() else None})
    return rows


def separation_table(separations: list) -> dict:
    s = np.array(separations, np.float64).reshape(-1, 2)
    out = {}
    for teams in (1, 2):
        v = s[s[:, 1] == teams, 0]
        out[f"{teams}_team"] = ({"frames": int(len(v)), **{f"p{q}": float(np.percentile(v, q))
                                                          for q in (5, 25, 50, 75, 95)}} if len(v) else {"frames": 0})
    return out


def add_arguments(parser) -> None:
    parser.add_argument("--split", choices=["train", "valid", "test"], default="train")
    parser.add_argument("--boxes", choices=["gt", "detections", "masks"], default="gt")
    parser.add_argument("--clips", default="all",
                        help="'all', 'held-out' (valid clips the detector was not trained on), or names, comma-separated.")
    parser.add_argument("--variants", default=",".join(VARIANTS), help=f"Comma-separated, from: {', '.join(VARIANTS)}.")
    parser.add_argument("--step", type=int, default=5, help="Score every Nth frame of each clip.")
    parser.add_argument("--window", type=int, default=200, help="Frames per tracking window (8 s at 25 fps).")
    parser.add_argument("--poolings", default="frame,track,window,smooth",
                        help="Comma-separated, from: frame, track, window, smooth.")
    parser.add_argument("--half", type=int, default=12, help="smooth: frames averaged either side along a track.")
    parser.add_argument("--max-frames", type=int, default=None, help="Only the first N frames of each clip.")
    parser.add_argument("--uncertain", type=float, default=TeamSettings().uncertain_margin)
    parser.add_argument("--max-distance", type=float, default=None)
    parser.add_argument("--shown", type=float, default=0.3081,
                        help="With detections: players scoring at least this get a team (the app's threshold).")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default=None, help="With --boxes masks: the detector's device.")
    parser.add_argument("--data", type=Path, default=DEFAULT_GSR)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--report", type=Path, default=None)


def main(args) -> int:
    names = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in names if v not in VARIANTS]
    if unknown:
        print(f"Unknown variants {unknown}; expected some of {', '.join(VARIANTS)}.", file=sys.stderr)
        return 2
    variants = {v: VARIANTS[v] for v in names}
    if "hue" not in variants:
        variants["hue"] = VARIANTS["hue"]  # the goalkeeper rules use it
    clips = None if args.clips == "all" else held_out_clips() if args.clips == "held-out" else [
        c.strip() for c in args.clips.split(",") if c.strip()]
    start = time.perf_counter()
    if args.boxes == "gt":
        folders = GsrSplit(args.data, args.split).sequences()
        if clips is not None:
            folders = [f for f in folders if f.name in clips]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            people = list(pool.map(lambda f: gt_clip(f, args.step, variants, args.max_frames), folders))
        shown = 0.0
    elif args.boxes == "masks":
        people = mask_clips(args.split, clips, args.data, args.step, args.max_frames, args.device)
        names = ["box", "mask"]
        shown = args.shown
        masked = sum(getattr(p, "masked", 0) for c in people for p in c.frames)
        print(f"{masked} people described within their masks", file=sys.stderr)
    else:
        people = detection_clips(args.split, clips, args.data, args.cache, args.step, args.window, variants,
                                 args.max_frames, args.workers)
        shown = args.shown
    if not people:
        print("No clips.", file=sys.stderr)
        return 1
    frames = sum(len(c.frames) for c in people)
    print(f"{args.split} ({args.boxes} boxes): {len(people)} clips, {frames} frames, matches "
          f"{', '.join(sorted({c.match for c in people}))}; {time.perf_counter() - start:.0f} s to describe",
          file=sys.stderr)
    settings = TeamSettings(uncertain_margin=args.uncertain, max_distance=args.max_distance)
    matches = sorted({c.match for c in people})
    report: dict = {"split": args.split, "boxes": args.boxes, "step": args.step, "window": args.window,
                    "clips": [c.name for c in people], "frames": frames, "settings": settings.__dict__,
                    "variants": {}}
    poolings = ("frame",) if args.boxes == "masks" else tuple(p.strip() for p in args.poolings.split(",") if p.strip())
    for name in names:
        entry = {}
        for pooling in poolings:
            per_match = {m: Tally() for m in matches}
            for c in people:
                t = (score_frames(c, name, settings, shown) if pooling == "frame"
                     else score_tracks(c, name, settings, shown, args.window) if pooling == "track"
                     else score_window(c, name, settings, shown, args.window,
                                       args.half if pooling == "smooth" else None))
                per_match[c.match].add(t)
            total = Tally()
            for t in per_match.values():
                total.add(t)
            entry[pooling] = {"all": total.summary(args.uncertain),
                              "matches": {m: t.summary(args.uncertain) for m, t in per_match.items()},
                              "margins": margin_table(total.margins),
                              **({"separation": separation_table(total.separations)} if pooling == "frame" else {})}
        report["variants"][name] = entry
    if args.boxes == "gt":
        report["goalkeepers"] = goalkeeper_rules(people)

    print(f"{'variant':<18} {'pooling':<6} {'acc%':>6} {'err':>6} {'wrong':>6} {'unit err%':>9} "
          + " ".join(f"{'m' + m + ' acc%':>9}" for m in matches) + f" {'flagged%':>8} {'unsure%':>8}")
    for name, entry in report["variants"].items():
        for pooling in poolings:
            s = entry[pooling]["all"]
            per = " ".join(f"{100 * entry[pooling]['matches'][m]['accuracy']:9.2f}" for m in matches)
            print(f"{name:<18} {pooling:<6} {100 * s['accuracy']:6.2f} {s['errors']:6d} {s['wrong_team']:6d} "
                  f"{100 * s['units_with_error']:9.2f} {per} {100 * s['errors_flagged']:8.1f} "
                  f"{100 * s['uncertain_share']:8.1f}")
    if args.boxes != "gt":
        for pooling in poolings:
            s = report["variants"][names[0]][pooling]["all"]
            print(f"{names[0]} {pooling}: annotated non-players given a team {s['non_players_teamed']} of "
                  f"{s['non_players']}; matched players without a team {s['unassigned_players']}")
    if "goalkeepers" in report:
        g = report["goalkeepers"]
        print(f"goalkeepers ({g['frames']}): nearest team on the pitch "
              f"{g['pitch_nearest_team']}/{g['pitch_counted']}, in the image {g['image_nearest_team']}/{g['frames']}, "
              f"nearest kit {g['colour_nearest']}/{g['colour_counted']}")
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0
