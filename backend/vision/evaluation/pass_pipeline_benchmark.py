"""The scan's own passes on cached GSR ``valid`` clips (``evaluation
pass-receiver --pipeline``): our detector's people, our ball track, our
touches, as ``passes.linking`` turns them into passes.

As in the scan, people are looked at only round the touches and every few
frames of a flight, and have no tracks; ``tracked`` gives them the tracker's
IDs, to see what following them that way costs. The keypoints and the
ball-action spotter's scores are the caches of ``pass_detection_benchmark``.

Two references, for different claims:

- **the passes of the annotations** (``receiver_benchmark.annotated_passes``;
  all clips): how many are found, with the right passer, and how often the
  receiver is right. Precision cannot be read from them, as they are not all
  the passes there are;
- **the contacts labelled by hand** (three clips): of the passes found, how
  many are a labelled contact whose ball the *next* labelled player got.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..detection.classes import DETECTION_CLASSES
from ..passes.faint import add_faint
from ..passes.interaction import InteractionSettings, PersonPose
from ..passes.labels import DEFAULT_LABELS, load_split_labels
from ..passes.linking import Pass, find_passes, flight_frames
from ..passes.refine import RefineSettings
from ..passes.scoring import default_model
from ..passes.touches import find_touches, refine_touches
from ..passes.trajectory import TrajectorySettings
from .pass_cache import POSE_CACHE, load_poses
from .pass_detection_benchmark import DEFAULT_BALL_CACHE, DEFAULT_SPOTTER_DIR, _iou, people_of, tracker_observations
from .receiver_benchmark import read_clip
from .soccernet_gsr import DEFAULT_GSR
from .tracking_cache import DEFAULT_CACHE, CachedClip

SPLIT = "valid"
#: A pass found this near the annotated release (frames), whose ball lags the
#: real one round a kick, and this near a hand-labelled contact.
NEAR_RELEASE, NEAR_LABEL = 6, 3
SAME_IOU = 0.4


def _people(clip: CachedClip) -> dict[int, list[PersonPose]]:
    """The cached people with keypoints, tracks, roles and kits."""
    from .player_tracking_benchmark import prepare

    prepared = prepare(clip)
    out = people_of(clip, load_poses(POSE_CACHE, SPLIT, clip.name))
    rows = {}
    for f, k in enumerate(clip.det_frame):
        rows.setdefault(int(k), []).append(f)
    for f, people in out.items():
        for person, look, ok, score in zip(people, prepared.kits[f], prepared.kit_valid[f], prepared.scores[f]):
            person.look, person.score = (look if ok else None), float(score)
            near = min(rows.get(f, ()), key=lambda r: float(np.abs(clip.det_box[r] - person.box).sum()), default=None)
            person.class_name = DETECTION_CLASSES[clip.det_class[near]] if near is not None else "person"
    return out


def _is(clip, track: int, boxes, frames) -> bool:
    """Whether a followed person is this annotated one in one of ``frames``."""
    truth = clip.people[track].boxes
    return any(f in boxes and f in truth and _iou(np.array(boxes[f]), np.array(truth[f])) >= SAME_IOU for f in frames)


def _clip(name: str) -> dict:
    from ..passes.spotter import SpotterScores
    from .ball_tracking_benchmark import candidates_for

    clip = CachedClip.load(DEFAULT_CACHE / SPLIT / f"{name}.npz")
    truth = read_clip(DEFAULT_GSR / SPLIT / name)
    candidates = candidates_for(clip, "heatmap", SPLIT, DEFAULT_BALL_CACHE)
    observations = tracker_observations(clip, candidates, SPLIT)
    people = _people(clip)
    spotter = SpotterScores.load(DEFAULT_SPOTTER_DIR / SPLIT / f"{name}.npz")
    model = default_model(True, with_spotter=True)
    touches = find_touches(observations, people, TrajectorySettings(), InteractionSettings(), "trajectory", model,
                           spotter=spotter)
    touches = refine_touches(touches, observations, people, candidates, spotter, RefineSettings())
    looked = set(flight_frames(touches, len(observations)))
    looked |= {f for t in touches for f in range(t.frame - 5, t.frame + 6)}
    sparse = {f: [PersonPose(None, p.box, p.pose, p.class_name, p.score, p.look) for p in people[f]]
              for f in looked if f in people}
    labels = load_split_labels(SPLIT, DEFAULT_LABELS).get(name)
    faint = add_faint(observations, candidates)
    return {way: _score(truth, passes, labels) for way, passes in (
        ("scan", find_passes(touches, observations, sparse, faint=faint)),
        ("tracked", find_passes(touches, observations, people, tracked=True, faint=faint)))}


def _score(truth, passes: list[Pass], labels) -> dict[str, float]:
    c: Counter = Counter(found=len(passes))
    for p in passes:
        c[f"outcome {p.outcome}"] += 1
        c["not followed"] += p.prediction is None
        c["followed by faint sightings"] += p.prediction is not None and p.prediction.faint
    team = {k: v.team for k, v in truth.people.items()}
    for a in truth.passes:
        if team[a.passer] != team[a.receiver]:
            continue
        c["annotated"] += 1
        near = [p for p in passes if abs(p.contact - a.release) <= NEAR_RELEASE
                and _is(truth, a.passer, p.people[p.passer].boxes, range(p.contact - 2, p.contact + 3))]
        if not near:
            continue
        p = min(near, key=lambda p: abs(p.contact - a.release))
        c["annotated found"] += 1
        c[f"annotated {p.outcome}"] += 1
        if p.receiver is None:
            c["receiver unknown"] += 1
            continue
        boxes = p.people[p.receiver].boxes
        right = _is(truth, a.receiver, boxes, range(p.contact, a.reception + 3))
        c["receiver right" if right else "receiver wrong"] += 1
        if p.prediction is not None and p.prediction.candidates:
            c["predicted"] += 1
            first = p.people[p.prediction.candidates[0].key].boxes
            c["first choice right"] += _is(truth, a.receiver, first, range(p.contact, a.reception + 3))
    if labels is not None:
        contacts = sorted((l.frame, l.gt_track_id) for l in labels.labels)
        for (f, who), (g, following) in zip(contacts, contacts[1:]):
            if who != following:
                c["labelled passes"] += 1
                c["labelled passes found"] += any(abs(p.contact - f) <= NEAR_LABEL for p in passes)
        for p in passes:
            i = min(range(len(contacts)), key=lambda i: abs(contacts[i][0] - p.contact))
            f, who = contacts[i]
            c["found on labelled clips"] += 1
            if abs(f - p.contact) > NEAR_LABEL:
                c["not a contact"] += 1
            elif i + 1 < len(contacts) and contacts[i + 1][1] == who:
                c["kept by the same player"] += 1
            elif i + 1 < len(contacts):
                c["really a pass"] += 1
                to = contacts[i + 1][1]
                c["outcome right"] += (p.outcome == "received") == (team.get(to) == team.get(who))
            else:
                c["after the last label"] += 1
    return dict(c)


def measure(workers: int = 4) -> dict:
    names = sorted(p.stem for p in (DEFAULT_CACHE / SPLIT).glob("*.npz") if not p.name.endswith(".emb.npz"))
    total: dict[str, Counter] = {}
    with ProcessPoolExecutor(workers) as pool:
        for ways in pool.map(_clip, names):
            for way, counts in ways.items():
                total.setdefault(way, Counter()).update(counts)
    return {way: dict(sorted(c.items())) for way, c in total.items()} | {"clips": len(names)}
