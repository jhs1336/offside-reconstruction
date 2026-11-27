"""Checking the network's roles against the kits in the frame.

The detection network labels each person from what it sees in that
person's box. On SoccerNet GSR it is excellent in most matches and fails
in a few, systematically: in one validation match it called a whole
yellow team "referee"; in one test match it called the referee in black a
player in two frames of three. Both are failures of absolute colour: the
network was trained on three matches and learned their kits. The cue it
misses is relative: a team is many people in one kit, and an official
wears the kit that neither team wears.

``check_roles`` applies three rules, using only kit-colour distances
(``kit``), never absolute colours, and the pitch position of each
person's feet when the frame is calibrated (``PitchFrame``):

- **Team kit** (always on): a kit group of at least ``team_min`` people
  that the network mostly calls referees is a team. Its members the
  network called referees become players. At most three officials are on
  the pitch, so four people in one kit cannot all be officials.
- **Odd kit** (``odd_kit``, on by default): when the frame's two teams are
  found and the network sees no referee in the frame (no one called
  referee with a score of at least ``referee_confidence`` after the first
  rule), a person the network calls a player whose kit is farther than
  ``odd_distance`` from both teams' mean kits, and who is not largely
  hidden behind someone else, is not an outfield player. With a
  calibration they become a goalkeeper if they stand in a penalty area
  (``area_margin`` metres of slack), else a referee; without one, whichever
  of the two the network scored higher. 98% of players are within 0.45 of
  their own team's mean kit (GSR ``train``). The rule acts only when no
  referee is seen because in the matches where the network finds the
  referee, its flips were nearly all players with blurred or odd-looking
  kits.
- **Keeper position** (calibrated frames): a goalkeeper in an odd kit who
  stands more than ``keeper_margin`` metres outside both penalty areas is
  a referee. On GSR, 92% of goalkeepers stand in a penalty area and 3% of
  referees do.

A learned combiner of the same evidence was tried first and did not carry
over to unseen matches, nor did kit clusters built over many frames of a
clip; these rules leave the matches the network gets right almost
unchanged. The measurements are in docs/experiments/player-detection.md.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from . import kit
from .models import Detection, KitCheckInfo

#: The classes the check reads and may change.
ROLES: tuple[str, ...] = ("player", "goalkeeper", "referee", "other_person")
#: Kit distances (weighted Hellinger, 0-1) used for the kit groups: people
#: closer than ``KIT_MATE`` to a group's centre person share its kit; a
#: second team must be farther than ``KIT_APART`` from the first; a group
#: needs ``KIT_GROUP_MIN`` people.
KIT_MATE = 0.35
KIT_APART = 0.45
KIT_GROUP_MIN = 3


@dataclass(frozen=True)
class KitCheckSettings:
    #: People scoring at least this (as a person) are compared with each
    #: other; others are left as the network labelled them.
    context_confidence: float = 0.3
    #: The team-kit rule: a group of at least this many people, more than
    #: ``team_majority`` of whom the network calls referees.
    team_min: int = 4
    team_majority: float = 0.5
    #: The odd-kit rule, and its limits.
    odd_kit: bool = True
    odd_distance: float = 0.5
    #: Largest share of the person's box covered by another person's box.
    odd_max_covered: float = 0.2
    #: The odd-kit rule acts only when no one in the frame is a referee with
    #: at least this score.
    referee_confidence: float = 0.5
    #: Slack (metres) around a penalty area for "stands in it" (odd kit
    #: becomes a goalkeeper) and for "far outside it" (keeper position).
    area_margin: float = 2.0
    keeper_margin: float = 8.0


DEFAULT_KIT_CHECK = KitCheckSettings()


@dataclass(frozen=True)
class PitchGeometry:
    """The pitch's size in metres; defaults are a 105 x 68 m pitch."""

    length: float = 105.0
    width: float = 68.0
    penalty_area_depth: float = 16.5
    penalty_area_width: float = 40.32

    @classmethod
    def of(cls, dimensions) -> PitchGeometry:
        """From any object with these attributes (e.g. ``PitchDimensions``)."""
        return cls(**{name: float(getattr(dimensions, name)) for name in cls.__dataclass_fields__})


@dataclass(frozen=True)
class PitchFrame:
    """Where image points lie on the pitch, for a calibrated frame:
    ``to_pitch`` maps ``(N, 2)`` source pixels to ``(N, 2)`` metres from the
    centre spot, ``x`` along the length and ``y`` across (signs do not
    matter), ``nan`` where a point is not on the pitch plane."""

    to_pitch: Callable[[np.ndarray], np.ndarray]
    geometry: PitchGeometry = field(default_factory=PitchGeometry)


def in_penalty_area(point: np.ndarray, geometry: PitchGeometry, margin: float) -> bool:
    """Whether a pitch point (centred metres) is in either penalty area,
    with ``margin`` metres of slack (and up to 3 m behind the goal line)."""
    along, across = abs(float(point[0])), abs(float(point[1]))
    half = geometry.length / 2
    return (half - geometry.penalty_area_depth - margin < along <= half + 3.0
            and across < geometry.penalty_area_width / 2 + margin)


@dataclass(frozen=True)
class KitGroups:
    """The frame's main kit groups (teams), at most two: each one's
    members, and every person's kit distance to the group's mean kit."""

    members: list[np.ndarray]
    distance: list[np.ndarray]


def find_kit_groups(descriptors: np.ndarray, valid: np.ndarray, context: np.ndarray, distances: np.ndarray,
                    player_score: np.ndarray) -> KitGroups:
    """Up to two kit groups among the ``context`` people. The first is
    centred on the person with the most kit-mates (closer than
    ``KIT_MATE``; ties go to the higher player score) and holds those
    mates; the second is found the same way among the people farther than
    ``KIT_APART`` from the first group's mean kit. A group needs at least
    ``KIT_GROUP_MIN`` people, so a referee and an assistant in the same kit
    are not a team."""
    d = np.where(np.isnan(distances), 9.0, distances)
    pool = np.flatnonzero(context)
    members, dist = [], []
    for _ in range(2):
        if len(pool) < KIT_GROUP_MIN:
            break
        sub = d[np.ix_(pool, pool)]
        support = (sub < KIT_MATE).sum(1) - 1
        centre = int(np.lexsort((-player_score[pool], -support))[0])
        if support[centre] + 1 < KIT_GROUP_MIN:
            break
        group = pool[sub[centre] < KIT_MATE]
        to_mean = kit.distance_to(descriptors, descriptors[group].mean(0), valid)
        members.append(group)
        dist.append(to_mean)
        pool = pool[to_mean[pool] > KIT_APART]
    return KitGroups(members, dist)


def covered_share(boxes: np.ndarray, others: np.ndarray) -> np.ndarray:
    """For each box, the largest share of its area covered by one of the
    ``others`` boxes (each box itself excluded): how hidden it is."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    n = len(boxes)
    if n == 0:
        return np.zeros(0)
    lo = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    hi = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    inter = np.prod(np.clip(hi - lo, 0, None), axis=2)
    np.fill_diagonal(inter, 0)
    inter = inter * np.asarray(others, bool)[None, :]
    area = np.prod(np.clip(boxes[:, 2:] - boxes[:, :2], 0, None), axis=1)
    return inter.max(1) / np.maximum(area, 1e-9)


def network_scores(detections: list[Detection]) -> np.ndarray:
    """``(N, 4)`` network scores for ``ROLES`` (0 where not given)."""
    return np.array([[float((d.class_scores or {}).get(r, d.confidence if d.class_name == r else 0.0))
                      for r in ROLES] for d in detections], np.float64).reshape(len(detections), len(ROLES))


def check_roles(detections: list[Detection], image_rgb: np.ndarray,
                settings: KitCheckSettings = DEFAULT_KIT_CHECK,
                pitch: PitchFrame | None = None) -> tuple[list[Detection], KitCheckInfo]:
    """Apply the kit rules to the people among ``detections`` (classes in
    ``ROLES``; the ball, and people of a model without roles, are
    untouched), with pitch positions when ``pitch`` is given. A changed
    detection keeps the network's class in ``network_class`` and the rule
    in ``role_rule``; every checked person gets its ``kit_group`` (0 or 1,
    ``None`` for neither). Confidence is unchanged: it says how sure the
    network is that someone is there."""
    index = [i for i, d in enumerate(detections) if d.class_name in ROLES]
    people = [detections[i] for i in index]
    rules = ["team_kit"] + (["odd_kit"] if settings.odd_kit else []) + (["keeper_position"] if pitch else [])
    if not people:
        return list(detections), KitCheckInfo(people=0, context=0, kit_groups=0, changed=0, rules=rules,
                                              positions=False)
    boxes = np.array([d.box.as_list() for d in people], np.float64)
    descriptors, valid = kit.describe(image_rgb, boxes)
    confidence = np.array([d.confidence for d in people])
    scores = network_scores(people)
    context = (confidence >= settings.context_confidence) & valid
    groups = find_kit_groups(descriptors, valid, context, kit.distances(descriptors, valid), scores[:, 0])
    positions = np.full((len(people), 2), np.nan)
    if pitch is not None:
        feet = np.array([d.box.bottom_centre for d in people], np.float64)
        positions = np.asarray(pitch.to_pitch(feet), np.float64).reshape(len(people), 2)
    placed = np.isfinite(positions).all(axis=1)
    geometry = pitch.geometry if pitch is not None else PitchGeometry()

    classes = [d.class_name for d in people]
    rule: list[str | None] = [None] * len(people)
    for members in groups.members:
        if len(members) < settings.team_min:
            continue
        called_referee = [k for k in members if classes[k] == "referee"]
        if len(called_referee) > settings.team_majority * len(members):
            for k in called_referee:
                classes[k], rule[k] = "player", "team_kit"
    if len(groups.members) == 2:
        nearest_team = np.fmin(np.nan_to_num(groups.distance[0], nan=0.0),
                               np.nan_to_num(groups.distance[1], nan=0.0))
        covered = covered_share(boxes, confidence >= settings.context_confidence)
        odd = context & (nearest_team > settings.odd_distance) & (covered < settings.odd_max_covered)
        referee_seen = any(c == "referee" and s >= settings.referee_confidence
                           for c, s in zip(classes, confidence))
        for k in range(len(people)):
            if settings.odd_kit and not referee_seen and classes[k] == "player" and odd[k]:
                if placed[k]:
                    keeper = in_penalty_area(positions[k], geometry, settings.area_margin)
                else:
                    keeper = scores[k, 1] > scores[k, 2]
                classes[k], rule[k] = ("goalkeeper" if keeper else "referee"), "odd_kit"
            if (classes[k] == "goalkeeper" and odd[k] and placed[k]
                    and not in_penalty_area(positions[k], geometry, settings.keeper_margin)):
                classes[k], rule[k] = "referee", "keeper_position"

    out = list(detections)
    changed = 0
    for k, i in enumerate(index):
        d = detections[i]
        group = next((g for g, members in enumerate(groups.members) if k in set(members.tolist())), None)
        update: dict = {"kit_group": group}
        if classes[k] != d.class_name:
            changed += 1
            update.update(class_name=classes[k], network_class=d.class_name, role_rule=rule[k])
        out[i] = d.model_copy(update=update)
    return out, KitCheckInfo(people=len(people), context=int(context.sum()), kit_groups=len(groups.members),
                             changed=changed, rules=rules, positions=bool(placed.any()))
