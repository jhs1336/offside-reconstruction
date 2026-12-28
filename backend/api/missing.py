"""People the incident frame should have, by a closer look at it and by the
tracks around it.

``missing_people`` puts what ``backend.vision.tracking.missing`` finds on the
pitch and in a team, for the user to add or turn down (the routes are in
``api.selection``). Until then nobody is added, but a verdict that would not
stand with them there is withheld (``backend.vision.offside.doubts``).

Someone ``closer`` was found when the frame's parts were looked at larger
(``backend.vision.detection.closer``); so is a spectator, so only players on the
pitch are suggested. Whoever they account for is not asked for by the tracks
again. Someone ``faint`` is a detection of this frame below the score people are shown
from (``detection_id``): saying what they are (``PUT .../detections/{id}/role``)
brings them in as any other, with a body. Someone ``hidden`` has no outline of
their own, only a place.

When two players share the one box that is shown, the tracks tell that someone
is missing, but not surely which of the two (docs/experiments/missed-players.md).
So whoever the shown person already stands on is not suggested again but the
other one is, and when the two are opponents the user is asked for the team.

Often the detector had found both, and merged them (``api.put_back``). Those it is
sure enough of come back by themselves; the others are suggested here with their own
box (``detection_id``), so that they too get an outline and a body when added.

Left out: whoever stands off the pitch (a coach is followed as well as a
player), whoever the user already added there, and whoever they said is not
there.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import replace

import numpy as np

from backend.vision.calibration.models import PitchDimensions
from backend.vision.detection import BoundingBox, Detection
from backend.vision.detection.masks import iou
from backend.vision.ground_positions import GroundProjector
from backend.vision.ground_positions.models import TrackGroundPosition
from backend.vision.ground_positions.temporal import DEFAULT_TEMPORAL
from backend.vision.teams import TeamClassification, TeamId, sure_at, team_at
from backend.vision.tracking import PlayerTracking
from backend.vision.tracking.missing import PLAYERS, SAME_IOU, Missing, Rival, find_missing, sightings

from .player_tracking_models import PlayerTrackRecord
from .selection_models import AddedPerson, MissingPerson, NotThere

#: How often a player the closer look found was someone with no label (60 of 83
#: on GSR ``valid`` and ``test``), and when the tracks expect someone there too
#: (assumed).
CLOSER_RIGHT, CLOSER_EXPECTED = 0.7, 0.95
#: Further than this outside the lines (m), and than their place is off, they
#: are not in the game.
OUTSIDE_M = 1.0
#: How far off (one sigma, in heights of their box) the feet of someone hidden
#: are, across and down the picture (docs/experiments/missed-players.md).
OFF_ACROSS, OFF_DOWN = 0.09, 0.19
#: Feet further than this (in heights) from the bottom of their own box are those
#: of whoever is in front of them.
OWN_FEET = 0.2
#: A person added this near (in heights) the feet of someone missing is them.
SAME_FEET = 0.4
#: The shown person's feet are this much (m) nearer one of the two than the
#: other before that says which of them they are.
CLEARLY_M = 0.3
#: How often someone was there whom the tracks expect and a merged box shows
#: (docs/experiments/missed-players.md).
MERGED_RIGHT = 0.87
#: A box said to be of nobody is this one again.
SAME_BOX = 0.5

_Found = list[tuple[Missing, float]]
#: In the image, on the pitch, and the one-sigma error (m).
_Placed = tuple[tuple[float, float], tuple[float, float], float]
_CACHE: dict[tuple, _Found] = {}


def _find(record: PlayerTrackRecord, shown: list[Detection], width: int, height: int) -> _Found:
    """Kept while the tracks and the people shown are the same: the selection is
    made again on every request."""
    boxes = [d.box.as_list() for d in shown]
    key = (record.incident_id, record.created_at, record.corrected_at, record.incident_frame_index, str(boxes))
    if key not in _CACHE:
        if len(_CACHE) > 32:
            _CACHE.clear()
        fps = _fps(record.result)
        found = find_missing(sightings(record.result), record.incident_frame_index, np.array(boxes), width, height, fps)
        _CACHE[key] = [(m, fps) for m in found]
    return _CACHE[key]


def _fps(tracking: PlayerTracking) -> float:
    seen = tracking.observations
    seconds = seen[-1].time_s - seen[0].time_s if seen else 0.0
    return (seen[-1].frame_index - seen[0].frame_index) / seconds if seconds > 0 else 25.0


def _at_the_bottom(box: tuple[float, float, float, float], projector: GroundProjector) -> _Placed | None:
    """Where someone stands by their box, with the error of one that is guessed."""
    x0, y0, x1, y1 = box
    image = np.array([(x0 + x1) / 2, y1])
    pitch = projector.to_pitch(image[None])[0]
    off = projector.jacobian(image[None])[0] @ np.diag([OFF_ACROSS * (y1 - y0), OFF_DOWN * (y1 - y0)])
    if not (np.isfinite(pitch).all() and np.isfinite(off).all()):
        return None
    return (float(image[0]), float(image[1])), (float(pitch[0]), float(pitch[1])), float(np.linalg.norm(off, 2))


def _place(m: Missing | Rival, fps: float, frame: int, places: Mapping[tuple[int, int], TrackGroundPosition],
           projector: GroundProjector) -> _Placed | None:
    """Where they stand, in the image and on the pitch, and its one-sigma
    error (m): between the places their track has either side, else, or when
    those are the feet of someone in front of them, at the bottom of their box."""
    x0, _, x1, y1 = m.box
    bottom, tall, image = ((x0 + x1) / 2, y1), m.box[3] - m.box[1], None
    a, b = places.get((m.track_id, frame - m.before)), places.get((m.track_id, frame + m.after))
    if a is not None and b is not None:
        gap = m.before + m.after
        w = m.before / gap if gap else 0.0
        pitch = (1 - w) * np.array(a.position.pitch_m) + w * np.array(b.position.pitch_m)
        between = 4 * m.before * m.after / (gap * fps) if gap else 0.0
        sigma = math.sqrt(((1 - w) * a.position.uncertainty_m) ** 2 + (w * b.position.uncertainty_m) ** 2
                          + DEFAULT_TEMPORAL.gap_sigma ** 2 * between)
        image = projector.to_image(pitch[None])[0]
    if image is None or math.dist(image, bottom) > OWN_FEET * tall:
        return _at_the_bottom(m.box, projector)
    if not (np.isfinite(image).all() and np.isfinite(pitch).all() and math.isfinite(sigma)):
        return None
    return (float(image[0]), float(image[1])), (float(pitch[0]), float(pitch[1])), float(sigma)


def _outside(pitch: tuple[float, float], d: PitchDimensions) -> float:
    (x, z) = pitch
    return max(-x, x - d.length, -z, z - d.width)


def sure_team(track_id: int, frame: int, teams: TeamClassification | None, flip: bool | None) -> TeamId | None:
    """The team their track is sure of, by the frame's numbers."""
    member = next((t for t in teams.members if t.key == str(track_id)), None) if teams is not None else None
    if member is None or flip is None or not sure_at(member, frame):
        return None
    team = team_at(member, frame)
    return None if team is None else 1 - team if flip else team


def _which(m: Missing, placed: _Placed, other: _Placed | None, standing: tuple[float, float] | None) -> tuple[Missing, _Placed]:
    """``m`` where they are (``placed``), or, when the shown person stands where
    ``m`` should be (``standing``), whoever that person was taken for."""
    if m.rival is None or other is None or standing is None:
        return m, placed
    if math.dist(standing, placed[1]) > math.dist(standing, other[1]) - CLEARLY_M:
        return m, placed
    r = m.rival
    mine = Rival(m.track_id, m.class_name, r.shown, m.box, m.before, m.after)
    return replace(m, track_id=r.track_id, class_name=r.class_name, box=r.box, before=r.before, after=r.after, rival=mine), other


#: Someone expected, the frames a second there, and where they stand.
_Expected = tuple[Missing, float, _Placed]


def _standing_where(tracks: PlayerTrackRecord, expected: _Found, shown: list[Detection], projector: GroundProjector,
                    places: Iterable[TrackGroundPosition], standing: Mapping[str, tuple[float, float]]) -> list[_Expected]:
    """Those of ``expected`` who can be put on the pitch, each the one of two
    (``_which``) that is missing."""
    frame = tracks.incident_frame_index
    ids = {t for m, _ in expected for t in (m.track_id, m.rival.track_id if m.rival is not None else None)}
    at = {(p.track_id, p.frame_index): p for p in places if p.track_id in ids}
    out = []
    for m, fps in expected:
        placed = _place(m, fps, frame, at, projector)
        if placed is None:
            continue
        if m.rival is not None:
            m, placed = _which(m, placed, _place(m.rival, fps, frame, at, projector), standing.get(shown[m.rival.shown].id))
        out.append((m, fps, placed))
    return out


def _is_them(p: AddedPerson, m: Missing, placed: _Placed) -> bool:
    return math.dist(p.image, placed[0]) < SAME_FEET * (m.box[3] - m.box[1])


def added_on_tracks(tracks: PlayerTrackRecord, shown: list[Detection], added: Iterable[AddedPerson], projector: GroundProjector,
                    width: int, height: int, places: Iterable[TrackGroundPosition] = (),
                    standing: Mapping[str, tuple[float, float]] = {}) -> dict[str, Missing]:
    """Whom the tracks expect where the user added someone, by their key: that
    person is on that track, though no box in the frame is theirs."""
    added = list(added)
    if not added:
        return {}
    out: dict[str, Missing] = {}
    for m, _, placed in _standing_where(tracks, _find(tracks, shown, width, height), shown, projector, places, standing):
        near = [p for p in added if p.key not in out and _is_them(p, m, placed)]
        if near:
            out[min(near, key=lambda p: math.dist(p.image, placed[0])).key] = m
    return out


def missing_people(tracks: PlayerTrackRecord | None, shown: list[Detection], detections: Iterable[Detection],
                   projector: GroundProjector, dimensions: PitchDimensions, width: int, height: int,
                   places: Iterable[TrackGroundPosition] = (), teams: TeamClassification | None = None,
                   flip: bool | None = None, added: Iterable[AddedPerson] = (),
                   not_there: Iterable[NotThere] = (),
                   standing: Mapping[str, tuple[float, float]] = {},
                   closer: Iterable[Detection] = (),
                   merged: Mapping[int, Detection] = {}) -> list[MissingPerson]:
    """Those with an outline first, then the surest. ``shown``: everyone shown in the frame, whatever
    their role; ``detections``: all of its people, faint ones too; ``places``: the
    tracked ground positions, when they are of this pitch; ``teams`` and
    ``flip``: the tracks' teams, and whether they number them the other way;
    ``standing``: where the shown people stand, by their feet; ``closer``: whom
    the closer look at the frame found; ``merged``: the boxes merged into others that
    the tracks have someone for, by the tracks of the two."""
    added, denied = list(added), [n.box.as_list() for n in not_there]

    def settled(box: tuple[float, ...], placed: _Placed) -> bool:
        """Not in the game, there already, or said not to be."""
        image, pitch, sigma = placed
        return (_outside(pitch, dimensions) > OUTSIDE_M + min(sigma, OUTSIDE_M)
                or any(math.dist(p.image, image) < SAME_FEET * (box[3] - box[1]) for p in added)
                or (bool(denied) and iou(np.array([box]), np.array(denied)).max() >= SAME_BOX))

    seen, out = [], []
    expected = _find(tracks, shown, width, height) if tracks is not None else []
    for d in closer:
        box = tuple(d.box.as_list())
        placed = _at_the_bottom(box, projector) if d.class_name in PLAYERS else None
        if placed is None or settled(box, placed):
            continue
        seen.append(d)
        twice = any(iou(np.array([box]), np.array([m.box]))[0, 0] >= SAME_IOU for m, _ in expected)
        out.append(MissingPerson(id=f"miss_{d.id}", kind="closer", detection_id=d.id, class_name=d.class_name, box=d.box, image=placed[0],
                                 pitch_m=placed[1], uncertainty_m=round(placed[2], 3),
                                 chance=CLOSER_EXPECTED if twice else CLOSER_RIGHT, before_frames=0, after_frames=0))
    if seen and expected:
        expected = _find(tracks, [*shown, *seen], width, height)
    if not expected:
        return out
    frame = tracks.incident_frame_index
    faint = {d.id: d for d in detections if all(d.id != s.id for s in shown)}
    given: set[str] = set()
    for m, _, placed in _standing_where(tracks, expected, [*shown, *seen], projector, places, standing):
        if settled(m.box, placed):
            continue
        (image, pitch, sigma), box = placed, np.array([m.box])
        same = max(faint.values(), key=lambda d: iou(box, np.array([d.box.as_list()]))[0, 0], default=None) if m.kind == "faint" else None
        if same is not None and iou(box, np.array([same.box.as_list()]))[0, 0] < SAME_BOX:
            same = None
        sure = m.chance
        if m.kind == "hidden":
            same = merged.get(m.track_id) or (merged.get(m.rival.track_id) if m.rival is not None else None)
            same = None if same is None or same.id in given else same
        if same is not None:
            given.add(same.id)
            sure = max(sure, MERGED_RIGHT)
        x0, y0, x1, y1 = same.box.as_list() if same is not None and m.kind == "hidden" else m.box
        team = sure_team(m.track_id, frame, teams, flip)
        if m.rival is not None and sure_team(m.rival.track_id, frame, teams, flip) != team:
            team = None
        out.append(MissingPerson(
            id=f"miss_{m.track_id}", kind=m.kind, detection_id=same.id if same is not None else None,
            class_name=m.class_name, box=BoundingBox(x_min=x0, y_min=y0, x_max=x1, y_max=y1), image=image, pitch_m=pitch,
            uncertainty_m=round(sigma, 3), team=team, chance=round(sure, 2),
            before_frames=m.before, after_frames=m.after))
    return out
