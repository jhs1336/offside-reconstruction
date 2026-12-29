"""Which players' body parts the ball is on around the incident, for reading its
path (``world.ball_path.Meeting``): a ball changes course only on the pitch or at a
player, and there it is as high as the part that plays it.

In the incident frame the people are the selection's, where they were put by hand
too, with that frame's keypoints. In the frames around it they are the tracked
ones, each with that frame's keypoints and place (under the body, for someone in
the air).
"""

from __future__ import annotations

import numpy as np

from backend.vision.ground_positions import FrameGroundPositions, TrackGroundPositions
from backend.vision.selection import ScenePerson
from backend.vision.world.ball import BallObservation
from backend.vision.world.ball_path import Meeting, meeting

from .ground_position_models import TrackPoseRecord
from .player_tracking_models import PlayerTrackRecord

#: Where someone stands without a stated error (m, one sigma).
UNSTATED_M = 0.3


def at_incident(camera, image, people: list[ScenePerson], ground: FrameGroundPositions | None) -> list[Meeting]:
    """The people of the incident frame whom the ball at ``image`` is on, nearest
    their body part first."""
    poses = {p.id: np.array(p.points, np.float64) for p in ground.poses} if ground is not None else {}
    out = []
    for p in people:
        if p.box is None or p.key not in poses:
            continue
        m = meeting(0.0, camera, tuple(image), p.key, p.box.as_list(), poses[p.key], p.pitch_m, p.uncertainty_m or UNSTATED_M)
        if m is not None:
            out.append(m)
    return out


def along_tracks(observations: list[BallObservation], tracks: PlayerTrackRecord, poses: TrackPoseRecord,
                 positions: TrackGroundPositions, keys: dict[int, str]) -> list[Meeting]:
    """The same in the frames around it, but not the incident frame. ``keys`` names
    the tracks that have a detection there."""
    at = {o.frame_index: o for o in observations if o.time_s != 0}
    points = {(p.track_id, p.frame_index): p.points for p in poses.poses if p.frame_index in at}
    places = {(p.track_id, p.frame_index): p.position for p in positions.positions if p.frame_index in at}
    out = []
    for o in tracks.result.observations:
        who = (o.track_id, o.frame_index)
        if who not in points or who not in places:
            continue
        ball, place = at[o.frame_index], places[who]
        m = meeting(ball.time_s, ball.camera, ball.image, keys.get(o.track_id, f"track_{o.track_id}"),
                    o.detection.box.as_list(), np.array(points[who], np.float64), place.pitch_m, place.uncertainty_m)
        if m is not None:
            out.append(m)
    return out
