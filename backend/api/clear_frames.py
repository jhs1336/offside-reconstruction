"""Frames of someone's track in which nobody is in front of them.

For a player hidden behind another at the moment of the pass, the body fit takes their
height and their build from these (``reconstruction.hybrid.hidden``). They are the ones
nearest the incident's frame, apart from each other so that each shows another moment of
their stride, with both feet seen on the grass, a camera, and the
2D landmark model's landmarks.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.calibration.camera_tracking.models import camera_at
from backend.vision.detection import Detection
from backend.vision.ground_positions.models import GroundPosition
from backend.vision.ground_positions.track import crowding
from backend.vision.pose.frame import estimate_frame
from backend.vision.reconstruction.appearance import PersonInput
from backend.vision.reconstruction.hybrid.hidden import MOST, ClearFrame, Known
from backend.vision.reconstruction.placement import GroundAnchor

from .body_windows import ground_evidence
from .stage_cache import pack, unpack

#: Frames between two that are used.
APART = 4
#: Shorter than this share of their box in the incident's frame, they are too far
#: away there to show anything.
SHORTEST = 0.6

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Moment:
    """One clear frame of a person, not read yet."""

    frame_index: int
    pts: int
    detection: Detection
    ground: GroundPosition
    camera: Camera


def clear_moments(store, incident_id: str, track_of: dict[str, int], skip: int = 0) -> dict[str, list[Moment]]:
    """For each person (key to track ID) up to ``MOST`` clear frames, the nearest first.
    ``skip``: leave out this many frames either side of the incident's."""
    tracks, camera, positions = store.get_player_tracks(incident_id), store.get_camera_track(incident_id), store.get_track_positions(incident_id)
    if (camera.track.status != "ok" or positions.tracks_created_at != tracks.created_at
            or positions.camera_track_created_at != camera.created_at):
        return {}
    here, repeated = tracks.incident_frame_index, set(camera.track.repeated_frames)
    ground = {(p.track_id, p.frame_index): p.position for p in positions.result.positions}
    wanted, by_frame, width, height = set(track_of.values()), {}, tracks.result.width, tracks.result.height
    for o in tracks.result.observations:
        by_frame.setdefault(o.frame_index, []).append(o)
    clear: dict[int, list] = {t: [] for t in wanted}
    for frame, seen in by_frame.items():
        if abs(frame - here) <= skip or frame in repeated or camera.track.frame(frame) is None or not any(o.track_id in wanted for o in seen):
            continue
        for o, share in zip(seen, crowding(np.array([o.detection.box.as_list() for o in seen]))):
            g, b = ground.get((o.track_id, frame)), o.detection.box
            inside = b.x_min > 2 and b.y_min > 2 and b.x_max < width - 2 and b.y_max < height - 2
            if o.track_id in wanted and share == 0 and inside and g is not None and g.method == "feet" and g.feet_count == 2 and not g.airborne:
                clear[o.track_id].append((o, g))
    out: dict[str, list[Moment]] = {}
    for key, track in track_of.items():
        at = next((o.detection.box.height for o in by_frame.get(here, ()) if o.track_id == track), 0.0)
        chosen: list = []
        for o, g in sorted(clear[track], key=lambda x: abs(x[0].frame_index - here)):
            if len(chosen) == MOST:
                break
            if o.detection.box.height >= SHORTEST * at and all(abs(o.frame_index - q.frame_index) >= APART for q, _ in chosen):
                chosen.append((o, g))
        if chosen:
            out[key] = [Moment(o.frame_index, o.pts, o.detection, g, camera_at(camera.track, camera.track.frame(o.frame_index)))
                        for o, g in chosen]
    return out


def read_moments(moments: list[Moment], reader, pose_model) -> list[ClearFrame]:
    """The frames themselves: ``reader`` gives the video's, ``pose_model`` the landmarks."""
    frames = []
    for m in moments:
        try:
            image = reader.frame(m.pts).image
        except Exception as exc:  # noqa: BLE001 - one the decoder cannot give is left out
            log.warning("Frame %d: %s", m.frame_index, exc)
            continue
        lm = estimate_frame(image, [m.detection.model_copy(update={"put_back": None})], pose_model).people[0]
        frames.append(ClearFrame(m.frame_index, image, m.camera, PersonInput(
            key=m.detection.id, class_name=m.detection.class_name, box=tuple(m.detection.box.as_list()),
            landmarks=np.array([(np.nan, np.nan, 0.0) if q is None else q for q in lm.points], np.float64),
            landmark_status=lm.association.status, anchor=GroundAnchor(tuple(m.ground.pitch_m)), anchor_method=m.ground.method),
            ground_evidence(m.ground)))
    return frames


def pack_known(known: Known) -> bytes:
    return pack(asdict(known))


def unpack_known(data: bytes) -> Known:
    d = unpack(data)[0]
    return Known(**{**d, **{n: tuple(d[n]) for n in ("frames", "shape", "scale")}})
