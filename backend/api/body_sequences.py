"""The neighbouring frames approach C is fitted over when ``frames`` > 0
(``reconstruction.temporal.frame``).

For each person of the incident frame on a player track through it (same
detection: their box overlaps the track's by ``MATCH_IOU``), the frames of
their track within ``frames`` of the incident frame that have a camera in
the camera track and are not a repeat of the frame before. Each frame:

- its image, read from the video (the registered one, else the incident's
  source file);
- its camera (``camera_track.json``); the track's camera of the incident
  frame must agree with the calibration (``body_windows.CAMERA_AGREEMENT_PX``);
- the person's box (the track's), the 2D landmark model's landmarks on it
  (the same model as the incident frame's, run here) and their mask (the
  detector run on the frame, matched to the box), as approach A's inputs;
- their tracked ground position (``player_track_positions.json``), when
  of the same tracks and camera track.

Without any of these, approach C is fitted on the incident frame alone and
the record says why.
"""

from __future__ import annotations

import json
import logging

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.calibration.camera_tracking.models import camera_at
from backend.vision.detection.masks import decode, iou
from backend.vision.pose.frame import estimate_frame
from backend.vision.reconstruction.appearance import PersonInput
from backend.vision.reconstruction.models import SequenceInfo
from backend.vision.reconstruction.placement import GroundAnchor
from backend.vision.reconstruction.temporal.frame import NeighbourFrame

from .body_windows import CAMERA_AGREEMENT_PX, camera_disagreement, ground_evidence, mapping_disagreement, track_mismatch

#: A track's incident-frame box and the detection's must overlap this much.
MATCH_IOU = 0.9
#: A detector mask is the person's when its box overlaps theirs this much.
MASK_IOU = 0.5

log = logging.getLogger(__name__)


def _reader(store, incident_id: str, registry):
    """A frame reader of the incident's video, or ``None``."""
    data = json.loads((store.root / incident_id / "incident.json").read_text(encoding="utf-8"))
    video = data.get("video") or {}
    if registry is not None and video.get("video_id"):
        try:
            return registry.ready(video["video_id"]).reader
        except Exception:  # noqa: BLE001, S110 - not registered in this session, or still probing
            pass
    from pathlib import Path

    from backend.vision.video import FrameReader, probe_video

    path = Path(video.get("source_path") or "")
    if not path.is_file():
        return None
    try:
        return FrameReader(probe_video(path))
    except Exception as exc:  # noqa: BLE001 - reported as the reason
        log.warning("Could not open %s: %s", path, exc)
        return None


def neighbour_frames(store, incident_id: str, calibration: Camera, people: list[PersonInput], frames: int,
                     load_pose, detect=None, registry=None) -> tuple[list[NeighbourFrame], SequenceInfo, int, float]:
    """The neighbouring frames (see the module docstring), what the record
    says about them, the incident frame's index and time. ``load_pose()``
    gives the 2D landmark model (``None`` or an error: unavailable), called
    only when the frames can be used; ``detect(image)`` gives a frame's
    detections (with masks), or is ``None``."""
    info = SequenceInfo(used=False, frames=frames)

    def get(read):
        try:
            return read(incident_id)
        except Exception:  # noqa: BLE001 - a record the incident does not have (or cannot read)
            return None

    tracks, camera, positions = (get(store.get_player_tracks), get(store.get_camera_track),
                                 get(store.get_track_positions))
    data = json.loads((store.root / incident_id / "incident.json").read_text(encoding="utf-8"))
    fi = int(data["timing"]["frame_index"]) if tracks is None else tracks.incident_frame_index
    ti = float(data["timing"]["time_s"])

    def none(reason: str):
        return [], info.model_copy(update={"reason": reason}), fi, ti

    if frames <= 0:
        return none("No neighbouring frames asked for.")
    if tracks is None:
        return none("No player tracks: track the people around the incident (Player tracking).")
    if camera is None or camera.track.status != "ok" or camera.track.position_m is None:
        return none("No camera track: track the camera so that every neighbouring frame has its camera.")
    tf = camera.track.frame(fi)
    if tf is None:
        return none("The camera track does not reach the incident frame.")
    track = camera_at(camera.track, tf)
    gap = camera_disagreement(calibration, track)
    if gap > CAMERA_AGREEMENT_PX:
        saved = get(store.get_calibration)
        mapping_gap = (None if saved is None else
                       mapping_disagreement(saved.homography_pitch_to_image, saved.lens_k, track))
        return none(track_mismatch(gap, mapping_gap, "track the camera again (from the saved calibration)."))
    reader = _reader(store, incident_id, registry)
    if reader is None:
        return none("The incident's video cannot be read here: open it in the app, or put it back where it was.")
    obs = {(o.track_id, o.frame_index): o for o in tracks.result.observations}
    at_fi = [o for (t, f), o in obs.items() if f == fi]
    ti = at_fi[0].time_s if at_fi else ti
    track_of: dict[str, int] = {}
    for p in people:
        if not at_fi:
            break
        overlap = iou(np.array([p.box]), np.array([o.detection.box.as_list() for o in at_fi]))[0]
        j = int(np.argmax(overlap))
        if overlap[j] >= MATCH_IOU:
            track_of[p.key] = at_fi[j].track_id
    if not track_of:
        return none("None of the people is on a player track through the incident frame.")
    try:
        pose_model = load_pose()
    except Exception as exc:  # noqa: BLE001 - reported as the reason
        pose_model, error = None, str(exc)
    else:
        error = "none is installed"
    if pose_model is None:
        return none(f"No 2D landmark model to run on the neighbouring frames ({error}).")
    info = info.model_copy(update={"landmark_model": pose_model.spec.name})
    ground = {}
    if (positions is not None and positions.tracks_created_at == tracks.created_at
            and positions.camera_track_created_at == camera.created_at):
        ground = {(g.track_id, g.frame_index): g.position for g in positions.result.positions}
    repeated = set(camera.track.repeated_frames)
    by_key = {p.key: p for p in people}
    out: list[NeighbourFrame] = []
    for f in range(fi - frames, fi + frames + 1):
        if f == fi or f in repeated or camera.track.frame(f) is None:
            continue
        present = [(k, obs[(t, f)]) for k, t in track_of.items() if (t, f) in obs]
        if not present:
            continue
        try:
            image = reader.frame(present[0][1].pts).image
        except Exception as exc:  # noqa: BLE001 - a frame the decoder cannot give is skipped
            log.warning("Frame %d of %s: %s", f, incident_id, exc)
            continue
        dets = [o.detection for _, o in present]
        landmarks = {p.id: p for p in estimate_frame(image, dets, pose_model).people}
        found = []
        if detect is not None:
            try:
                found = [d for d in detect(image).detections if d.mask is not None]
            except Exception as exc:  # noqa: BLE001 - no masks then
                log.warning("Detection on frame %d failed: %s", f, exc)
        boxes = np.array([d.box.as_list() for d in found], np.float64).reshape(-1, 4)
        inputs, grounds = [], {}
        for key, o in present:
            box = o.detection.box.as_list()
            mask = None
            if len(boxes):
                overlap = iou(np.array([box]), boxes)[0]
                j = int(np.argmax(overlap))
                mask = decode(found[j].mask) if overlap[j] >= MASK_IOU else None
            lm = landmarks.get(o.detection.id)
            points = None if lm is None else np.array(
                [(np.nan, np.nan, 0.0) if q is None else q for q in lm.points], np.float64)
            g = ground.get((track_of[key], f))
            grounds[key] = ground_evidence(g)
            inputs.append(PersonInput(
                key=key, class_name=by_key[key].class_name, box=tuple(box), mask=mask, landmarks=points,
                landmark_status=None if lm is None else lm.association.status,
                anchor=None if g is None else GroundAnchor(tuple(g.pitch_m), g.airborne_height_m if g.airborne else None),
                anchor_method=None if g is None else g.method))
        out.append(NeighbourFrame(f, float(present[0][1].time_s), image, camera_at(camera.track, camera.track.frame(f)), inputs,
                                  grounds))
    if not out:
        return none("No neighbouring frame of the people's tracks has a camera.")
    return out, info.model_copy(update={"used": True, "frames_read": len(out)}), fi, ti
