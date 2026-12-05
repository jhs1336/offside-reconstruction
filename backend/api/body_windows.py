"""The frames approach B (``reconstruction.geometric``) fits for each
person: the incident frame and, when the incident has what they need,
the neighbouring frames along the person's track.

A neighbouring frame needs:

- the person's track (``player_tracks.json``) through the incident frame,
  on the same detection: same ID and box;
- their keypoints in that frame (``player_track_poses.json``, of the same
  tracking run): SynthPose's 52, turned into the canonical landmarks
  (its heel and small toe are nearby markers, so they count as loose);
- that frame's camera (``camera_track.json``), not a repeat of the frame
  before. The track's camera of the incident frame must agree with the
  calibration (``CAMERA_AGREEMENT_PX``): the window's frames are then in
  the same pitch coordinates.

**Two 2D models.** The incident frame's landmarks are the 2D landmark
model's (default RTMPose); the neighbours' are the tracking job's
(SynthPose). Their keypoints are defined a little differently (Halpe's
neck is 3-4% of the height above SynthPose's, the shoulders' middle; the
hips differ by about 2%), as much as the spread the fit gives a landmark.
Both models saw the incident frame's people, so each landmark's median
offset between them there (``definition_offsets``, at least
``MIN_OFFSET_PEOPLE`` people) is added to the neighbours' landmarks: the
window is then in the incident frame's definitions.

Ground evidence per frame comes from the tracked ground positions
(``player_track_positions.json``) when they are of the same tracks and
camera track: where the person stands, which foot is planted, and whether
they are airborne. In the incident frame the person's own ground position
(or the user's placement) stands first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.calibration.camera_tracking.models import camera_at
from backend.vision.ground_positions.models import GroundPosition
from backend.vision.pose.landmarks import APPROXIMATE, INDEX, to_landmarks
from backend.vision.reconstruction.geometric import FrameObservation, GroundEvidence, PersonWindow
from backend.vision.reconstruction.models import WindowInfo

#: The track's camera and the calibration may differ by this much (median
#: pixels over the frame) at the incident frame for the window to be used.
CAMERA_AGREEMENT_PX = 6.0
#: A track's incident-frame box must overlap the detection's this much.
MATCH_IOU = 0.9
#: People needed to measure the 2D models' offset for a landmark.
MIN_OFFSET_PEOPLE = 5
_LOOSE_SYNTHPOSE = frozenset({INDEX[n] for n in APPROXIMATE["synthpose52"]} | {INDEX["neck"], INDEX["pelvis"]})


@dataclass(frozen=True)
class PersonEntry:
    """One person of the incident frame, as the API knows them."""

    key: str
    class_name: str
    box: tuple[float, float, float, float]
    #: Canonical ``(26, 3)`` landmarks in frame pixels, or ``None``.
    landmarks: np.ndarray | None
    #: Their ground position (or the user's placement) in the incident frame.
    ground: GroundEvidence | None


@dataclass(frozen=True)
class TrackSources:
    tracks: object | None = None
    poses: object | None = None
    camera: object | None = None
    positions: object | None = None


def ground_evidence(position: GroundPosition | None, pitch_m=None, method: str | None = None) -> GroundEvidence | None:
    """A ground position as approach B's evidence; ``pitch_m`` and
    ``method`` override it (a placement the user corrected)."""
    if position is None and pitch_m is None:
        return None
    if position is None:
        return GroundEvidence(tuple(pitch_m), ((0.25, 0.0), (0.0, 0.25)), method)
    planted: list[bool | None] = [None, None]
    for foot in position.feet:
        planted[0 if foot.side == "left" else 1] = foot.planted
    airborne = position.airborne_height_m if position.airborne else None
    return GroundEvidence(tuple(pitch_m if pitch_m is not None else position.pitch_m),
                          tuple(tuple(r) for r in position.covariance_m2), method or position.method,
                          airborne_height_m=airborne, planted=(planted[0], planted[1]))


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def camera_disagreement(a: Camera, b: Camera) -> float:
    """Median pixel distance between where two cameras put the pitch points
    the first one sees on a grid over its frame."""
    u, v = np.meshgrid(np.linspace(0.1, 0.9, 7) * a.width, np.linspace(0.35, 0.95, 5) * a.height)
    ground = a.to_plane(np.column_stack([u.ravel(), v.ravel()]), 0.0)
    ground = ground[np.isfinite(ground).all(axis=1)]
    if len(ground) == 0:
        return float("inf")
    pa, pb = a.project(ground)[0], b.project(ground)[0]
    d = np.linalg.norm(pa - pb, axis=1)
    d = d[np.isfinite(d)]
    return float(np.median(d)) if len(d) else float("inf")


def definition_offsets(pairs: list[tuple[np.ndarray, np.ndarray, float]], min_confidence: float = 0.5) -> np.ndarray:
    """Per canonical landmark, the median of (incident model minus
    neighbours' model) over people, in box heights ``(26, 2)``; NaN where
    fewer than ``MIN_OFFSET_PEOPLE`` people had both confidently. ``pairs``
    is ``(incident landmarks, neighbours' model's landmarks, box height)``
    of the same people in the same frame."""
    diffs = []
    for a, b, h in pairs:
        d = np.full((len(a), 2), np.nan)
        ok = (np.isfinite(a[:, 0]) & np.isfinite(b[:, 0]) & (a[:, 2] >= min_confidence)
              & (b[:, 2] >= min_confidence))
        d[ok] = (a[ok, :2] - b[ok, :2]) / max(h, 1.0)
        diffs.append(d)
    out = np.full((len(INDEX), 2), np.nan)
    if not diffs:
        return out
    D = np.array(diffs)
    for j in range(D.shape[1]):
        col = D[:, j][np.isfinite(D[:, j]).all(axis=1)]
        if len(col) >= MIN_OFFSET_PEOPLE:
            out[j] = np.median(col, axis=0)
    return out


def _neighbour_reason(src: TrackSources, calibration: Camera, incident_frame: int | None) -> str | None:
    tracks, poses, camera = src.tracks, src.poses, src.camera
    if tracks is None:
        return "No player tracks: track the people around the incident (Player tracking) to fit over neighbouring frames."
    if poses is None or poses.tracks_created_at != tracks.created_at:
        return "The player tracks have no keypoints of this tracking run: track the people again."
    if camera is None or camera.track.status != "ok" or camera.track.position_m is None:
        return "No camera track: track the camera so that every neighbouring frame has its camera."
    frame = camera.track.frame(tracks.incident_frame_index)
    if frame is None:
        return "The camera track does not reach the incident frame."
    gap = camera_disagreement(calibration, camera_at(camera.track, frame))
    if gap > CAMERA_AGREEMENT_PX:
        return (f"The camera track's camera of the incident frame is {gap:.0f} px from the calibration's: "
                "track the camera again (from the saved calibration) to use neighbouring frames.")
    return None


def build_windows(people: list[PersonEntry], calibration: Camera, window: int, src: TrackSources,
                  landmark_loose: frozenset[int] = frozenset()) -> tuple[list[PersonWindow], WindowInfo, dict[str, str]]:
    """Each person's window, what the window used, and per person why they
    were fitted on the incident frame alone (when they were)."""
    reason = "No neighbouring frames asked for." if window <= 0 else _neighbour_reason(src, calibration, None)
    notes: dict[str, str] = {}
    out: list[PersonWindow] = []
    tracks, poses, camera, positions = src.tracks, src.poses, src.camera, src.positions
    use = reason is None
    by_obs: dict[tuple[int, int], object] = {}
    track_of: dict[str, int] = {}
    points: dict[tuple[int, int], np.ndarray] = {}
    track_ground: dict[tuple[int, int], GroundPosition] = {}
    fi = None
    if use:
        fi = tracks.incident_frame_index
        for o in tracks.result.observations:
            by_obs[(o.track_id, o.frame_index)] = o
            if o.frame_index == fi:
                track_of[o.detection.id] = o.track_id
        points = {(p.track_id, p.frame_index): np.asarray(p.points, np.float64) for p in poses.poses}
        if (positions is not None and positions.tracks_created_at == tracks.created_at
                and positions.camera_track_created_at == camera.created_at):
            track_ground = {(p.track_id, p.frame_index): p.position for p in positions.result.positions}
        repeated = set(camera.track.repeated_frames)
        offsets = np.zeros((len(INDEX), 2))
        if not landmark_loose:
            # The incident frame's landmarks are another model's: align the
            # neighbours' to them (see the module docstring).
            pairs = []
            for p in people:
                t = track_of.get(p.key)
                if t is not None and p.landmarks is not None and (t, fi) in points:
                    syn = to_landmarks(points[(t, fi)][None], "synthpose52")[0][0]
                    pairs.append((np.asarray(p.landmarks, np.float64), syn, p.box[3] - p.box[1]))
            offsets = np.nan_to_num(definition_offsets(pairs), nan=0.0)
    for p in people:
        own = FrameObservation(frame_index=fi if fi is not None else 0, time_s=0.0, camera=calibration,
                               landmarks=p.landmarks, box=p.box, ground=p.ground, loose=landmark_loose)
        frames = [own]
        if use:
            t = track_of.get(p.key)
            o = by_obs.get((t, fi)) if t is not None else None
            if o is None or _iou(o.detection.box.as_list(), p.box) < MATCH_IOU:
                notes[p.key] = "Not on a track through the incident frame: fitted on the incident frame alone."
            else:
                g = track_ground.get((t, fi))
                ground = p.ground
                if g is not None and ground is not None:
                    # The track knows which foot is planted and whether they are airborne.
                    tg = ground_evidence(g)
                    ground = GroundEvidence(ground.pitch_m, ground.covariance_m2, ground.method,
                                            tg.airborne_height_m, tg.planted)
                own = FrameObservation(fi, o.time_s, calibration, p.landmarks, p.box, ground, landmark_loose)
                frames = [own]
                for f in range(fi - window, fi + window + 1):
                    if f == fi or f in repeated:
                        continue
                    ob = by_obs.get((t, f))
                    pts = points.get((t, f))
                    tf = camera.track.frame(f)
                    if ob is None or pts is None or tf is None:
                        continue
                    lm = to_landmarks(pts[None], "synthpose52")[0][0]
                    lm[:, :2] += offsets * (ob.detection.box.y_max - ob.detection.box.y_min)
                    frames.append(FrameObservation(
                        frame_index=f, time_s=ob.time_s, camera=camera_at(camera.track, tf), landmarks=lm,
                        box=tuple(ob.detection.box.as_list()), ground=ground_evidence(track_ground.get((t, f))),
                        loose=_LOOSE_SYNTHPOSE))
                if len(frames) == 1:
                    notes[p.key] = "No neighbouring frame of their track has keypoints and a camera."
        frames.sort(key=lambda fr: (fr.time_s, fr.frame_index))
        out.append(PersonWindow(p.key, p.class_name, tuple(frames), next(i for i, fr in enumerate(frames) if fr is own)))
    used = any(len(w.frames) > 1 for w in out)
    info = WindowInfo(used=used, reason=reason, window=window,
                      landmark_model=poses.pose_model.architecture if used and poses is not None else None)
    return out, info, notes
