"""The API side of a fixed camera (``vision.calibration.fixed_camera``):
which calibrated frames of the same video can be carried to a frame, where
the camera is, and the calibration carried over when the frame's own lines
cannot confirm it.

**References** are the other incidents of the same video whose saved
calibration is trusted: manual ones rated good or fair, automatic ones of
high or medium confidence. The nearest in time are tried first, since the
view has changed least.

**Where the camera is** comes from the saved cameras of the video's
incidents (rated good or usable): their median, with their spread. Nothing
is assumed before any frame has been calibrated. With the fixed-camera
setting on, the position is held to within ``FIXED_FLOOR_M`` instead of
the looser ``prior_from_positions`` default, since the camera never moves.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.vision.calibration import PitchDimensions
from backend.vision.calibration.camera_model.refine import CameraPrior, Click
from backend.vision.calibration.camera_model.solve import camera_for_points, prior_from_positions
from backend.vision.calibration.fixed_camera import FrameMatch, carry, match_frames
from backend.vision.calibration.hybrid_calibration.calibrator import project_template
from backend.vision.calibration.hybrid_calibration.lens import undistort
from backend.vision.calibration.hybrid_calibration.models import HybridCalibration

from .automatic_calibration import read_frame
from .calibration_models import CalibrationRecord
from .incident_models import IncidentRecord
from .incident_store import IncidentNotFoundError, IncidentStore

#: Saved cameras rated this well count towards where the camera is.
PRIOR_RATINGS = ("good", "usable")
#: A fixed camera's position is held this tightly (m) at least, a broadcast
#: camera's (which may be moved between shots) as ``prior_from_positions``.
FIXED_FLOOR_M = 1.0
#: References tried for one frame, nearest in time first.
MAX_REFERENCES = 4
TRANSFER_NOTE = ("Carried over from incident {ref} through the fixed camera: the two frames were matched by "
                 "{inliers} image features.")
UNCONFIRMED_NOTE = ("This frame's own painted lines could not confirm it, so check it on the frame before relying "
                    "on it.")


def _trusted(record: CalibrationRecord) -> bool:
    if record.method == "automatic":
        return record.automatic is not None and record.automatic.confidence in ("high", "medium")
    return record.fit is not None and record.fit.quality is not None and record.fit.quality.rating in ("good", "fair")


def _calibrations(store: IncidentStore, video_id: str, exclude: str | None = None
                  ) -> Iterator[tuple[str, CalibrationRecord]]:
    for summary in store.list():
        if summary.id == exclude:
            continue
        try:
            record = store.get_calibration(summary.id)
        except (IncidentNotFoundError, ValueError):
            continue
        if record.frame.video_id == video_id:
            yield summary.id, record


def video_camera_prior(store: IncidentStore, video_id: str, exclude: str | None = None,
                       fixed: bool = False) -> CameraPrior | None:
    """Where the video's other calibrated frames put the camera; ``None``
    when none has a camera rated good or usable."""
    positions, sources = [], []
    for incident_id, record in _calibrations(store, video_id, exclude):
        cam = record.camera
        if (cam is None or cam.status != "ok" or cam.pose is None or cam.quality is None
                or cam.quality.rating not in PRIOR_RATINGS):
            continue
        positions.append(cam.pose.position_m)
        sources.append(incident_id)
    if fixed:
        return prior_from_positions(positions, sources, floor_m=FIXED_FLOOR_M)
    return prior_from_positions(positions, sources)


@dataclass(frozen=True)
class Reference:
    incident_id: str
    frame: Path
    record: CalibrationRecord


def references(store: IncidentStore, incident: IncidentRecord) -> list[Reference]:
    """Trusted calibrations of the same video, nearest in time first."""
    found = []
    for incident_id, record in _calibrations(store, incident.video.video_id, incident.id):
        if not _trusted(record):
            continue
        try:
            path = store.frame_path(incident_id)
        except IncidentNotFoundError:
            continue
        found.append(Reference(incident_id, path, record))
    found.sort(key=lambda r: abs(r.record.frame.frame_index - incident.timing.frame_index))
    return found[:MAX_REFERENCES]


@dataclass(frozen=True)
class Carried:
    """A reference's calibration carried to the frame."""

    reference: Reference
    match: FrameMatch
    #: Pitch to undistorted image of the frame, for ``dimensions``.
    homography: np.ndarray
    dimensions: PitchDimensions
    lens_k: float

    @property
    def note(self) -> str:
        return TRANSFER_NOTE.format(ref=self.reference.incident_id, inliers=self.match.inliers)


def carry_to(store: IncidentStore, incident: IncidentRecord, frame_path: Path) -> Iterator[Carried]:
    """Each reference that matches the frame, carried to it, nearest first."""
    frame = read_frame(frame_path)
    for ref in references(store, incident):
        try:
            image = read_frame(ref.frame)
        except OSError:
            continue
        match = match_frames(image, frame, ref.record.lens_k)
        if match is None:
            continue
        yield Carried(ref, match, carry(np.array(ref.record.homography_pitch_to_image), match),
                      ref.record.dimensions, ref.record.lens_k)


def carried_result(carried: Carried, width: int, height: int, model: str, prior: CameraPrior | None
                   ) -> HybridCalibration:
    """The carried calibration as an automatic result, rated low, for a
    frame whose own lines could not confirm it."""
    h = carried.homography
    # Scale so the visible pitch is in front of the camera (positive depth).
    corners = undistort(np.array([[width / 2, height * 0.8]]), carried.lens_k, width, height)
    probe = np.linalg.inv(h) @ np.array([corners[0, 0], corners[0, 1], 1.0])
    if probe[2] != 0 and (h @ (probe / probe[2]))[2] < 0:
        h = -h
    projected, visible = project_template(h, carried.lens_k, width, height, carried.dimensions)
    camera = None
    if prior is not None or visible:
        clicks = [Click(p.landmark_id, p.u, p.v) for p in visible]
        camera, _ = camera_for_points(h, width, height, carried.dimensions, clicks, prior, ground_rating="poor")
    return HybridCalibration(
        status="ok", confidence="low", image_width=width, image_height=height,
        homography_pitch_to_image=[[float(v) for v in row] for row in h],
        homography_image_to_pitch=[[float(v) for v in row] for row in np.linalg.inv(h)],
        lens_k=carried.lens_k, dimensions=carried.dimensions, dimensions_measured=False,
        length_measured=False, width_measured=False, camera=camera,
        projected_markings=projected, projected_landmarks=visible, hypothesis="fixed_camera_carried",
        model=model, warnings=[carried.note + " " + UNCONFIRMED_NOTE],
    )
