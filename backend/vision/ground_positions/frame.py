"""Ground positions of one frame's detected people."""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import datetime, timezone

import numpy as np

from ..detection.behind import own_points
from ..detection.classes import PERSON_CLASSES
from ..detection.masks import decode
from ..detection.models import Detection
from .contact import ContactSettings, frame_position
from .models import FrameGroundPositions, PersonPose
from .networks import contact_for
from .pose import PoseEstimator
from .projection import GroundProjector
from .skeleton import BOTH_FEET


def people_of(detections: Sequence[Detection]) -> list[Detection]:
    return [d for d in detections if d.class_name in PERSON_CLASSES]


def pose_models(people: Sequence[Detection], points: np.ndarray) -> list[PersonPose]:
    return [PersonPose(id=d.id, points=[(round(float(u), 2), round(float(v), 2), round(float(c), 3))
                                        for u, v, c in p]) for d, p in zip(people, points)]


def locate_frame(image_rgb: np.ndarray, detections: Sequence[Detection], projector: GroundProjector,
                 estimator: PoseEstimator, settings: ContactSettings | None = None) -> FrameGroundPositions:
    """Keypoints of every detected person, then each one's ground position
    from them (or the mask, hips or box) through the frame's calibration.
    One frame cannot say who is in the air: ``airborne`` is ``None``.
    ``settings``: the estimator's own network's by default."""
    start = time.perf_counter()
    settings = settings or contact_for(estimator.info)
    people = people_of(detections)
    boxes = np.array([d.box.as_list() for d in people], np.float64).reshape(-1, 4)
    points = own_points(estimator.estimate(image_rgb, boxes), people, BOTH_FEET)
    positions, warnings = [], []
    for d, p, box in zip(people, points, boxes):
        # Behind someone, their mask ends where the other begins, not at their feet.
        mask = decode(d.mask) if d.mask is not None and d.put_back is None else None
        found = frame_position(d.id, p, box, projector, mask, settings)
        if found is None:
            warnings.append(f"{d.id} stands above the calibration's horizon; it has no ground position.")
            continue
        positions.append(found)
    if projector.camera is None:
        warnings.append("The calibration has no camera: the feet's few centimetres of height are approximated "
                        "from the image scale.")
    height, width = image_rgb.shape[:2]
    return FrameGroundPositions(
        created_at=datetime.now(timezone.utc), width=width, height=height, pose_model=estimator.info,
        projection=projector.info, settings=settings.info(), poses=pose_models(people, points),
        positions=positions, warnings=warnings, elapsed_s=time.perf_counter() - start)
