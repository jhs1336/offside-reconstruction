"""2D landmarks of one frame's detected people."""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import datetime, timezone

import numpy as np

from ..detection.behind import own_points
from ..detection.classes import PERSON_CLASSES
from ..detection.masks import decode
from ..detection.models import Detection
from .association import Person, associate
from .estimators import PoseModel
from .landmarks import LEGS, to_landmarks
from .models import FrameLandmarks, PersonLandmarks


def landmark_points(landmarks: np.ndarray) -> list[tuple[float, float, float] | None]:
    return [None if not np.isfinite(u) else (round(float(u), 2), round(float(v), 2), round(float(c), 3))
            for u, v, c in landmarks]


def estimate_frame(image_rgb: np.ndarray, detections: Sequence[Detection], model: PoseModel) -> FrameLandmarks:
    """Landmarks of every detected person (players, goalkeepers, referees,
    other people; not the ball), each checked against its detection."""
    start = time.perf_counter()
    people = [d for d in detections if d.class_name in PERSON_CLASSES]
    boxes = np.array([d.box.as_list() for d in people], np.float64).reshape(-1, 4)
    points = model.estimate(image_rgb, boxes)
    landmarks, _ = to_landmarks(points, model.spec.keypoints)
    landmarks = own_points(landmarks, people, LEGS)
    checked = [Person(box=b, mask=decode(d.mask) if d.mask is not None else None, partly=d.put_back is not None)
               for d, b in zip(people, boxes)]
    threshold = model.spec.confidence_threshold
    links = associate(landmarks, checked, threshold)
    height, width = image_rgb.shape[:2]
    return FrameLandmarks(
        created_at=datetime.now(timezone.utc), width=width, height=height, model=model.info(),
        people=[PersonLandmarks(id=d.id, points=landmark_points(lm),
                                seen=int((np.isfinite(lm[:, 0]) & (lm[:, 2] >= threshold)).sum()), association=a)
                for d, lm, a in zip(people, landmarks, links)],
        elapsed_s=time.perf_counter() - start)
