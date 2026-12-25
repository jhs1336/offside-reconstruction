"""Approach A, appearance first: a learned body model's mesh for each
person, put on the pitch through the calibration.

For each person of the frame:

1. **Inputs** (``inputs``): the frame without lens distortion; the
   person's box; their detector mask, refined to what the frame shows of
   them; their 2D landmarks (``pose_landmarks.json``).
2. **Prompts** (``prompts``): the usable landmarks, given one click at a
   time where the estimate misses most.
3. **Body** (``sam3d``): SAM 3D Body's mesh in the camera frame, with the
   calibrated intrinsics.
4. **Placement** (``placement``): turned into pitch axes by the
   calibration, then scaled along the camera's rays until the feet touch
   the pitch (``contact``), or kept at the model's size and stood on the
   ground position (``anchored``). The model's own depth is never taken
   as a pitch position.
5. **Checks** (``scoring``): the keypoints projected back against the 2D
   landmarks, and the mesh drawn into the frame against the mask.

The aim is a body that looks like a person in the right pose. Where the
frame hides a limb, the model fills it in from its prior: plausible, not
measured.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from typing import Protocol

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.pose.landmarks import LANDMARKS

from .inputs import PinholeFrame, pinhole_frame, refine_masks
from .mhr import to_canonical
from .models import (
    BodyModelInfo,
    BodyPlacement,
    FrameBodies,
    PersonBody,
    PromptInfo,
    SkippedPerson,
)
from .placement import CameraFrameBody, GroundAnchor, PlacementMode, place
from .prompts import PromptSettings, candidates
from .sam3d import BodyEstimate, BodyRequest
from .scoring import landmark_errors, project, reprojection_report, silhouette, silhouette_iou

#: People shorter than this in the frame (px) are skipped: too few pixels for a body.
MIN_BOX_HEIGHT = 20.0


class BodyEstimator(Protocol):
    faces: np.ndarray | None

    def load(self) -> None: ...

    def info(self) -> BodyModelInfo: ...

    def estimate(self, image_rgb: np.ndarray, intrinsics: np.ndarray, requests: list[BodyRequest],
                 settings: PromptSettings, progress: Callable[[int, int], None] | None = None) -> list[BodyEstimate]: ...


#: Told how far a reconstruction is: the part in hand (``loading`` the body
#: model, estimating the ``bodies``, ``fitting`` them to the image and the
#: pitch), and how much of it is done, of how much. What it raises stops the
#: work there.
Progress = Callable[[str, int, int], None]


def part_of(progress: Progress | None, part: str) -> Callable[[int, int], None] | None:
    """``progress`` for one part."""
    return None if progress is None else partial(progress, part)


@dataclass(frozen=True)
class PersonInput:
    key: str
    class_name: str
    #: ``x0, y0, x1, y1`` in frame pixels.
    box: tuple[float, float, float, float]
    #: The detector's mask (boolean, the frame's size), or ``None``.
    mask: np.ndarray | None = None
    #: Canonical landmarks ``(26, 3)`` (``u, v, confidence``; NaN where
    #: missing) in frame pixels, or ``None``.
    landmarks: np.ndarray | None = None
    #: Their association status (``pose.association``).
    landmark_status: str | None = None
    anchor: GroundAnchor | None = None
    #: How the anchor was found (``ground_positions`` method, or ``clicked``).
    anchor_method: str | None = None


@dataclass(frozen=True)
class AppearanceSettings:
    prompts: PromptSettings = field(default_factory=PromptSettings)
    placement: PlacementMode = "contact"
    #: Give the refined mask to the model (when the checkpoint takes one).
    use_mask: bool = True


@dataclass(frozen=True)
class AppearanceResult:
    bodies: FrameBodies
    #: ``(key, (V, 3) world vertices)`` per reconstructed person.
    meshes: list[tuple[str, np.ndarray]]
    faces: np.ndarray


def _round(values, digits: int = 3):
    return tuple(round(float(v), digits) for v in values)


def model_requests(frame: PinholeFrame, people: list[PersonInput], refined: list[np.ndarray | None],
                   settings: AppearanceSettings) -> list[BodyRequest]:
    """What the body model is given for each person, in the pinhole image:
    the box, the refined mask and the usable landmarks as click candidates."""
    requests: list[BodyRequest] = []
    for p, mask in zip(people, refined):
        pin_mask = frame.mask(mask) if mask is not None else None
        pin_landmarks = None
        if p.landmarks is not None:
            lm = np.asarray(p.landmarks, np.float64)
            pin_landmarks = lm.copy()
            ok = np.isfinite(lm[:, 0])
            pin_landmarks[ok, :2] = frame.points(lm[ok, :2])
        cand = candidates(pin_landmarks, settings.prompts, mask=pin_mask, status=p.landmark_status)
        requests.append(BodyRequest(box=frame.box(p.box), mask=pin_mask if settings.use_mask else None,
                                    candidates=cand))
    return requests


@dataclass(frozen=True)
class Estimated:
    """The body model's estimates of a frame's people (steps 1-3), before placement."""

    #: The people estimated (tall enough), and those skipped.
    people: list[PersonInput]
    skipped: list[SkippedPerson]
    frame: PinholeFrame
    #: ``(N, 4)`` boxes and the refined masks, in frame pixels.
    boxes: np.ndarray
    refined: list[np.ndarray | None]
    requests: list[BodyRequest]
    estimates: list[BodyEstimate]
    faces: np.ndarray
    info: BodyModelInfo

    def occluders(self, i: int) -> np.ndarray | None:
        """The detector masks of the people nearer the camera than person ``i``."""
        nearer = [self.people[j].mask for j in range(len(self.people))
                  if j != i and self.boxes[j, 3] > self.boxes[i, 3] and self.people[j].mask is not None]
        return np.logical_or.reduce(nearer) if nearer else None


def estimate(image_rgb: np.ndarray, camera: Camera, people: list[PersonInput], estimator: BodyEstimator,
             settings: AppearanceSettings = AppearanceSettings(), progress: Progress | None = None) -> Estimated:
    """Steps 1-3 (inputs, prompts, body), shared by every approach that
    starts from the body model. Raises what the estimator raises."""
    if progress is not None:
        progress("loading", 0, 1)
    estimator.load()
    skipped = [SkippedPerson(key=p.key, reason=f"shorter than {MIN_BOX_HEIGHT:.0f} px in the frame")
               for p in people if p.box[3] - p.box[1] < MIN_BOX_HEIGHT]
    people = [p for p in people if p.box[3] - p.box[1] >= MIN_BOX_HEIGHT]
    frame = pinhole_frame(image_rgb, camera)
    boxes = np.array([p.box for p in people], np.float64).reshape(-1, 4)
    refined = refine_masks(boxes, [p.mask for p in people])
    requests = model_requests(frame, people, refined, settings)
    estimates = estimator.estimate(frame.image, camera.intrinsic_matrix, requests, settings.prompts,
                                   progress=part_of(progress, "bodies")) if people else []
    return Estimated(people=people, skipped=skipped, frame=frame, boxes=boxes, refined=refined, requests=requests,
                     estimates=estimates, faces=np.asarray(estimator.faces, np.int64), info=estimator.info())


def prompt_info(settings: PromptSettings, info: BodyModelInfo, landmark_model: str | None) -> PromptInfo:
    return PromptInfo(mode=settings.mode,
                      max_clicks=(len(settings.landmarks) if settings.mode == "all"
                                  else min(settings.max_clicks, info.max_clicks)),
                      min_confidence=settings.min_confidence, stop_fraction=settings.stop_fraction,
                      landmark_model=landmark_model)


def reconstruct(image_rgb: np.ndarray, camera: Camera, people: list[PersonInput], estimator: BodyEstimator,
                settings: AppearanceSettings = AppearanceSettings(), landmark_model: str | None = None,
                progress: Progress | None = None) -> AppearanceResult:
    """Approach A for one frame (see the module docstring). Raises what the
    estimator raises when it cannot run (``sam3d.BodyModelUnavailable``)."""
    start = time.perf_counter()
    h, w = image_rgb.shape[:2]
    est_all = estimate(image_rgb, camera, people, estimator, settings, progress)
    people, skipped, refined, requests, estimates = (est_all.people, est_all.skipped, est_all.refined,
                                                     est_all.requests, est_all.estimates)
    faces, info = est_all.faces, est_all.info
    bodies: list[PersonBody] = []
    meshes: list[tuple[str, np.ndarray]] = []
    for i, (p, est, req, mask) in enumerate(zip(people, estimates, requests, refined)):
        placed = place(camera, CameraFrameBody(est.vertices, est.keypoints, est.rest_height_m),
                       settings.placement, p.anchor)
        world26 = to_canonical(placed.keypoints)
        image26 = to_canonical(project(camera, placed.keypoints))
        box_height = p.box[3] - p.box[1]
        errors = landmark_errors(image26, p.landmarks, box_height, settings.prompts.min_confidence, set(est.clicks))
        iou = None
        if mask is not None:
            drawn, origin = silhouette(camera, placed.vertices, faces, p.box, (h, w))
            iou = silhouette_iou(drawn, origin, mask, est_all.occluders(i))
        bodies.append(PersonBody(
            key=p.key, class_name=p.class_name, mesh=p.key, box=_round(p.box, 2), clicks=list(est.clicks),
            prompt_note=req.candidates.reason if not est.clicks else None,
            masked=req.mask is not None and info.uses_mask,
            placement=BodyPlacement(
                mode=placed.mode, scale=round(placed.scale, 4),
                contact_scale=None if placed.contact_scale is None else round(placed.contact_scale, 4),
                stature_m=round(placed.stature_m, 3), model_stature_m=round(est.rest_height_m, 3),
                support_pitch_m=_round(placed.support_pitch_m), ground_pitch_m=None if p.anchor is None else _round(p.anchor.pitch_m),
                ground_method=p.anchor_method,
                ground_offset_m=None if placed.ground_offset_m is None else round(placed.ground_offset_m, 3),
                lowest_m=round(placed.lowest_m, 3),
                lean_deg=None if not np.isfinite(placed.lean_deg) else round(placed.lean_deg, 1),
                world_transform=placed.to_world.as_model()),
            reprojection=reprojection_report(errors, box_height),
            silhouette_iou=None if iou is None else round(iou, 3),
            keypoints_world=[None if not np.isfinite(q).all() else _round(q) for q in world26],
            keypoints_image=[None if not np.isfinite(q).all() else _round(q, 2) for q in image26],
            params=est.params, notes=list(placed.notes)))
        meshes.append((p.key, placed.vertices.astype(np.float32)))
    result = FrameBodies(
        approach="appearance", created_at=datetime.now(timezone.utc), width=w, height=h, model=info,
        prompts=prompt_info(settings.prompts, info, landmark_model),
        placement=settings.placement, people=bodies, skipped=skipped, landmarks=list(LANDMARKS),
        elapsed_s=round(time.perf_counter() - start, 3))
    return AppearanceResult(result, meshes, faces)
