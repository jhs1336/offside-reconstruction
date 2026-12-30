"""Touches in a run of frames, in two stages.

**Stage 1, candidates** (``find_touches``): trajectory breaks, checked
against the players' feet and heads and the ball-action spotter, scored
(``trajectory``, ``interaction``, ``spotter``, ``scoring``); and the
spotter's peaks with no break near them.

**Stage 2, the contact frame** (``refine_touches``): each candidate's
window looked at frame by frame (``refine``), its frames ranked by how
likely each is the contact frame; the most likely becomes the touch's
frame.

The app's scan and the benchmark both call these.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .interaction import InteractionSettings, PersonPose, interact
from .refine import FrameModel, RefineSettings, refine
from .scoring import SPOTTER_RADIUS, FrameRule, Touch, TouchModel, default_model, score, spotter_touch
from .spotter import SpotterScores
from .trajectory import BallObservations, TrajectoryEvent, TrajectorySettings, detect_events

#: How far back (frames) an onset's path is extended to find the foot.
ONSET_BACK_FRAMES = 6
#: A spotter peak at least this strong, and further than ``SPOTTER_ALONE_GAP``
#: frames from every break's touch, is a touch of its own.
SPOTTER_ALONE_MIN = 0.5
SPOTTER_ALONE_GAP = 6

People = Callable[[TrajectoryEvent], dict[int, list[PersonPose]]] | dict[int, list[PersonPose]] | None


def ball_points(observations: BallObservations) -> dict[int, tuple[float, float]]:
    return {k: (float(observations.positions[k, 0]), float(observations.positions[k, 1]))
            for k in range(len(observations)) if np.isfinite(observations.positions[k, 0])}


def onset_path(event: TrajectoryEvent, observations: BallObservations) -> dict[int, tuple[float, float]]:
    """An onset's path extended backwards over the undetected frames before
    it (each frame's pixels approximated by the contact frame's)."""
    first = int(np.ceil(event.time))
    vx, vy = event.velocity_out
    out = {}
    for f in range(max(first - ONSET_BACK_FRAMES, 0), first):
        if np.isfinite(observations.positions[f, 0]):
            continue
        dt = f - event.time
        out[f] = (event.point[0] + vx * dt, event.point[1] + vy * dt)
    return out


def nearest_ball(ball: dict[int, tuple[float, float]], frame: int, radius: int = SPOTTER_RADIUS
                 ) -> tuple[float, float] | None:
    """The detected ball nearest in time to ``frame``, within ``radius`` frames."""
    for d in range(radius + 1):
        for f in (frame - d, frame + d):
            if f in ball:
                return ball[f]
    return None


def spotter_peaks(spotter: SpotterScores, touches: list[Touch], min_score: float = SPOTTER_ALONE_MIN,
                  gap: int = SPOTTER_ALONE_GAP) -> list[int]:
    """The spotter's peaks with no touch within ``gap`` frames."""
    taken = [t.frame for t in touches] + [t.event.frame for t in touches if t.event is not None]
    return [p for p in spotter.peaks(min_score) if all(abs(p - f) > gap for f in taken)]


def find_touches(observations: BallObservations, people: People = None,
                 trajectory: TrajectorySettings | None = None, interaction: InteractionSettings | None = None,
                 rule: FrameRule = "trajectory", model: TouchModel | None = None,
                 spotter: SpotterScores | None = None, use_trajectory: bool = True,
                 spotter_alone_min: float = SPOTTER_ALONE_MIN) -> list[Touch]:
    """Every touch, in time order. ``people``: frame -> people with
    keypoints, or a function giving them around an event (``None``: the
    trajectory alone). ``spotter``: the spotter's scores, indexed like
    ``observations`` (``None``: without it). ``use_trajectory`` false
    keeps only the spotter's own touches (to measure it alone)."""
    ball = ball_points(observations)
    warps = {k: observations.warps[k] for k in range(len(observations))}
    touches = []
    events = detect_events(observations, trajectory) if use_trajectory else []
    for event in events:
        found = None
        if people is not None:
            around = people(event) if callable(people) else people
            path = {**onset_path(event, observations), **ball} if event.onset else ball
            found = interact(event.time, event.point, event.velocity_out, around, warps, path, interaction)
        evidence = spotter.evidence(event.frame, SPOTTER_RADIUS) if spotter is not None else None
        if event.onset:  # its frame: the spotter's peak, else where the foot met the extended path
            touch = score(event, found, model, "spotter" if rule == "spotter" else "interaction", evidence,
                          fallback="interaction")
        else:
            touch = score(event, found, model, rule, evidence)
        touches.append(touch)
    if spotter is not None:
        alone = (model or default_model(True, with_spotter=True)).alone
        for p in spotter_peaks(spotter, touches, spotter_alone_min):
            point = nearest_ball(ball, p)
            found = None
            if people is not None and not callable(people) and point is not None:
                found = interact(float(p), point, (0.0, 0.0), people, warps, ball, interaction)
            touches.append(spotter_touch(p, spotter.evidence(p, 0), point, found, alone))
    return sorted(touches, key=lambda t: t.frame)


def refine_touches(touches: list[Touch], observations: BallObservations, people: People = None, candidates=None,
                   spotter: SpotterScores | None = None, settings: RefineSettings | None = None,
                   model: FrameModel | None = None, trajectory: TrajectorySettings | None = None,
                   interaction: InteractionSettings | None = None, min_confidence: float = 0.0) -> list[Touch]:
    """Stage 2 for every touch at least ``min_confidence``: its window's
    frames ranked (``refine.refine``), and the most likely one made its
    frame (``frame_source`` "refined"; stage 1's kept in
    ``stage1_frame``). ``candidates``: every ball candidate per frame,
    indexed like ``observations``. In time order."""
    for t in touches:
        if t.confidence < min_confidence:
            continue
        around = (people(t.event) if t.event is not None else None) if callable(people) else people
        r = refine(t.frame, t.event, observations, around, candidates, spotter, settings, model, trajectory,
                   interaction)
        if r is None:
            continue
        t.refinement, t.stage1_frame = r, t.frame
        t.frame, t.frame_source = r.best, "refined"
    return sorted(touches, key=lambda t: t.frame)
