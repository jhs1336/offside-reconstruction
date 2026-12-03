"""Find the touches in a stretch of video, one chunk at a time.

A whole half is about 70,000 frames, and every frame needs the ball
detector (about 0.2 s each), so the stretch is cut into chunks of
``chunk_frames`` that are scanned, and saved, one after another: a scan
can be stopped and resumed, and the touches of the chunks done so far can
be looked at while the rest runs. Each chunk is scanned with
``overlap`` frames either side, so that no break near its edge lacks the
ball's path on one side; only the touches inside the chunk itself are kept.

For each chunk:

1. **Shots**: the camera scan (``calibration.camera_tracking.scan``, the
   cheap first pass of camera tracking) finds the cuts; nothing is
   followed across one.
2. **The ball** is detected and tracked in every frame
   (``ball.pipeline.track_ball``), with the camera's motion measured. The
   same decoded frames feed the **ball-action spotter**
   (``passes.spotter``), when it is available.
3. **Breaks** in its detected path (``trajectory``).
4. **People** are detected, and their keypoints estimated, only in the
   frames around each break and each strong spotter peak
   (``people_frames`` either side; further back for an onset): the
   expensive part runs where it matters.
5. Each break is scored as a **touch**, and each spotter peak with no
   break near it becomes one (``touches.find_touches``).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..ball.models import BallTrack
from ..ball.pipeline import track_ball
from ..detection import PERSON_CLASSES
from ..tracking import source_frames
from .interaction import InteractionSettings, PersonPose
from .models import ScanChunk, SpotterRecord, TouchRecord
from .scoring import DEFAULT_THRESHOLD, FrameRule, Touch, TouchModel
from .spotter import Spotter, SpotterScores
from .touches import ONSET_BACK_FRAMES, SPOTTER_ALONE_MIN, find_touches
from .trajectory import BallObservations, TrajectorySettings, detect_events

Progress = Callable[[str, int, int], None]


@dataclass(frozen=True)
class ScanSettings:
    chunk_frames: int = 750
    overlap: int = 50
    #: Frames either side of a break whose people are detected.
    people_frames: int = 4
    threshold: float = DEFAULT_THRESHOLD
    #: The contact frame: the trajectory's. On the first 32 labelled
    #: contacts it was exact for 68% (96% within a frame); the spotter's
    #: peak for 36% (``docs/experiments/pass-detection.md``).
    rule: FrameRule = "trajectory"
    #: A spotter peak this strong with no break near it is a touch.
    spotter_alone_min: float = SPOTTER_ALONE_MIN
    trajectory: TrajectorySettings = field(default_factory=TrajectorySettings)
    interaction: InteractionSettings = field(default_factory=InteractionSettings)


def chunks(first: int, last: int, size: int) -> list[tuple[int, int]]:
    return [(a, min(a + size - 1, last)) for a in range(first, last + 1, size)]


def find_cuts(source, first: int, last: int) -> list[int]:
    """First frames of new shots within ``first..last`` (a transition's
    frames belong to neither shot, so both ends start one)."""
    from ..calibration.camera_tracking.pipeline import scan

    out = set()
    for b in scan(source, first, last).boundaries:
        for frame in (b.last_frame + 1, b.first_frame):
            if first < frame <= last:
                out.add(int(frame))
    return sorted(out)


def observations_of(track: BallTrack, first: int, last: int, fps: float) -> BallObservations:
    """The ball tracker's detected points (the detections' own centres, not
    the smoothed track), the camera's motion, cuts and kicks, for frames
    ``first..last`` (index ``k`` = frame ``first + k``)."""
    out = BallObservations.empty(last - first + 1, fps)
    for f in track.frames:
        k = f.frame_index - first
        if 0 <= k < len(out):
            if f.camera is not None:
                out.warps[k] = np.asarray(f.camera, float).reshape(2, 3)
            out.cuts[k] = f.cut
    for p in track.points:
        k = p.frame_index - first
        if p.source != "detected" or p.detection is None or not 0 <= k < len(out):
            continue
        out.positions[k] = (p.detection.x, p.detection.y)
        out.sizes[k] = p.detection.size
        out.kicks[k] = p.kick
    return out


def people_frames_for(events, first: int, last: int, settings: ScanSettings,
                      peaks: list[int] = ()) -> list[int]:
    """Frames (offsets from ``first``) whose people are needed: around
    each break, and each spotter peak (offsets too)."""
    wanted = set()
    centres = [(int(np.floor(e.time + 0.5)), ONSET_BACK_FRAMES if e.onset else 0) for e in events]
    centres += [(p, 0) for p in peaks]
    for centre, back in centres:
        for k in range(centre - settings.people_frames - back, centre + settings.people_frames + 1):
            if 0 <= k <= last - first:
                wanted.add(k)
    return sorted(wanted)


def detect_people(image: np.ndarray, detector, estimator) -> list[PersonPose]:
    detections = [d for d in detector.detect(image).detections if d.class_name in PERSON_CLASSES]
    if not detections:
        return []
    boxes = np.array([d.box.as_list() for d in detections], float)
    poses = estimator.estimate(image, boxes)
    return [PersonPose(None, b, p) for b, p in zip(boxes, poses)]


def touch_record(t: Touch, first: int, source, threshold: float) -> TouchRecord:
    frame = first + t.frame
    i = t.interaction
    found = i is not None and np.isfinite(i.distance)
    e = t.event
    return TouchRecord(
        id=f"t{frame}", frame_index=frame, pts=source.pts(frame), time_s=round(source.time_s(frame), 4),
        contact_time=round(first + t.time, 2), frame_source=t.frame_source,
        trajectory_frame_index=first + e.frame if e is not None else None, point=t.point,
        confidence=t.confidence, shown=t.confidence >= threshold, kind=t.kind,
        onset=e.onset if e is not None else False, part=t.part, toucher_box=t.box,
        distance=round(float(i.distance), 3) if found else None,
        speed_in_ms=e.speed_in_ms if e is not None else None, speed_out_ms=e.speed_out_ms if e is not None else None,
        angle_deg=e.angle_deg if e is not None else 0.0, gain=e.gain if e is not None else 0.0,
        action=t.action, spotter_score=round(t.spotter.action, 3) if t.spotter is not None else None)


def _feeding(frames, stream):
    """The frames, each also given to the spotter's stream."""
    for item in frames:
        stream.push(item[1])
        yield item


def scan_chunk(source, first: int, last: int, bounds: tuple[int, int], ball_detector, player_detector, estimator,
               settings: ScanSettings = ScanSettings(), fps: float = 25.0, ball_threshold: float | None = None,
               model: TouchModel | None = None, progress: Progress | None = None,
               lock=None, spotter: Spotter | None = None) -> ScanChunk:
    """The touches in frames ``first..last`` of ``source`` (a
    ``camera_tracking.FrameSource``), scanned with ``settings.overlap``
    frames either side within ``bounds`` (the whole scan's range).
    ``player_detector`` and ``estimator`` may be ``None`` (the trajectory
    alone), and ``spotter`` too. ``lock``: held while the people's
    networks run."""
    start = time.perf_counter()
    a = max(bounds[0], first - settings.overlap)
    b = min(bounds[1], last + settings.overlap)
    total = b - a + 1

    def report(stage: str, done: int, count: int) -> None:
        if progress is not None:
            progress(stage, done, count)

    cuts = find_cuts(source, a, b) if b > a else []
    report("ball", 0, total)
    frames = source_frames(source, a, b)
    stream = spotter.stream(0) if spotter is not None else None  # indexed like the observations
    if stream is not None:
        frames = _feeding(frames, stream)
    track = track_ball(frames, ball_detector, fps=fps, cuts=cuts, total=total,
                       progress=lambda done, count: report("ball", done, count), threshold=ball_threshold)
    observations = observations_of(track, a, b, fps)
    scores: SpotterScores | None = stream.finish() if stream is not None else None
    warnings = list(track.warnings)
    people: dict[int, list[PersonPose]] | None = None
    needed: list[int] = []
    if player_detector is not None and estimator is not None:
        events = [e for e in detect_events(observations, settings.trajectory)]
        peaks = scores.peaks(settings.spotter_alone_min) if scores is not None else []
        needed = people_frames_for(events, a, b, settings, peaks)
        people = {}
        for n, k in enumerate(needed):
            image = source.image(a + k)
            if lock is not None:
                with lock:
                    people[k] = detect_people(image, player_detector, estimator)
            else:
                people[k] = detect_people(image, player_detector, estimator)
            report("people", n + 1, len(needed))
    else:
        warnings.append("The players were not looked at: touches come from the ball's path alone.")
    touches = find_touches(observations, people, settings.trajectory, settings.interaction, settings.rule, model,
                           spotter=scores, spotter_alone_min=settings.spotter_alone_min)
    kept = [touch_record(t, a, source, settings.threshold) for t in touches if first <= a + t.frame <= last]
    record = None
    if scores is not None:
        mine = SpotterScores(a, scores.probs).between(first, last).to_json()
        record = SpotterRecord(first_frame_index=mine["first_frame_index"], columns=mine["columns"],
                               probs=mine["probs"])
    return ScanChunk(first_frame_index=first, last_frame_index=last, touches=kept,
                     cuts=[c for c in cuts if first <= c <= last],
                     detected_balls=int(np.isfinite(observations.positions[first - a:last - a + 1, 0]).sum()),
                     people_frames=len(needed), elapsed_s=round(time.perf_counter() - start, 2),
                     warnings=sorted(set(warnings)), spotter=record)
