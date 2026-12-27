"""Detect and track the people through a run of frames.

For each frame, in order: the detector finds the people
(``PlayerDetector``, duplicates merged as for a single frame); the camera's
motion since the previous frame is measured (``gmc``), when the tracker
uses it or cuts are looked for; and the tracker (``trackers``) predicts,
associates, starts and retires its tracks. The ball is not tracked.

At the end every confirmed track's whole history becomes observations
(``models``): track ID, frame timestamp and the detection itself; the
people no confirmed track took are kept as ``untracked``. Tracks
are kept only within one continuous shot: at a frame listed in ``cuts``
(the first frame of a new shot) the tracker starts afresh with new IDs, and
with ``reset_on_lost_motion`` also wherever the camera's motion cannot be
measured, which is what a cut looks like to the motion estimate.

With ``refine`` and ``embed`` the finished tracks get a second pass
(``refine``): every ``embed_every``-th frame's people are embedded
(``appearance``) while the image is at hand, and at the end tracks are cut
where their looks change at an overlap and the pieces that are one person
are joined (docs/experiments/tracking-occlusion.md). A joined track keeps
the ID of its first piece; a piece cut off and joined to nothing gets a
new ID.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from datetime import datetime, timezone

import numpy as np

from ..detection import PERSON_CLASSES, Detection, PlayerDetector
from ..detection.kit import describe
from .gmc import SparseFlowGmc
from .models import (
    FrameDetection,
    FrameTime,
    PlayerTrack,
    PlayerTracking,
    TrackedFrame,
    TrackerInfo,
    TrackObservation,
)
from .refine import Refiner, RefineSettings
from .trackers import BOTSORT, Tracker, TrackerSettings

#: People at least this confident are left out of the camera-motion estimate.
MASK_CONFIDENCE = 0.3

Progress = Callable[[int, int], None]
Observer = Callable[[int, np.ndarray, list[Detection]], None]
Looked = Callable[[int, list[Detection], np.ndarray], None]
#: ``(N, D)`` L2-normalised appearance embeddings of an image's ``(N, 4)`` boxes.
Embed = Callable[[np.ndarray, np.ndarray], np.ndarray]


def track_frames(frames: Iterable[tuple[FrameTime, np.ndarray]], detector: PlayerDetector,
                 settings: TrackerSettings = BOTSORT, fps: float = 25.0, cuts: Iterable[int] = (),
                 reset_on_lost_motion: bool = False, total: int | None = None,
                 progress: Progress | None = None, observe: Observer | None = None,
                 refine: RefineSettings | None = None, embed: Embed | None = None,
                 embed_every: int = 2, looked: Looked | None = None) -> PlayerTracking:
    """Track the people through ``frames`` (each its time and RGB image, in
    order, at the video's frame rate ``fps``). ``cuts`` are frame indices
    where a new shot starts. ``observe``, when given, is called with each
    frame's index, image and detected people, while the image is at hand
    (e.g. to collect their colours for the teams, ``teams.TrackColours``).
    ``refine`` and ``embed``: the second pass (see the module doc);
    ``looked`` is given the embeddings it is made with, frame by frame."""
    start = time.perf_counter()
    cut_frames = set(int(c) for c in cuts)
    tracker = Tracker(settings, fps)
    gmc = SparseFlowGmc() if settings.camera_motion or reset_on_lost_motion else None
    times: list[FrameTime] = []
    detections: list[list[Detection]] = []
    frame_rows: list[dict] = []
    refining = refine is not None and embed is not None
    frame_boxes: list[np.ndarray] = []
    motions: list[np.ndarray | None] = []
    looks: list[np.ndarray | None] = []
    info = None
    width = height = 0
    warnings: list[str] = []
    for k, (when, image) in enumerate(frames):
        height, width = image.shape[:2]
        result = detector.detect(image)
        info = info or result.detector
        for w in result.warnings:
            if w not in warnings:
                warnings.append(w)
        people = [d for d in result.detections if d.class_name in PERSON_CLASSES]
        boxes = np.array([d.box.as_list() for d in people], np.float64).reshape(-1, 4)
        scores = np.array([d.confidence for d in people], np.float64)
        motion, measured, reset = None, False, False
        if gmc is not None:
            if when.frame_index in cut_frames:
                gmc.reset()
            estimate = gmc.apply(image, boxes[scores >= MASK_CONFIDENCE])
            motion, measured = estimate.affine, estimate.ok
        if k > 0 and (when.frame_index in cut_frames or (reset_on_lost_motion and not measured)):
            tracker.reset()
            reset = True
        kits = valid = None
        if (settings.appearance or settings.kit_gate is not None) and len(people):
            kits, valid = describe(image, boxes)
        tracker.update(boxes, scores, kits, valid, motion)
        if refining:
            frame_boxes.append(boxes)
            motions.append(motion)
            looks.append(embed(image, boxes) if k % max(1, embed_every) == 0 and len(boxes) else None)
            if looked is not None and looks[-1] is not None:
                looked(when.frame_index, people, looks[-1])
        if observe is not None:
            observe(when.frame_index, image, people)
        times.append(when)
        detections.append(people)
        frame_rows.append({"detections": len(people), "camera_motion": measured, "reset": reset})
        if progress is not None:
            progress(k + 1, total or 0)
    if info is None:
        raise ValueError("No frames to track.")

    observations: list[TrackObservation] = []
    tracks: list[PlayerTrack] = []
    tracked = np.zeros(len(times), np.int64)
    taken: set[tuple[int, int]] = set()
    finished = tracker.finish()
    histories = [[(frame - 1, index) for frame, index in t.history] for t in finished]
    ids = [t.id for t in finished]
    if refining:
        cuts_at = [k for k, r in enumerate(frame_rows) if r["reset"]]
        histories, ids = _refined(histories, ids, frame_boxes, looks, motions, fps, refine, cuts_at)
    for track_id, seen in zip(ids, histories):
        rows = []
        for position, index in seen:
            taken.add((position, index))
            when = times[position]
            rows.append(TrackObservation(track_id=track_id, frame_index=when.frame_index, pts=when.pts,
                                         time_s=when.time_s, detection=detections[position][index]))
            tracked[position] += 1
        observations.extend(rows)
        tracks.append(summarise(track_id, rows, seen[-1][0] - seen[0][0] + 1))
    observations.sort(key=lambda o: (o.frame_index, o.track_id))
    untracked = [FrameDetection(frame_index=when.frame_index, pts=when.pts, time_s=when.time_s, detection=d)
                 for position, (when, people) in enumerate(zip(times, detections))
                 for index, d in enumerate(people) if (position, index) not in taken]
    untracked.sort(key=lambda u: (u.frame_index, u.detection.id))
    resets = sum(r["reset"] for r in frame_rows)
    if resets:
        warnings.append(f"The picture cut to another view {resets} time{'s' if resets > 1 else ''}; "
                        "track IDs start afresh after each cut.")
    return PlayerTracking(
        created_at=datetime.now(timezone.utc),
        tracker=TrackerInfo(name=settings.name, settings=settings.as_dict(),
                            refine={**refine.as_dict(), "embed_every": embed_every} if refining else None),
        detector=info, width=width, height=height,
        frames=[TrackedFrame(frame_index=w.frame_index, pts=w.pts, time_s=w.time_s, tracked=int(n), **r)
                for w, n, r in zip(times, tracked, frame_rows)],
        tracks=tracks, observations=observations, untracked=untracked, warnings=warnings,
        elapsed_s=round(time.perf_counter() - start, 3),
    )


def _refined(histories, ids, boxes, looks, motions, fps, settings, cuts):
    """The second pass over the finished tracks, and each refined track's ID."""
    dim = next((f.shape[1] for f in looks if f is not None and len(f)), 1)
    features = [f if f is not None else np.zeros((len(b), dim), np.float32) for f, b in zip(looks, boxes)]
    valid = [np.full(len(b), f is not None) for f, b in zip(looks, boxes)]
    refined = Refiner(boxes, features, valid, motions, fps, settings, cuts).run(histories)
    owner = {row: track_id for track_id, rows in zip(ids, histories) for row in rows}
    fresh = max(ids, default=0) + 1
    used: set[int] = set()
    out_ids = []
    for rows in refined:
        track_id = owner[rows[0]]
        if track_id in used:
            track_id, fresh = fresh, fresh + 1
        used.add(track_id)
        out_ids.append(track_id)
    return refined, out_ids


def summarise(track_id: int, rows: list[TrackObservation], span: int) -> PlayerTrack:
    """A track's role by score-weighted vote, its extent and its gaps."""
    votes: dict[str, float] = {}
    for o in rows:
        d = o.detection
        for cls, score in (d.class_scores or {d.class_name: d.confidence}).items():
            if cls in PERSON_CLASSES:
                votes[cls] = votes.get(cls, 0.0) + float(score)
    ordered = dict(sorted(((c, round(v, 3)) for c, v in votes.items()), key=lambda kv: -kv[1]))
    return PlayerTrack(
        track_id=track_id, class_name=next(iter(ordered)) if ordered else rows[0].detection.class_name,
        class_votes=ordered,
        first_frame_index=rows[0].frame_index, last_frame_index=rows[-1].frame_index,
        first_time_s=rows[0].time_s, last_time_s=rows[-1].time_s,
        observations=len(rows), missing_frames=max(0, span - len(rows)),
        mean_confidence=round(float(np.mean([o.detection.confidence for o in rows])), 4),
    )


def source_frames(source, first: int, last: int) -> Iterable[tuple[FrameTime, np.ndarray]]:
    """Frames ``first`` to ``last`` (video frame indices, inclusive) of a
    ``camera_tracking.source.FrameSource``, with their times."""
    for index in range(first, last + 1):
        yield FrameTime(frame_index=index, pts=source.pts(index), time_s=source.time_s(index)), source.image(index)
