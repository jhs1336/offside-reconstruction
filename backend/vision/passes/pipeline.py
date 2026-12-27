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
   followed across one. A shot whose people are all far larger than players
   in play is a **close-up** and is left out (``close_up``): the ball's
   detector takes other things for the ball there, and it is the slow part.
2. **The ball** is detected and tracked in every frame
   (``ball.pipeline.track_ball``), with the camera's motion measured. The
   **ball-action spotter** (``passes.spotter``), when it is available, sees
   the whole chunk, close-ups too, and never less than one of its own
   windows (``spot``): with fewer frames it scores the same touch far lower.
3. **Breaks** in its detected path (``trajectory``).
4. **People** are detected, and their keypoints estimated, only in the
   frames around each break and each strong spotter peak
   (``people_frames`` either side; further back for an onset): the
   expensive part runs where it matters.
5. **Stage 1**: each break is scored as a **touch** (a candidate), and
   each spotter peak with no break near it becomes one
   (``touches.find_touches``).
6. **Stage 2**: each candidate's window (``refine.radius`` frames either
   side, the same frames whose people were detected) is looked at frame
   by frame: the ball at the video's frame rate, weak detections on its
   fitted paths included, and the toucher's foot; every frame is given a
   probability of being the contact frame (``touches.refine_touches``).
7. **Passes**: the people are detected in every third frame of each likely
   touch's flight too, and followed to whoever has the ball next: who played
   it, to whom, and the ball's way there (``linking``, ``receiver``). A ball
   that cannot be followed otherwise is followed by faint sightings (``faint``).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field

import numpy as np

from ..ball.models import BallTrack
from ..ball.pipeline import track_ball
from ..detection import PERSON_CLASSES
from ..teams.colours import describe, hex_colour
from ..tracking import source_frames
from .faint import FaintSettings, add_faint
from .interaction import InteractionSettings, PersonPose
from .linking import LinkSettings, Pass, find_passes, flight_frames, team_of, two_kits
from .models import (
    BallPoint,
    PassPerson,
    PassRecord,
    ReceiverOption,
    RefinedFrame,
    RefinementRecord,
    ScanChunk,
    SpotterRecord,
    TouchRecord,
)
from .receiver import ReceiverSettings
from .refine import FrameModel, RefineSettings
from .scoring import DEFAULT_THRESHOLD, FrameRule, Touch, TouchModel
from .spotter import STRIDE, Spotter, SpotterScores
from .touches import ONSET_BACK_FRAMES, SPOTTER_ALONE_MIN, find_touches, refine_touches
from .trajectory import BallObservations, TrajectorySettings, detect_events, to_reference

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
    #: Stage 2 (off: stage 1's frames are kept), for every candidate at
    #: least ``refine_min_confidence``.
    stage2: bool = True
    refine: RefineSettings = field(default_factory=RefineSettings)
    refine_min_confidence: float = 0.0
    link: LinkSettings = field(default_factory=LinkSettings)
    receiver: ReceiverSettings = field(default_factory=ReceiverSettings)
    #: The ball seen only faintly, for following a pass.
    faint: FaintSettings = field(default_factory=FaintSettings)
    #: The people are looked at in every this many frames of a flight.
    flight_step: int = 3
    #: A shot is a close-up when half the people in it are taller than this
    #: share of the picture. In 2,987 frames of play it was 0.21 at most;
    #: in two broadcast halves 21% of the frames were above this, none of play.
    close_up_height: float | None = 0.45


#: Team-mates kept with a pass, likeliest first.
OPTIONS = 3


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


def ball_candidates(track: BallTrack, first: int, last: int) -> list[np.ndarray]:
    """Every ball candidate the detector gave in frames ``first..last``,
    ``(N, 5)`` ``x, y, width, height, score`` each (stage 2 takes weak
    ones on the ball's fitted path)."""
    out = [np.zeros((0, 5)) for _ in range(last - first + 1)]
    for f in track.frames:
        k = f.frame_index - first
        if 0 <= k < len(out) and f.detections:
            out[k] = np.array([[d.x, d.y, d.width, d.height, d.confidence] for d in f.detections], float)
    return out


def people_frames_for(events, first: int, last: int, settings: ScanSettings,
                      peaks: list[int] = ()) -> list[int]:
    """Frames (offsets from ``first``) whose people are needed: around
    each break, and each spotter peak (offsets too), for stage 1 and for
    stage 2's window."""
    wanted = set()
    centres = [(int(np.floor(e.time + 0.5)), ONSET_BACK_FRAMES if e.onset else 0) for e in events]
    centres += [(p, 0) for p in peaks]
    reach = max(settings.people_frames, settings.refine.radius + 1)
    for centre, back in centres:
        for k in range(centre - reach - back, centre + reach + 1):
            if 0 <= k <= last - first:
                wanted.add(k)
    return sorted(wanted)


def detect_people(image: np.ndarray, detector, estimator=None) -> list[PersonPose]:
    """The people of a frame, with their clothes' colours, and their keypoints
    given an ``estimator``."""
    detections = [d for d in detector.detect(image).detections if d.class_name in PERSON_CLASSES]
    if not detections:
        return []
    boxes = np.array([d.box.as_list() for d in detections], float)
    poses = estimator.estimate(image, boxes) if estimator is not None else [None] * len(boxes)
    colours = describe(image, boxes)
    return [PersonPose(None, b, p, d.class_name, d.confidence, *((look, swatch) if ok else (None, None)))
            for b, p, d, look, swatch, ok in zip(boxes, poses, detections, colours.features, colours.swatches,
                                                 colours.valid)]


def shots_of(first: int, last: int, cuts: Sequence[int]) -> list[tuple[int, int]]:
    starts = [first, *(c for c in sorted(set(cuts)) if first < c <= last)]
    return list(zip(starts, [s - 1 for s in starts[1:]] + [last]))


def close_up(source, first: int, last: int, detector, height: float) -> bool:
    """Whether a shot shows people far larger than players in play, in each
    of three frames of it. One without anybody is not taken for one."""
    for f in sorted({first + round(share * (last - first)) for share in (1 / 6, 1 / 2, 5 / 6)}):
        image = source.image(f)
        tall = [(d.box.y_max - d.box.y_min) / image.shape[0] for d in detector.detect(image).detections
                if d.class_name in PERSON_CLASSES and d.confidence >= 0.4]
        if not tall or float(np.median(tall)) < height:
            return False
    return True


def stretches(shots: Sequence[tuple[int, int]], left_out: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """The shots to search, those next to each other joined."""
    out: list[tuple[int, int]] = []
    for a, b in shots:
        if (a, b) in left_out:
            continue
        if out and out[-1][1] == a - 1:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def refinement_record(t: Touch, first: int) -> RefinementRecord | None:
    r = t.refinement
    if r is None:
        return None

    def finite(v: float, digits: int = 3) -> float | None:
        return round(float(v), digits) if v is not None and np.isfinite(v) else None

    frames = [RefinedFrame(frame_index=first + f.frame, probability=f.probability, ball=f.ball,
                           ball_source=f.ball_source, toucher_box=f.box, part=f.part, part_point=f.part_point,
                           distance=finite(f.distance), break_probability=finite(f.break_mass),
                           spotter=finite(f.spotter) if f.spotter is not None else None)
              for f in r.frames]
    return RefinementRecord(first_frame_index=frames[0].frame_index, last_frame_index=frames[-1].frame_index,
                      frames=frames, candidates=[first + f for f in r.candidates],
                      contact_time=round(first + r.contact_time, 2) if r.contact_time is not None else None,
                      weak_detections=r.weak, model=str(r.model.get("source") or r.model.get("fitted_at") or ""))


def touch_record(t: Touch, first: int, source, threshold: float) -> TouchRecord:
    frame = first + t.frame
    stage1 = first + (t.stage1_frame if t.stage1_frame is not None else t.frame)
    i = t.interaction
    found = i is not None and np.isfinite(i.distance)
    e = t.event
    return TouchRecord(
        id=f"t{stage1}", frame_index=frame, pts=source.pts(frame), time_s=round(source.time_s(frame), 4),
        contact_time=round(first + t.time, 2), frame_source=t.frame_source,
        stage1_frame_index=stage1 if t.refinement is not None else None, refinement=refinement_record(t, first),
        trajectory_frame_index=first + e.frame if e is not None else None, point=t.point,
        confidence=t.confidence, shown=t.confidence >= threshold, kind=t.kind,
        onset=e.onset if e is not None else False, part=t.part, toucher_box=t.box,
        distance=round(float(i.distance), 3) if found else None,
        speed_in_ms=e.speed_in_ms if e is not None else None, speed_out_ms=e.speed_out_ms if e is not None else None,
        angle_deg=e.angle_deg if e is not None else 0.0, gain=e.gain if e is not None else 0.0,
        action=t.action, spotter_score=round(t.spotter.action, 3) if t.spotter is not None else None)


def pass_record(p: Pass, touch: Touch, first: int, source, observations: BallObservations,
                shirts: tuple[str | None, str | None], threshold: float) -> PassRecord:
    """``first``: the video frame that index 0 of ``observations`` is;
    ``shirts``: the colours of teams 0 and 1 (``_swatches``)."""

    def person(key: int) -> PassPerson:
        path = p.people[key]
        end = p.prediction.flight.end if p.prediction is not None else p.contact
        last = max((f for f in path.boxes if f <= end), default=min(path.boxes))
        return PassPerson(box=path.boxes.get(p.contact), last_box=path.boxes[last], last_frame_index=first + last,
                          team=path.team, colour=shirts[path.team] if path.team is not None else None)

    options, ball, nobody = [], [], None
    if p.prediction is not None:
        nobody = round(p.prediction.nobody, 3)
        flight = p.prediction.flight
        for c in p.prediction.candidates[:OPTIONS]:
            options.append(ReceiverOption(person=person(c.key), probability=round(c.probability, 3),
                                          angle_deg=round(c.angle_deg, 1), miss_m=round(c.miss_m, 2),
                                          now_m=round(c.now_m, 2)))
        reference = to_reference(observations)
        back = np.linalg.inv(reference[p.contact])
        for f, (x, y) in zip(flight.frames, flight.points):
            m = back @ reference[f]
            u, v = m[:2, :2] @ (x, y) + m[:2, 2]
            ball.append(BallPoint(frame_index=first + f, point=(round(x, 1), round(y, 1)),
                                  at_contact=(round(float(u), 1), round(float(v), 1))))
    frame = first + p.contact
    end = first + (p.prediction.flight.end if p.prediction is not None else p.contact)
    stage1 = first + (touch.stage1_frame if touch.stage1_frame is not None else touch.frame)
    return PassRecord(id=f"p{stage1}", touch_id=f"t{stage1}", frame_index=frame, pts=source.pts(frame),
                      time_s=round(source.time_s(frame), 4), end_frame_index=end,
                      end_time_s=round(source.time_s(end), 4), outcome=p.outcome, confidence=p.confidence,
                      shown=p.confidence >= threshold, passer=person(p.passer),
                      receiver=person(p.receiver) if p.receiver is not None else None,
                      receiver_probability=None if p.receiver_probability is None else round(p.receiver_probability, 3),
                      options=options,
                      nobody=nobody, ball=ball)


def _swatches(people: dict[int, list[PersonPose]], kits: np.ndarray | None) -> tuple[str | None, str | None]:
    """The two kits' shirt colours: the median of the players wearing each."""
    if kits is None:
        return None, None
    worn: tuple[list, list] = ([], [])
    for here in people.values():
        for p in here:
            if p.look is not None and p.swatch is not None and p.class_name in ("player", "person"):
                worn[team_of([p.look], kits)].append(p.swatch)
    return tuple(hex_colour(np.median(w, axis=0)) if w else None for w in worn)


def spot(source, first: int, last: int, spotter: Spotter, progress: Progress | None = None) -> SpotterScores:
    """The spotter's scores for frames ``first..last``. A stretch shorter than
    its window is seen with the video's frames either side: padded with
    nothing instead, a pass it scored 0.99 in a longer stretch came to 0.35."""
    short = max(spotter.clip * STRIDE - (last - first + 1), 0)
    end = len(source) - 1
    a = max(first - (short + 1) // 2, 0)
    b = min(max(last + short // 2, a + spotter.clip * STRIDE - 1) if short else last, end)
    a = max(min(a, b - spotter.clip * STRIDE + 1), 0) if short else a
    stream = spotter.stream(a)
    for f in range(a, b + 1):
        stream.push(source.image(f))
        if progress is not None:
            progress("actions", f - a + 1, b - a + 1)
    return stream.finish().between(first, last)


@dataclass
class _Searched:
    """What one stretch of a chunk gave; frames are the video's."""

    touches: list[TouchRecord]
    passes: list[PassRecord] | None
    balls: list[int]
    people_frames: int
    warnings: list[str]


def scan_chunk(source, first: int, last: int, bounds: tuple[int, int], ball_detector, player_detector, estimator,
               settings: ScanSettings = ScanSettings(), fps: float = 25.0, ball_threshold: float | None = None,
               model: TouchModel | None = None, progress: Progress | None = None,
               lock=None, spotter: Spotter | None = None, frame_model: FrameModel | None = None) -> ScanChunk:
    """The touches and passes in frames ``first..last`` of ``source`` (a
    ``camera_tracking.FrameSource``), scanned with ``settings.overlap``
    frames either side within ``bounds`` (the whole scan's range).
    ``player_detector`` and ``estimator`` may be ``None`` (the trajectory
    alone, no passes), and ``spotter`` too. ``lock``: held while the people's
    networks run."""
    start = time.perf_counter()
    lock = lock if lock is not None else nullcontext()
    a = max(bounds[0], first - settings.overlap)
    b = min(bounds[1], last + settings.overlap)

    def report(stage: str, done: int, count: int) -> None:
        if progress is not None:
            progress(stage, done, count)

    cuts = find_cuts(source, a, b) if b > a else []
    shots, left_out = shots_of(a, b, cuts), []
    if player_detector is not None and settings.close_up_height is not None:
        for shot in shots:
            with lock:
                if close_up(source, *shot, player_detector, settings.close_up_height):
                    left_out.append(shot)
    wide = stretches(shots, left_out)
    scores = spot(source, a, b, spotter, report) if spotter is not None and wide else None
    total, before = sum(q - p + 1 for p, q in wide), 0
    report("ball", 0, total)
    found: list[_Searched] = []
    for p, q in wide:
        found.append(_search(source, p, q, (first, last), [c for c in cuts if p < c <= q], ball_detector,
                             player_detector, estimator, settings, fps, ball_threshold, model,
                             lambda stage, done, count, before=before: report(
                                 stage, *((before + done, total) if stage == "ball" else (done, count))),
                             lock, scores.between(p, q) if scores is not None else None, frame_model))
        before += q - p + 1
    record = None
    if scores is not None:
        mine = scores.between(first, last).to_json()
        record = SpotterRecord(first_frame_index=mine["first_frame_index"], columns=mine["columns"],
                               probs=mine["probs"])
    passes = None if any(s.passes is None for s in found) or player_detector is None or estimator is None else [
        p for s in found for p in s.passes]
    return ScanChunk(first_frame_index=first, last_frame_index=last, touches=[t for s in found for t in s.touches],
                     passes=passes, cuts=[c for c in cuts if first <= c <= last],
                     close_ups=[(max(p, first), min(q, last)) for p, q in left_out if q >= first and p <= last],
                     detected_balls=sum(first <= f <= last for s in found for f in s.balls),
                     people_frames=sum(s.people_frames for s in found), elapsed_s=round(time.perf_counter() - start, 2),
                     warnings=sorted({w for s in found for w in s.warnings}), spotter=record)


def _search(source, a: int, b: int, chunk: tuple[int, int], cuts: list[int], ball_detector, player_detector,
            estimator, settings: ScanSettings, fps: float, ball_threshold: float | None, model: TouchModel | None,
            report: Progress, lock, seen: SpotterScores | None, frame_model: FrameModel | None) -> _Searched:
    """Frames ``a..b``, with the spotter's scores there (``seen``); only the touches whose stage 1 frame is in ``chunk``
    are kept (so that one found in two chunks' overlaps is kept once)."""
    scores = SpotterScores(0, seen.probs) if seen is not None else None  # indexed like the observations
    track = track_ball(source_frames(source, a, b), ball_detector, fps=fps, cuts=cuts, total=b - a + 1,
                       progress=lambda done, count: report("ball", done, count), threshold=ball_threshold)
    observations = observations_of(track, a, b, fps)
    warnings = list(track.warnings)
    people: dict[int, list[PersonPose]] | None = None
    looked = 0

    def look(needed: list[int], pose: bool) -> None:
        nonlocal looked
        for n, k in enumerate(needed):
            image = source.image(a + k)
            with lock:
                people[k] = detect_people(image, player_detector, estimator if pose else None)
            looked += 1
            report("people" if pose else "passes", n + 1, len(needed))

    if player_detector is not None and estimator is not None:
        events = detect_events(observations, settings.trajectory)
        peaks = scores.peaks(settings.spotter_alone_min) if scores is not None else []
        people = {}
        look(people_frames_for(events, 0, b - a, settings, peaks), pose=True)
    else:
        warnings.append("The players were not looked at: touches come from the ball's path alone.")
    touches = find_touches(observations, people, settings.trajectory, settings.interaction, settings.rule, model,
                           spotter=scores, spotter_alone_min=settings.spotter_alone_min)
    if settings.stage2:
        touches = refine_touches(touches, observations, people, ball_candidates(track, a, b), scores,
                                 settings.refine, frame_model, settings.trajectory, settings.interaction,
                                 settings.refine_min_confidence)

    def ours(t: Touch) -> bool:
        return chunk[0] <= a + (t.stage1_frame if t.stage1_frame is not None else t.frame) <= chunk[1]

    passes = None
    if people is not None:
        wanted = flight_frames(touches, len(observations), settings.flight_step, settings.link, settings.receiver, ours)
        look([k for k in wanted if k not in people], pose=False)
        kits = two_kits(people, settings.link)
        shirts = _swatches(people, kits)
        faint = add_faint(observations, ball_candidates(track, a, b), settings.faint)
        passes = [pass_record(p, touches[p.touch], a, source, observations, shirts, settings.threshold)
                  for p in find_passes(touches, observations, people, faint=faint, settings=settings.link,
                                       receiver=settings.receiver, only=ours, kits=kits)]
    return _Searched(
        touches=[touch_record(t, a, source, settings.threshold) for t in touches if ours(t)], passes=passes,
        balls=[a + int(k) for k in np.flatnonzero(np.isfinite(observations.positions[:, 0]))], people_frames=looked,
        warnings=warnings)
