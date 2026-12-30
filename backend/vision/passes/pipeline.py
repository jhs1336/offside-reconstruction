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
4. **People** are detected only in the frames around each break and each
   strong spotter peak (``people_frames`` either side; further back for an
   onset), and only those near the ball have their keypoints estimated
   (``near``): the expensive part runs where it matters.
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
from dataclasses import dataclass, field

import numpy as np

from ..ball.models import BallTrack
from ..teams.colours import hex_colour
from .eyes import Eyes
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
from .near import MARGIN, ball_near
from .receiver import ReceiverSettings
from .refine import FrameModel, RefineSettings
from .scoring import DEFAULT_THRESHOLD, FrameRule, Touch, TouchModel
from .spotter import Spotter, SpotterScores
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
    """``first..last`` in parts of ``size``; a last one of next to nothing goes
    with the one before it."""
    out = [(a, min(a + size - 1, last)) for a in range(first, last + 1, size)]
    if len(out) > 1 and out[-1][1] - out[-1][0] + 1 < size // 10:
        out[-2:] = [(out[-2][0], last)]
    return out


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


def _reach(settings: ScanSettings) -> int:
    """Frames either side of a break whose people are needed."""
    return max(settings.people_frames, settings.refine.radius + 1)


def people_frames_for(events, first: int, last: int, settings: ScanSettings,
                      peaks: list[int] = ()) -> list[int]:
    """Frames (offsets from ``first``) whose people are needed: around
    each break, and each spotter peak (offsets too), for stage 1 and for
    stage 2's window."""
    wanted = set()
    centres = [(int(np.floor(e.time + 0.5)), ONSET_BACK_FRAMES if e.onset else 0) for e in events]
    centres += [(p, 0) for p in peaks]
    reach = _reach(settings)
    for centre, back in centres:
        for k in range(centre - reach - back, centre + reach + 1):
            if 0 <= k <= last - first:
                wanted.add(k)
    return sorted(wanted)


def shots_of(first: int, last: int, cuts: Sequence[int]) -> list[tuple[int, int]]:
    starts = [first, *(c for c in sorted(set(cuts)) if first < c <= last)]
    return list(zip(starts, [s - 1 for s in starts[1:]] + [last]))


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


@dataclass(frozen=True)
class Evidence:
    """All that the networks saw in one stretch of a chunk, before anything is
    made of it: enough to decide again with other settings or models."""

    first_frame: int
    track: BallTrack
    #: By index from ``first_frame``; ``posed``: those looked at with keypoints
    #: (round the breaks), the rest being of a ball's flight.
    people: dict[int, list[PersonPose]]
    posed: frozenset[int]
    #: Indexed like ``people``.
    spotter: SpotterScores | None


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
               lock=None, spotter: Spotter | None = None, frame_model: FrameModel | None = None,
               keep: Callable[[Evidence], None] | None = None) -> ScanChunk:
    """The touches and passes in frames ``first..last`` of ``source`` (a
    ``camera_tracking.FrameSource``), scanned with ``settings.overlap``
    frames either side within ``bounds`` (the whole scan's range).
    ``player_detector`` and ``estimator`` may be ``None`` (the trajectory
    alone, no passes), and ``spotter`` too. ``lock``: held while the people's
    networks run. ``keep`` is given what was seen in each stretch."""
    start = time.perf_counter()
    a = max(bounds[0], first - settings.overlap)
    b = min(bounds[1], last + settings.overlap)

    def report(stage: str, done: int, count: int) -> None:
        if progress is not None:
            progress(stage, done, count)

    with Eyes(source, ball_detector, player_detector, estimator, spotter, fps, ball_threshold, lock) as eyes:
        return _scan(eyes, a, b, first, last, settings, model, frame_model, report, start, keep)


def _scan(eyes: Eyes, a: int, b: int, first: int, last: int, settings: ScanSettings, model: TouchModel | None,
          frame_model: FrameModel | None, report: Progress, start: float,
          keep: Callable[[Evidence], None] | None = None) -> ScanChunk:
    """Frames ``a..b`` searched; the touches in ``first..last`` of them."""
    if b > a:
        eyes.start_cuts(a, b)
    # The spotter sees close-ups too: which shots are ones is known only after the cuts, found meanwhile.
    scores = eyes.spot(a, b, lambda done, count: report("actions", done, count))
    cuts = eyes.cuts(a, b)
    shots, left_out = shots_of(a, b, cuts), []
    if eyes.player_detector is not None and settings.close_up_height is not None:
        left_out = [shot for shot in shots if eyes.close_up(*shot, settings.close_up_height)]
    wide = stretches(shots, left_out)
    total, before = sum(q - p + 1 for p, q in wide), 0
    report("ball", 0, total)
    found: list[_Searched] = []
    for p, q in wide:
        found.append(_search(eyes, p, q, (first, last), [c for c in cuts if p < c <= q], settings, model,
                             lambda stage, done, count, before=before: report(
                                 stage, *((before + done, total) if stage == "ball" else (done, count))),
                             scores.between(p, q) if scores is not None else None, frame_model, keep))
        before += q - p + 1
    record = None
    if scores is not None and wide:
        mine = scores.between(first, last).to_json()
        record = SpotterRecord(first_frame_index=mine["first_frame_index"], columns=mine["columns"],
                               probs=mine["probs"])
    looked = eyes.player_detector is not None and eyes.estimator is not None
    passes = None if any(s.passes is None for s in found) or not looked else [p for s in found for p in s.passes]
    return ScanChunk(first_frame_index=first, last_frame_index=last, touches=[t for s in found for t in s.touches],
                     passes=passes, cuts=[c for c in cuts if first <= c <= last],
                     close_ups=[(max(p, first), min(q, last)) for p, q in left_out if q >= first and p <= last],
                     detected_balls=sum(first <= f <= last for s in found for f in s.balls),
                     people_frames=sum(s.people_frames for s in found), elapsed_s=round(time.perf_counter() - start, 2),
                     warnings=sorted({w for s in found for w in s.warnings}), spotter=record)


def _search(eyes: Eyes, a: int, b: int, chunk: tuple[int, int], cuts: list[int], settings: ScanSettings,
            model: TouchModel | None, report: Progress, seen: SpotterScores | None, frame_model: FrameModel | None,
            keep: Callable[[Evidence], None] | None = None) -> _Searched:
    """Frames ``a..b``, with the spotter's scores there (``seen``); only the touches whose stage 1 frame is in ``chunk``
    are kept (so that one found in two chunks' overlaps is kept once)."""
    scores = SpotterScores(0, seen.probs) if seen is not None else None  # indexed like the observations
    track = eyes.ball(a, b, cuts, lambda done, count: report("ball", done, count))
    observations = observations_of(track, a, b, eyes.fps)
    warnings = list(track.warnings)
    people: dict[int, list[PersonPose]] | None = None

    def look(needed: list[int], stage: str, near: dict[int, np.ndarray] | None) -> None:
        reach = settings.interaction.max_distance + MARGIN
        found = eyes.people([a + k for k in needed], None if near is None else {a + k: p for k, p in near.items()},
                            reach, lambda done, count: report(stage, done, count))
        people.update({f - a: here for f, here in found.items()})

    if eyes.player_detector is not None and eyes.estimator is not None:
        events = detect_events(observations, settings.trajectory)
        peaks = scores.peaks(settings.spotter_alone_min) if scores is not None else []
        people = {}
        needed = people_frames_for(events, 0, b - a, settings, peaks)
        look(needed, "people", ball_near(needed, observations, events, _reach(settings) + ONSET_BACK_FRAMES))
    else:
        warnings.append("The players were not looked at: touches come from the ball's path alone.")
    posed = frozenset(people or ())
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
        look([k for k in wanted if k not in people], "passes", None)
        kits = two_kits(people, settings.link)
        shirts = _swatches(people, kits)
        faint = add_faint(observations, ball_candidates(track, a, b), settings.faint)
        passes = [pass_record(p, touches[p.touch], a, eyes.source, observations, shirts, settings.threshold)
                  for p in find_passes(touches, observations, people, faint=faint, settings=settings.link,
                                       receiver=settings.receiver, only=ours, kits=kits)]
    if keep is not None:
        keep(Evidence(a, track, people or {}, posed, scores))
    records = [touch_record(t, a, eyes.source, settings.threshold) for t in touches if ours(t)]
    if passes is not None:
        of = {p.touch_id: p.confidence for p in passes}
        # Who got the ball often cannot be told of a throw-in, a cross or a crowd. On matches held out, offering what
        # looks like a pass all the same found 88% of them instead of 80% (docs/experiments/pass-reliability.md).
        sure = [max(of.get(t.id, 0.0), t.confidence if t.kind == "pass" else 0.0) for t in records]
        records = [t.model_copy(update={"pass_confidence": s, "likely_pass": s >= settings.threshold})
                   for t, s in zip(records, sure)]
    return _Searched(
        touches=records, passes=passes,
        balls=[a + int(k) for k in np.flatnonzero(np.isfinite(observations.positions[:, 0]))],
        people_frames=len(people or ()), warnings=warnings)
