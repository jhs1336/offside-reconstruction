"""What a scan's networks see. :class:`Eyes` keeps processor and graphics card
working side by side:

- the **cuts** are looked for in a thread, with a reader of their own, while the
  spotter runs (``cuts``);
- frames are read, and the camera's motion measured, a few ahead of the ball
  detector (``ahead``);
- the people's **clothes** are described in a thread while the next frame's
  people are detected.

Keypoints, the slowest part, are estimated only for people near the ball
(``near``), and the boxes at half precision (``detection.quick``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import dataclass

import numpy as np

from ..ahead import ahead
from ..ball.models import BallTrack
from ..ball.pipeline import track_ball
from ..detection import PERSON_CLASSES
from ..detection.quick import quick
from ..teams.colours import describe
from ..tracking import source_frames
from .cuts import find_cuts, twin
from .interaction import PersonPose
from .near import within_reach
from .spotter import STRIDE, Spotter, SpotterScores, SpotterStream, prepare

Counted = Callable[[int, int], None]


def close_up(source, first: int, last: int, detector, height: float) -> bool:
    """Whether a shot shows people far larger than players in play, in each
    of three frames of it. One without anybody is not taken for one."""
    for f in sorted({first + round(share * (last - first)) for share in (1 / 6, 1 / 2, 5 / 6)}):
        image = source.image(f)
        tall = [(d.box.y_max - d.box.y_min) / image.shape[0] for d in _people_in(image, detector) if d.confidence >= 0.4]
        if not tall or float(np.median(tall)) < height:
            return False
    return True


def window_of(first: int, last: int, frames: int, spotter: Spotter) -> tuple[int, int]:
    """``first..last``, made as long as the spotter's window with the video's
    ``frames`` either side when it is shorter: padded with nothing instead, a
    pass it scored 0.99 in a longer stretch came to 0.35."""
    full = spotter.clip * STRIDE
    short = max(full - (last - first + 1), 0)
    if not short:
        return first, last
    a = max(first - (short + 1) // 2, 0)
    b = min(max(last + short // 2, a + full - 1), frames - 1)
    return max(min(a, b - full + 1), 0), b


def spot(source, first: int, last: int, spotter: Spotter, progress: Callable[[str, int, int], None] | None = None) -> SpotterScores:
    """The spotter's scores for frames ``first..last``, in windows from the first
    on (``SpotterStream``)."""
    a, b = window_of(first, last, len(source), spotter)
    stream: SpotterStream = spotter.stream(a)
    with closing(ahead((f, prepare(source.image(f), spotter.size)) for f in range(a, b + 1))) as coming:
        for f, image in coming:
            stream.push_prepared(image)
            if progress is not None:
                progress("actions", f - a + 1, b - a + 1)
    return stream.finish().between(first, last)


#: As many people as are often near the ball at once.
FEW = 8


def warm_up(ball_detector, player_detector=None, estimator=None, spotter: Spotter | None = None) -> None:
    """Run each network once on nothing. The first run of one takes seconds more
    than the next, and the keypoint network's does for every number of people."""
    blank = np.zeros((1080, 1920, 3), np.uint8)
    ball_detector.detect(blank, blank, blank)
    if player_detector is not None:
        _people_in(blank, player_detector)
    if estimator is not None:
        for n in range(1, FEW + 1):
            estimator.estimate(blank, np.tile([900.0, 400.0, 960.0, 560.0], (n, 1)))
    if spotter is not None:
        spotter.run(np.zeros((spotter.clip, 3, spotter.size[1], spotter.size[0]), np.uint8))


def _people_in(image: np.ndarray, detector) -> list:
    return [d for d in quick(detector, image) if d.class_name in PERSON_CLASSES]


@dataclass
class _Looked:
    """The people of one frame."""

    boxes: np.ndarray
    kinds: list[str]
    scores: list[float]
    clothes: Future | None
    #: Their keypoints, for those near the ball.
    poses: list[np.ndarray | None]


class Eyes:
    """``player_detector``, ``estimator`` and ``spotter`` may be ``None``.
    ``lock``: held while the people's networks run."""

    def __init__(self, source, ball_detector, player_detector=None, estimator=None, spotter: Spotter | None = None,
                 fps: float = 25.0, ball_threshold: float | None = None, lock=None) -> None:
        self.source, self.fps = source, fps
        self.ball_detector, self.ball_threshold = ball_detector, ball_threshold
        self.player_detector, self.estimator, self.spotter = player_detector, estimator, spotter
        self.lock = lock if lock is not None else nullcontext()
        self._workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="scan-clothes")
        self._cutter = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scan-cuts")
        self._twin = twin(source)
        self._cuts: dict[tuple[int, int], Future] = {}
        self._closed = False

    def close(self) -> None:
        self._closed = True
        self._cutter.shutdown(wait=True, cancel_futures=True)
        self._workers.shutdown(wait=True, cancel_futures=True)
        if self._twin is not None:
            self._twin.reader.close()

    def __enter__(self) -> Eyes:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --- shots ---------------------------------------------------------------------

    def start_cuts(self, first: int, last: int) -> Future:
        """Look for the cuts in a thread, after those asked for before."""
        if (first, last) not in self._cuts:
            self._cuts[first, last] = self._cutter.submit(find_cuts, self._twin or self.source, first, last, self._go_on)
        return self._cuts[first, last]

    def _go_on(self, *_: object) -> None:
        if self._closed:  # nobody is waiting for them any more
            raise InterruptedError("The scan was left.")

    def cuts(self, first: int, last: int) -> list[int]:
        return self.start_cuts(first, last).result() if last > first else []

    def close_up(self, first: int, last: int, height: float) -> bool:
        with self.lock:
            return close_up(self.source, first, last, self.player_detector, height)

    # --- the ball's actions --------------------------------------------------------

    def spot(self, first: int, last: int, progress: Counted) -> SpotterScores | None:
        if self.spotter is None:
            return None
        return spot(self.source, first, last, self.spotter, lambda _, done, count: progress(done, count))

    # --- the ball ------------------------------------------------------------------

    def ball(self, first: int, last: int, cuts: Iterable[int], progress: Counted) -> BallTrack:
        return track_ball(source_frames(self.source, first, last), self.ball_detector, fps=self.fps, cuts=cuts,
                          total=last - first + 1, progress=progress, threshold=self.ball_threshold)

    # --- the people ----------------------------------------------------------------

    def people(self, frames: Sequence[int], near: Mapping[int, np.ndarray] | None, reach: float,
               progress: Counted) -> dict[int, list[PersonPose]]:
        """The people of ``frames``, with their clothes' colours, and the
        keypoints of those within ``reach`` of their own heights of where the
        ball may be (``near``; ``None``: nobody's)."""
        found: dict[int, _Looked] = {}
        with closing(ahead(((f, self.source.image(f)) for f in frames), 3)) as coming:
            for n, (f, image) in enumerate(coming):
                with self.lock:
                    found[f] = looked = self._look(image)
                    if near is not None and self.estimator is not None:
                        who = np.flatnonzero(within_reach(looked.boxes, near.get(f, np.zeros((0, 2))), reach))
                        if len(who):
                            for i, pose in zip(who, self.estimator.estimate(image, looked.boxes[who])):
                                looked.poses[i] = pose
                progress(n + 1, len(frames))
        return {f: self._given(looked) for f, looked in found.items()}

    def _look(self, image: np.ndarray) -> _Looked:
        found = _people_in(image, self.player_detector)
        boxes = np.array([d.box.as_list() for d in found], float).reshape(-1, 4)
        clothes = self._workers.submit(describe, image, boxes) if len(boxes) else None
        return _Looked(boxes, [d.class_name for d in found], [d.confidence for d in found], clothes, [None] * len(boxes))

    @staticmethod
    def _given(looked: _Looked) -> list[PersonPose]:
        if looked.clothes is None:
            return []
        worn = looked.clothes.result()
        return [PersonPose(None, b, p, kind, score, *((look, swatch) if ok else (None, None)))
                for b, p, kind, score, look, swatch, ok in zip(looked.boxes, looked.poses, looked.kinds, looked.scores,
                                                               worn.features, worn.swatches, worn.valid)]
