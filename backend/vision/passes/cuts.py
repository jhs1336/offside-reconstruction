"""Where a new shot begins, found quickly.

The camera scan (``calibration.camera_tracking``) decides that from how the
colours change from frame to frame and from how well the picture's motion can be
followed, and following it is most of the work. The colours alone can only rule
a new shot out, but they do so for nearly all of a broadcast: a cut or a
transition needs them to change by some least amount, by more than is usual
there, and, for a transition, to end up different (``shots.detect_boundaries``).
Where that is nowhere so (:func:`may_begin`), following the motion could not
change the answer, and is left out.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ..calibration.camera_tracking.shots import ShotSettings, _typical
from ..calibration.camera_tracking.source import ReaderFrames, histogram_distance, prepare

Progress = Callable[[str, int, int], None]


def may_begin(hists: Sequence[np.ndarray], settings: ShotSettings = ShotSettings()) -> bool:
    """Whether ``detect_boundaries`` could find a new shot in frames with these
    colours, whatever their motion."""
    s, n = settings, len(hists)
    d = np.array([np.nan, *(histogram_distance(a, b) for a, b in zip(hists, hists[1:]))])
    least = min(s.lost_cut_histogram, s.cut_histogram, s.transition_histogram)
    if n < 2 or not (d[1:] >= least).any():
        return False
    spike = np.zeros(n, bool)
    spike[1:] = d[1:] >= s.cut_histogram
    for i in np.flatnonzero(np.nan_to_num(d) >= least):
        usual = _typical(d, i, s.window, spike)
        usual = usual if np.isfinite(usual) else 0.0
        flash = (i + 1 < n and histogram_distance(hists[i - 1], hists[i + 1]) < s.flash_share * d[i]
                 or i >= 2 and histogram_distance(hists[i - 2], hists[i]) < s.flash_share * d[i])
        if d[i] >= s.lost_cut_histogram and d[i] >= s.lost_cut_ratio * usual and not flash:
            return True
        if d[i] < max(s.transition_histogram, s.transition_ratio * usual):
            continue
        # Part of a transition: from some picture before it to another one after it.
        most = s.transition_max_pairs
        for a in range(max(i - most, 0), i):
            if any(histogram_distance(hists[a], hists[b]) >= s.cut_histogram for b in range(i, min(a + most, n - 1) + 1)):
                return True
    return False


def find_cuts(source, first: int, last: int, progress: Progress | None = None) -> list[int]:
    """First frames of new shots within ``first..last`` (a transition's
    frames belong to neither shot, so both ends start one)."""
    from ..calibration.camera_tracking import pipeline

    hists = []
    for f in range(first, last + 1):
        hists.append(prepare(source.image(f)).hist)
        if progress is not None:
            progress("colours", f - first + 1, last - first + 1)
    if not may_begin(hists):
        return []
    out = set()
    for b in pipeline.scan(source, first, last, progress=progress).boundaries:
        for frame in (b.last_frame + 1, b.first_frame):
            if first < frame <= last:
                out.add(int(frame))
    return sorted(out)


def twin(source) -> ReaderFrames | None:
    """The same video through a reader of its own, for a second thread: two going
    through it at different places would keep sending one reader back and forth.
    To be closed (``.reader.close()``). ``None``: ``source`` can be shared."""
    if not isinstance(source, ReaderFrames):
        return None
    from ..video import FrameCache, FrameReader

    few = FrameCache(8 * source.width * source.height * 3)
    return ReaderFrames(FrameReader(source.reader.probe, cache=few, cache_key="twin"))
