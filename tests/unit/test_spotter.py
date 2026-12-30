"""The ball-action spotter's plumbing, with a stub network (not T-DEED):
both phases interleaved into a score for every frame, windows over a
stream, peaks and evidence, and how its scores change the touches found
(their frame, kind and action, and touches of its own)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.vision.passes.scoring import SPOTTER_ALONE_WEIGHT, contact_frame, hand_model
from backend.vision.passes.spotter import (
    ACTIONS,
    COLUMNS,
    Spotter,
    SpotterScores,
    SpotterStream,
    SpotterUnavailable,
)
from backend.vision.passes.touches import find_touches
from backend.vision.passes.trajectory import BallObservations

SIZE = (8, 4)
PASS = COLUMNS.index("PASS")
DRIVE = COLUMNS.index("DRIVE")


def frame(value: int) -> np.ndarray:
    return np.full((SIZE[1], SIZE[0], 3), value, np.uint8)


class Stub:
    """Each frame's scores come from its own pixel value (so they do not
    depend on the window), and every window's first frame is logged."""

    def __init__(self) -> None:
        self.starts: list[int] = []

    def __call__(self, clip: np.ndarray) -> np.ndarray:
        self.starts.append(int(clip[0, 0, 0, 0]))
        out = np.zeros((len(clip), len(COLUMNS)))
        values = clip[:, 0, 0, 0].astype(float)
        out[:, PASS] = values / 255.0
        out[:, 0] = 1.0 - out[:, PASS]
        return out


def test_every_frame_is_scored_from_both_phases() -> None:
    stub = Stub()
    stream = SpotterStream(stub, first_frame=100, clip=8, step=2, size=SIZE)
    for v in range(31):
        stream.push(frame(v))
    scores = stream.finish()
    assert scores.first_frame == 100 and len(scores) == 31
    assert np.allclose(scores.probs[:, PASS], np.arange(31) / 255.0)
    # Even phase: 16 frames (values 0, 2, ..., 30), windows of 8 every 2 model frames.
    even = sorted(s for s in stub.starts if s % 2 == 0)
    assert even == [0, 4, 8, 12, 16]
    # Odd phase: 15 frames (1..29); windows at 0, 2, 4, 6 model frames, then the last aligned to the end.
    odd = sorted(s for s in stub.starts if s % 2 == 1)
    assert odd == [1, 5, 9, 13, 15]


def test_a_short_stretch_is_padded() -> None:
    stub = Stub()
    stream = SpotterStream(stub, first_frame=0, clip=8, step=2, size=SIZE)
    for v in range(5):
        stream.push(frame(v))
    assert np.allclose(stream.finish().probs[:, PASS], np.arange(5) / 255.0)


def test_windows_are_averaged() -> None:
    calls = []

    def by_window(clip: np.ndarray) -> np.ndarray:
        calls.append(None)
        out = np.zeros((len(clip), len(COLUMNS)))
        out[:, PASS] = len(calls)  # a different value per window
        return out

    stream = SpotterStream(by_window, first_frame=0, stride=1, clip=4, step=2, size=SIZE)
    for v in range(8):
        stream.push(frame(v))
    p = stream.finish().probs[:, PASS]
    # Windows 0-3 (1), 2-5 (2), 4-7 (3): frames 2-3 average 1 and 2, 4-5 average 2 and 3.
    assert np.allclose(p, [1, 1, 1.5, 1.5, 2.5, 2.5, 3, 3])


def scores_with(peaks: dict[int, tuple[int, float]], n: int = 60, first: int = 0) -> SpotterScores:
    """Background everywhere but a few frames: ``frame -> (column, prob)``."""
    probs = np.zeros((n, len(COLUMNS)))
    probs[:, 0] = 1.0
    for f, (column, p) in peaks.items():
        probs[f - first] = 0.0
        probs[f - first, column] = p
        probs[f - first, 0] = 1.0 - p
    return SpotterScores(first, probs)


def test_peaks_evidence_and_round_trip(tmp_path: Path) -> None:
    s = scores_with({20: (PASS, 0.8), 22: (PASS, 0.3), 45: (DRIVE, 0.6)})
    assert s.peaks(0.5) == [20, 45]
    e = s.evidence(22, 3)
    assert e.offset == -2 and e.peak and e.action == pytest.approx(0.8) and e.best == "PASS"
    assert e.pass_prob == pytest.approx(0.8)
    assert s.evidence(45, 0).best == "DRIVE" and s.evidence(45, 0).pass_prob == 0.0
    assert s.evidence(500, 3) is None
    again = SpotterScores.from_json(s.to_json())
    assert np.allclose(again.probs, s.probs, atol=1e-3)
    s.save(tmp_path / "s.npz")
    assert np.allclose(SpotterScores.load(tmp_path / "s.npz").probs, s.probs)
    part = s.between(40, 50)
    assert part.first_frame == 40 and len(part) == 11 and part.peaks(0.5) == [45]
    assert len(ACTIONS) == 12 and COLUMNS[0] == "BACKGROUND"


def kicked(n: int = 60, tau: float = 20.3) -> BallObservations:
    rng = np.random.default_rng(0)
    out = BallObservations.empty(n)
    for k in range(n):
        v = np.array([3.0, 1.0]) if k < tau else np.array([-12.0, 6.0])
        out.positions[k] = np.array([500.0, 300.0]) + v * (k - tau) + rng.normal(0, 1.5, 2)
        out.sizes[k] = 6.0
    return out


def test_the_spotter_gives_the_frame_the_action_and_touches_of_its_own() -> None:
    o = kicked()
    plain, = find_touches(o)
    assert plain.frame_source == "trajectory" and plain.action is None
    # A pass peak one frame after the break's frame, and a drive at 45 with no break near it.
    s = scores_with({plain.frame + 1: (PASS, 0.9), 45: (DRIVE, 0.7)})
    touches = find_touches(o, rule="spotter", spotter=s)
    kick, alone = touches
    assert kick.frame == plain.frame + 1 and kick.frame_source == "spotter"
    assert kick.action == "PASS" and kick.kind == "pass" and kick.confidence > plain.confidence
    assert alone.frame == 45 and alone.event is None and alone.frame_source == "spotter"
    assert alone.action == "DRIVE" and alone.kind == "touch"
    # How likely it is one: as measured on whole matches, or a share of the score where that is not known.
    surer = find_touches(o, rule="spotter", spotter=scores_with({45: (DRIVE, 0.95)}))[-1]
    assert surer.frame == 45 and 0.3 < alone.confidence < surer.confidence and surer.confidence > 0.6
    by_hand = find_touches(o, rule="spotter", spotter=s, model=hand_model(False, True))[-1]
    assert by_hand.frame == 45 and by_hand.confidence == pytest.approx(0.7 * SPOTTER_ALONE_WEIGHT)
    assert alone.point is not None  # the ball was seen at 45
    # With another rule the spotter's peak informs the score but not the frame.
    kick2 = find_touches(o, rule="trajectory", spotter=s)[0]
    assert kick2.frame == plain.frame and kick2.action == "PASS"
    # Only the spotter's own touches, to measure it alone.
    assert [t.frame for t in find_touches(o, spotter=s, use_trajectory=False)] == [plain.frame + 1, 45]


def test_without_a_peak_near_the_frame_falls_back() -> None:
    o = kicked()
    plain, = find_touches(o)
    flat = scores_with({})
    touch, = find_touches(o, rule="spotter", spotter=flat)
    assert touch.frame == plain.frame and touch.frame_source == "trajectory"
    assert contact_frame(plain.event, None, "spotter", spotter=None) == (plain.frame, "trajectory")


def test_load_says_why_it_cannot_run(tmp_path: Path) -> None:
    with pytest.raises(SpotterUnavailable, match="checkpoint"):
        Spotter.load(tmp_path / "missing.pt")


def test_a_spotter_streams_with_its_own_settings() -> None:
    stub = Stub()
    spotter = Spotter(stub, {"model": "stub"}, clip=8, step=2, size=SIZE)
    scores = spotter.score([frame(v) for v in range(20)], first_frame=5)
    assert scores.first_frame == 5 and len(scores) == 20 and stub.starts
