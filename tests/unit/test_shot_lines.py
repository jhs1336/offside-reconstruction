"""Tests for fitting one camera to the line pixels of a whole shot.

A camera with a known centre, lens and pitch size pans and zooms. Its frames
carry synthetic line pixels (``test_hybrid_calibration``) and flow, and the
track it starts from is off. The fit must recover the camera, also in frames
that show too little of the pitch to be calibrated alone. What it gains on
real broadcasts is measured by ``python -m backend.vision.evaluation
shot-lines``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from backend.vision.calibration.camera_tracking import shot_lines as sl
from backend.vision.calibration.camera_tracking.solve import Anchor, SolveSettings, solve_shot
from backend.vision.calibration.camera_model.models import camera_of
from backend.vision.calibration.hybrid_calibration.calibrator import PreparedFrame, ShotView, hold_prepared
from backend.vision.calibration.hybrid_calibration.fit import assign, ground_problem
from backend.vision.calibration.hybrid_calibration.template import basis, primitives
from backend.vision.calibration.pitch_model import DEFAULT_PITCH
from tests.unit.synthetic_broadcast import CENTRE, panning_zoom
from tests.unit.test_camera_tracking import _pairs, _pitch_error, calibration_of
from tests.unit.test_hybrid_calibration import H, W, synthetic_detection, synthetic_evidence

N = 30
LENS = 0.03


def prepared(cam, dims=DEFAULT_PITCH, classes=None, landmarks=True, noise=0.3, seed=0) -> PreparedFrame:
    """What the detectors would find in the frame ``cam`` sees."""
    h = cam.ground_homography()
    detection = synthetic_detection(h, cam.lens_k, dims)
    if not landmarks:
        detection = detection.model_copy(update={"keypoints": []})
    return PreparedFrame(detection, synthetic_evidence(h, cam.lens_k, dims, classes, noise, seed), None, {})


@pytest.fixture(scope="module")
def shot():
    """The true cameras, the flow, and a track from keyframes a few pixels off."""
    rng = np.random.default_rng(11)
    cams = panning_zoom(N, W, H, lens_k=LENS)
    motions = _pairs(cams, rng)
    anchors = [Anchor(t, t, calibration_of(cams[t], rng, 8.0, centre_error_m=3.0)) for t in (3, 15, 27)]
    return cams, motions, anchors, solve_shot(N, W, H, [i / 25 for i in range(N)], anchors, motions)


def errors(solution, cams) -> np.ndarray:
    return np.array([_pitch_error(solution.camera(t, W, H), cams[t]) for t in range(len(cams))])


def _problem(shot, frames, **settings):
    cams, _, anchors, track = shot
    s = replace(sl.ShotLinesSettings(), **settings)
    state = sl._State(CENTRE + 0.3, track.rotations, track.focals, np.array([LENS, 0.01, 0.4, -0.3]))
    lens = sl._lens(state, 900.0)
    pixels = sl._name_pixels(frames, state, lens, (0.4, -0.3), DEFAULT_PITCH, 12.0, s, W, H)
    problem = sl._LineProblem(N, W, H, track.rotations, track.focals, anchors, {}, lens, CENTRE, 2.0, SolveSettings(),
                              lines=s, focal_ref=900.0, size_sigma=(4.0, 3.0), shared0=np.zeros(4), pixels=pixels)
    return problem, state, lens


def test_the_batched_residuals_are_the_hybrid_fits_own(shot):
    cams = shot[0]
    frames = {t: prepared(cams[t], seed=t) for t in (0, 14, 29)}
    problem, state, lens = _problem(shot, frames, line_effective=1e9, line_pixels=10**6)
    found = problem.line_block(state, False).r
    owner = problem.pixels.owner
    tb, prims = basis(DEFAULT_PITCH), primitives(basis(DEFAULT_PITCH).dimensions(0.4, -0.3))
    s = sl.ShotLinesSettings().ground
    hs = sl._homographies(state.rotations, state.focals, state.centre, np.array([W / 2, H / 2]))
    for i, (t, frame) in enumerate(sorted(frames.items())):
        a = assign(hs[t], lens[t], frame.evidence, prims, 12.0, s, W, H)
        p, _, _ = ground_problem(hs[t], lens[t], (0.4, -0.3), frame.evidence, a, frame.detection, tb, 12.0, s,
                                 sl._LAYOUT)
        x = np.zeros(11)
        x[8:] = lens[t], 0.4, -0.3
        own = p.residuals(hs[t], x)[:-3]
        assert len(own) > 200 and len(p.circle_points) and len(p.kp_image)
        assert np.allclose(np.sort(found[owner == i]), np.sort(own), atol=1e-6)


def test_the_line_jacobian_matches_finite_differences(shot):
    cams = shot[0]
    problem, state, _ = _problem(shot, {t: prepared(cams[t], seed=t) for t in (0, 14, 29)})
    block = problem.line_block(state, True)
    jac = np.zeros((len(block.r), problem.size))
    np.add.at(jac, (block.rows, block.cols), block.vals)
    for j in [*range(sl.SHARED), *(sl.SHARED + 4 * 14 + i for i in range(4))]:
        step = np.zeros(problem.size)
        step[j] = 1e-5
        numeric = (problem.line_block(state.moved(step), False).r - problem.line_block(state.moved(-step), False).r) / 2e-5
        assert np.abs(jac[:, j] - numeric).max() < 5e-3 * max(np.abs(numeric).max(), 1e-3), j


def test_the_shots_lines_correct_the_track_and_measure_the_width(shot):
    cams, motions, anchors, track = shot
    dims = DEFAULT_PITCH.model_copy(update={"width": 66.0})
    frames = {t: prepared(cams[t], dims, seed=t) for t in range(0, N, 3)}
    out = sl.fit_shot_lines(track, frames, anchors, motions, DEFAULT_PITCH, W, H)
    before, after = errors(track, cams), errors(out.solution, cams)
    # What is left is the pitch's length, which these lines leave loose: it moves the far markings' place on the
    # pitch, not in the picture. With the size known, the camera is found.
    assert np.median(before) > 8 and np.median(after) < 0.5 * np.median(before)
    sized = sl.fit_shot_lines(track, frames, anchors, motions, dims, W, H, known_size=(True, True))
    assert errors(sized.solution, cams).max() < 0.8 and np.allclose(sized.solution.centre, CENTRE, atol=0.1)
    assert np.allclose(out.solution.centre, CENTRE, atol=0.6)
    assert out.dimensions.width == pytest.approx(66.0, abs=0.3)
    assert np.median(out.solution.lens) == pytest.approx(LENS, abs=0.01)
    assert np.all(out.solution.image_sigma < 3) and set(out.solution.disagreement) == {3, 15, 27}
    support = out.support[15]
    assert support.points > 50 and len(support.markings) >= 3 and support.rms_px < 1.0
    # A size known for the video is held.
    held = sl.fit_shot_lines(track, frames, anchors, motions, DEFAULT_PITCH, W, H, known_size=(True, True))
    assert held.dimensions.width == pytest.approx(68.0, abs=0.05)


def test_frames_with_one_line_lean_on_the_rest_of_the_shot(shot):
    cams, motions, anchors, track = shot
    full = {t: prepared(cams[t], seed=t) for t in (3, 27)}
    weak = {t: prepared(cams[t], classes={"halfway_line"}, landmarks=False, seed=t) for t in range(9, 24, 3)}
    # A frame that weak is no keyframe: only the two at the ends are.
    out = sl.fit_shot_lines(track, {**full, **weak}, [anchors[0], anchors[2]], motions, DEFAULT_PITCH, W, H,
                            known_size=(True, True))
    assert errors(out.solution, cams)[8:24].max() < 0.5 * errors(track, cams)[8:24].max()


def test_a_saved_calibration_is_not_argued_with_and_a_blank_shot_gives_nothing(shot):
    cams, motions, anchors, track = shot
    # The user put the pitch 6 px to the right of the paint at frame 15.
    shift = np.array([[1.0, 0, 6.0], [0, 1, 0], [0, 0, 1]])
    said = replace(calibration_of(cams[15]), homography=shift @ cams[15].ground_homography(), source="saved",
                   sigma_px=0.2)
    frames = {t: prepared(cams[t], seed=t) for t in (3, 15, 27)}

    def miss(calibration) -> float:
        out = sl.fit_shot_lines(track, frames, [Anchor(15, 15, calibration)], motions, DEFAULT_PITCH, W, H)
        assert (15 in out.support) is (calibration.source != "saved")
        return out.solution.disagreement[15]
    # The paint in the frames around pulls a little; the frame's own is not held against the user.
    assert miss(said) < 1.0 < 2.5 < miss(replace(said, source="automatic"))

    empty = prepared(cams[0], classes={"halfway_line"}, landmarks=False)
    empty = replace(empty, evidence=empty.evidence.subset(np.zeros(len(empty.evidence), bool)))
    assert sl.fit_shot_lines(track, {0: empty}, anchors, motions, DEFAULT_PITCH, W, H) is None


def test_a_shot_of_weak_calibrations_is_rescued_from_the_right_one(shot):
    cams, motions, _, _ = shot
    times = [i / 25 for i in range(N)]
    frames = {t: prepared(cams[t], seed=t) for t in range(0, N, 4)}
    # Two put the pitch several metres away, where no frame has paint; one is about right.
    slid = [cams[t].ground_homography() @ np.array([[1.0, 0, dx], [0, 1, 4.0], [0, 0, 1]]) for t, dx in ((4, 7.0), (24, -9.0))]
    weak = [Anchor(4, 4, replace(calibration_of(cams[4], confidence="low"), homography=slid[0])),
            Anchor(24, 24, replace(calibration_of(cams[24], confidence="low"), homography=slid[1])),
            Anchor(12, 12, calibration_of(cams[12], np.random.default_rng(2), 5.0, confidence="low"))]
    fitted, anchors = sl.rescue_shot(N, W, H, times, weak, frames, motions, DEFAULT_PITCH)
    assert [a.t for a in anchors] == [12]
    assert errors(fitted.solution, cams).max() < 3
    assert sl.rescue_shot(N, W, H, times, [], frames, motions, DEFAULT_PITCH) is None


def test_a_frame_held_by_its_shot_keeps_the_shots_mapping(shot):
    """Its own few lines would let a fit slide; they are only compared."""
    cam = shot[0][14]
    frame = prepared(cam, classes={"halfway_line"}, landmarks=False)
    view = ShotView(cam.ground_homography(), cam.lens_k, DEFAULT_PITCH, tuple(cam.centre), 0.3, firm=True)
    out = hold_prepared(frame, view)
    assert out.status == "ok" and out.hypothesis == "track" and out.confidence == "medium" and not out.warnings
    h = np.array(out.homography_pitch_to_image)
    assert np.allclose(h / h[2, 2], view.homography / view.homography[2, 2], atol=1e-6) and out.lens_k == LENS
    assert out.markings and {m.class_id for m in out.markings} == {"halfway_line"} and out.projected_markings
    camera = camera_of(out.camera)
    assert _pitch_error(camera, cam) < 1.0 and np.allclose(camera.centre, cam.centre, atol=0.5)
    assert hold_prepared(frame, replace(view, firm=False)).confidence == "low"
