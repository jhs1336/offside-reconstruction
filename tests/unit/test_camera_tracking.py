"""Tests for following a broadcast camera through a shot.

Synthetic footage (``synthetic_broadcast``) is ray-cast through cameras
with known parameters: a camera that pans, tilts and zooms on a fixed
mount, with players running about and a score box fixed to the screen,
then a cut to another camera. Keyframes come from a stand-in calibrator
that reads the true camera, with errors added. Each piece must recover
what was put in: shot boundaries, the graphics, the picture's motion, the
movement classes, the keyframes, the camera's rotation, zoom and centre,
and the interpolation between frames. Accuracy on real broadcasts is
measured by ``python -m backend.vision.evaluation tracking``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.calibration.camera_tracking import (
    ArrayFrames,
    FlowTracker,
    KeyframeCalibration,
    PairMotion,
    TrackingSettings,
    camera_at,
    camera_at_time,
    classify,
    detect_boundaries,
    graphics_mask,
    holds_firmly,
    image_motion,
    interpolate_poses,
    is_static,
    keyframe_from_mapping,
    select_keyframes,
    split_shots,
    track_clip,
    track_incident,
)
from backend.vision.calibration.camera_tracking.models import FrameMotion, ShotBoundary
from backend.vision.calibration.camera_tracking.solve import (
    Anchor,
    SolveSettings,
    _Problem,
    _State,
    keyframes_only,
    lens_curve,
    relative_motion,
    solve_shot,
)
from backend.vision.calibration.camera_tracking.source import histogram_distance, movers_mask, prepare
from backend.vision.calibration.pitch_model import DEFAULT_PITCH
from tests.unit.synthetic_broadcast import (
    CENTRE,
    broadcast_camera,
    make_world,
    panning_zoom,
    players_at,
    render,
)

W, H = 320, 180


@pytest.fixture(scope="module")
def world():
    return make_world()


def calibration_of(cam: Camera, rng: np.random.Generator | None = None, px: float = 0.0, confidence: str = "high",
                   centre_error_m: float = 0.0) -> KeyframeCalibration:
    """What a calibrator would report for ``cam``: its ground homography with
    about ``px`` of error, and a camera whose centre is off by
    ``centre_error_m`` (one frame cannot fix it well)."""
    h = cam.ground_homography()
    if rng is not None and px:
        shift = np.eye(3)
        shift[:2, 2] = rng.normal(0, px, 2)
        h = shift @ h
    own = cam
    if rng is not None and centre_error_m:
        own = Camera(cam.focal_px, cam.rotation, cam.centre + rng.normal(0, centre_error_m, 3), cam.width,
                     cam.height, cam.lens_k)
    return KeyframeCalibration(h, cam.lens_k, cam.width, cam.height, DEFAULT_PITCH, "automatic", confidence,
                               camera=own, camera_rating="good", position_sigma_m=np.full(3, 2.0),
                               reliable=confidence in ("high", "medium"), sigma_px=1.5)


class TruthCalibrator:
    """Stand-in for the hybrid calibrator: looks each frame up by identity
    and reports its true camera, with a little error."""

    def __init__(self, images, cameras, px: float = 0.5, centre_error_m: float = 2.0, fail: set[int] = ()):
        self.index = {id(im): i for i, im in enumerate(images)}
        self.cameras = cameras
        self.rng = np.random.default_rng(3)
        self.px, self.centre_error_m, self.fail = px, centre_error_m, set(fail)
        self.calls: list[int] = []

    def __call__(self, images, dims, fixed, position):
        out = []
        for im in images:
            i = self.index[id(im)]
            self.calls.append(i)
            out.append(None if i in self.fail else
                       calibration_of(self.cameras[i], self.rng, self.px, centre_error_m=self.centre_error_m))
        return out


def _pitch_error(a: Camera, b: Camera) -> float:
    """90th percentile over the pitch both see of how far apart the two
    cameras put it (px)."""
    grid = np.array([(x, 0.0, z) for x in np.linspace(0, 105, 30) for z in np.linspace(0, 68, 20)])
    pa, fa = a.project(grid)
    pb, fb = b.project(grid)
    ok = fa & fb & (pb[:, 0] >= 0) & (pb[:, 0] <= b.width) & (pb[:, 1] >= 0) & (pb[:, 1] <= b.height)
    return float(np.percentile(np.hypot(*(pa[ok] - pb[ok]).T), 90))


# --- motion of the picture ---------------------------------------------------------


def test_image_motion_reads_shift_zoom_and_turn():
    shift = np.array([[1.0, 0, 5], [0, 1, -3], [0, 0, 1]])
    (dx, dy), scale, turn = image_motion(shift, 100, 80)
    assert (dx, dy, scale, turn) == pytest.approx((5, -3, 1.0, 0.0))
    c = np.array([[1, 0, -50], [0, 1, -40], [0, 0, 1.0]])
    zoom = np.linalg.inv(c) @ np.diag([1.1, 1.1, 1]) @ c
    (dx, dy), scale, turn = image_motion(zoom, 100, 80)
    assert (dx, dy, scale, turn) == pytest.approx((0, 0, 1.1, 0), abs=1e-9)
    a = math.radians(2)
    spin = np.linalg.inv(c) @ np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]) @ c
    assert image_motion(spin, 100, 80)[2] == pytest.approx(2.0)


def _motion(dx: float = 0.0, scale: float = 1.0, ok: bool = True) -> PairMotion:
    c = np.array([[1, 0, -W / 2], [0, 1, -H / 2], [0, 0, 1.0]])
    h = np.linalg.inv(c) @ np.array([[scale, 0, dx], [0, scale, 0], [0, 0, 1]]) @ c
    return PairMotion(ok, 100, 90, 80 if ok else 2, h if ok else None)


def test_movement_is_classified_per_frame_and_a_still_shot_is_static():
    motions = [None] + [_motion(dx=3.0)] * 5 + [_motion(scale=1.01)] * 5 + [_motion()] * 6
    frames = classify(motions, W, H)
    assert not frames[0].tracked and frames[0].kinds == []
    assert frames[3].kinds == ["pan"] and frames[8].kinds == ["zoom_in"] and frames[14].kinds == []
    assert not is_static(frames, W)
    still = classify([None] + [_motion(dx=0.01)] * 10, W, H)
    assert is_static(still, W)
    assert not is_static(classify([None] + [_motion(dx=0.01)] * 4 + [_motion(ok=False)], W, H), W)


# --- shots --------------------------------------------------------------------------


def _hist(i: int) -> np.ndarray:
    h = np.zeros(128, np.float32)
    h[i] = 1.0
    h[(i + 1) % 128] = 0.5
    return h / h.sum()


def test_a_cut_is_found_and_a_flash_is_not():
    rng = np.random.default_rng(0)
    base = rng.random(128).astype(np.float32)
    other = rng.random(128).astype(np.float32) ** 4
    hists = [(base + 0.02 * rng.random(128).astype(np.float32)) for _ in range(20)]
    hists += [(other + 0.02 * rng.random(128).astype(np.float32)) for _ in range(20)]
    hists = [h / h.sum() for h in hists]
    hists[8] = (other / other.sum()).astype(np.float32)  # one odd frame, then back: a flash
    motions = [None] + [_motion(dx=1.0)] * 39
    motions[8] = motions[9] = motions[20] = _motion(ok=False)
    found = detect_boundaries(list(range(100, 140)), hists, motions)
    assert [(b.kind, b.last_frame, b.first_frame) for b in found] == [("cut", 119, 120)]
    assert histogram_distance(hists[0], hists[25]) > 0.2


def test_a_gradual_transition_is_one_boundary():
    rng = np.random.default_rng(1)
    a, b = rng.random(128).astype(np.float32), rng.random(128).astype(np.float32) ** 4
    hists = []
    for i in range(40):
        w = min(max((i - 15) / 8, 0.0), 1.0)  # a dissolve over frames 15-23
        h = (1 - w) * a + w * b + 0.01 * rng.random(128).astype(np.float32)
        hists.append((h / h.sum()).astype(np.float32))
    motions = [None] + [_motion(dx=1.0) if not 15 <= i <= 23 else _motion(ok=False) for i in range(1, 40)]
    (found,) = detect_boundaries(list(range(40)), hists, motions)
    assert found.kind == "transition" and 13 <= found.last_frame <= 16 and 22 <= found.first_frame <= 24
    shots = split_shots(0, 39, [found], incident=30)
    assert [(s.first_frame, s.last_frame, s.contains_incident) for s in shots] == [
        (0, found.last_frame, False), (found.first_frame, 39, True)]


# --- graphics, players and flow --------------------------------------------------------


def test_graphics_are_masked_when_the_picture_moves(world):
    cams = panning_zoom(30, W, H)
    frames = [prepare(render(world, c, graphics=True)) for c in cams[::3]]
    mask = graphics_mask([f.small for f in frames], frames[0].gray.shape)
    assert mask is not None and mask.shape == frames[0].gray.shape
    gh, gw = mask.shape
    assert mask[int(0.06 * gh), int(0.1 * gw)]  # the score box
    assert not mask[int(0.6 * gh), int(0.5 * gw)]  # the pitch
    assert mask.mean() < 0.15
    still = [prepare(render(world, cams[0], graphics=True)).small for _ in range(10)]
    assert graphics_mask(still, frames[0].gray.shape) is None


def test_players_are_masked_but_the_painted_lines_are_not(world):
    cam = broadcast_camera(CENTRE, 0, 14, 900, 640, 360)
    image = render(world, cam, players=[(320, 250)])
    mask = movers_mask(image)
    assert mask is not None
    assert mask[235, 320]  # the player
    assert mask.mean() < 0.05  # lines and grass stay
    assert movers_mask(np.full((90, 160, 3), 40, np.uint8)) is None  # no pitch in view


def test_flow_follows_the_camera_not_the_graphics_or_players(world):
    cams = panning_zoom(60, W, H, lens_k=0.0)[20:32]  # mid-pan, about 0.7 degrees a frame
    images = [render(world, c, players_at(i, width=W, height=H), graphics=True) for i, c in enumerate(cams)]
    tracker = FlowTracker(W, H)  # no graphics mask: the tracker must notice them itself
    motions = [tracker.step(prepare(im).gray, prepare(im).movers) for im in images]
    assert motions[0] is None
    for i in (4, 8):
        m = motions[i]
        assert m.ok and m.inliers >= 20
        truth = cams[i].ground_homography() @ np.linalg.inv(cams[i - 1].ground_homography())
        pts = np.array([[W * 0.3, H * 0.6, 1], [W * 0.7, H * 0.8, 1]])
        mine = pts @ m.homography.T
        theirs = pts @ truth.T
        assert np.allclose(mine[:, :2] / mine[:, 2:], theirs[:, :2] / theirs[:, 2:], atol=0.5)


def test_relative_motion_recovers_turn_and_zoom():
    a = broadcast_camera(CENTRE, 5, 14, 1500, 1280, 720)
    b = broadcast_camera(CENTRE, 5.4, 14.1, 1530, 1280, 720)
    world_pts = np.array([(x, 0.0, z) for x in np.linspace(30, 80, 8) for z in np.linspace(5, 60, 6)])
    pa, _ = a.project_undistorted(world_pts)
    pb, _ = b.project_undistorted(world_pts)
    q, s = relative_motion(pa, pb, a.focal_px, 1280, 720)
    assert s == pytest.approx(1530 / 1500, rel=1e-6)
    assert np.allclose(q, b.rotation @ a.rotation.T, atol=1e-7)


# --- keyframes ----------------------------------------------------------------------------


def test_keyframes_cover_the_incident_interval_motion_and_lost_tracking():
    n = 100
    times = [i / 25 for i in range(n)]
    still = [FrameMotion(tracked=True, inliers=50, features=60)] * n
    chosen = select_keyframes(0, n - 1, 40, times, still, W)
    assert chosen[40] == "incident"
    assert {"interval", "shot_end"} <= set(chosen.values())
    assert sorted(chosen) == sorted(set(chosen))
    assert all(b - a >= 3 for a, b in zip(sorted(chosen), sorted(chosen)[1:]))
    # A fast pan adds keyframes; a lost pair adds one either side.
    fast = [FrameMotion(tracked=True, inliers=50, features=60, shift_px=(6.0, 0.0))] * n
    fast[70] = FrameMotion(tracked=False, inliers=0, features=3)
    moving = select_keyframes(0, n - 1, 40, times, fast, W)
    assert "motion" in moving.values()
    assert moving.get(69) == "after_lost_tracking" and moving.get(70) == "after_lost_tracking"
    # A static camera needs only the incident frame when it was saved.
    assert select_keyframes(0, n - 1, 40, times, still, W, static=True, anchor_saved=True) == {40: "incident"}


def test_the_lens_follows_the_zoom():
    flat = lens_curve([1000, 1100], [0.02, 0.04])
    assert float(flat(np.array(1500.0))) == pytest.approx(0.03)
    zoomed = lens_curve([800, 1200, 1800], [0.06, 0.04, 0.02])
    assert float(zoomed(np.array(1200.0))) == pytest.approx(0.04, abs=0.005)
    assert float(zoomed(np.array(5000.0))) == pytest.approx(0.02)  # clamped to what was seen


# --- the solve ---------------------------------------------------------------------------


def _pairs(cams: list[Camera], rng: np.random.Generator, noise: float = 0.2) -> list[PairMotion | None]:
    """Feature pairs between consecutive frames, as the flow would find them."""
    out: list[PairMotion | None] = [None]
    for a, b in zip(cams, cams[1:]):
        pts = np.column_stack([rng.uniform(20, a.width - 20, 64), rng.uniform(20, a.height - 20, 64)])
        rays = a.rays(pts)
        seen, _ = b.project(a.centre + 50 * rays)
        out.append(PairMotion(True, 64, 64, 64, np.eye(3), pts, seen + rng.normal(0, noise, seen.shape)))
    return out


def test_jacobians_match_finite_differences():
    rng = np.random.default_rng(5)
    cams = panning_zoom(6, W, H, lens_k=0.03)
    anchors = [Anchor(0, 0, calibration_of(cams[0])), Anchor(5, 5, calibration_of(cams[5]))]
    motions = _pairs(cams, rng)
    pairs = {t: (m.a, m.b) for t, m in enumerate(motions[1:])}
    r0 = np.stack([c.rotation for c in cams])
    f0 = np.array([c.focal_px for c in cams])
    problem = _Problem(6, W, H, r0, f0, anchors, pairs, np.full(6, 0.03), CENTRE + 1.0, 3.0, SolveSettings())
    state = _State(CENTRE + [0.5, -0.3, 0.2], np.einsum("nij,njk->nik", Rotation.from_rotvec(
        rng.normal(0, 0.003, (6, 3))).as_matrix(), r0), f0 * np.exp(rng.normal(0, 0.01, 6)))
    for part in (problem.keyframes, problem.flow, problem.plain):
        block = part(state, True)
        jac = np.zeros((len(block.r), problem.size))
        np.add.at(jac, (block.rows, block.cols), block.vals)
        numeric = np.zeros_like(jac)
        for j in range(problem.size):
            step = np.zeros(problem.size)
            step[j] = 1e-6
            numeric[:, j] = (part(state.moved(step), False).r - part(state.moved(-step), False).r) / 2e-6
        scale = np.abs(numeric).max()
        assert np.abs(jac - numeric).max() < 2e-3 * scale, part.__name__


def test_the_solve_recovers_a_panning_zooming_camera_and_rejects_a_bad_keyframe():
    rng = np.random.default_rng(7)
    n = 60
    cams = panning_zoom(n, 640, 360, lens_k=0.02)
    times = [i / 25 for i in range(n)]
    anchors = [Anchor(t, t, calibration_of(cams[t], rng, 0.5, centre_error_m=3.0)) for t in (2, 20, 40, 57)]
    # A misnamed calibration: the pitch shifted by a few metres.
    wrong = cams[30].ground_homography() @ np.array([[1, 0, 6.0], [0, 1, 3.0], [0, 0, 1]])
    anchors.append(Anchor(30, 30, KeyframeCalibration(wrong, 0.02, 640, 360, DEFAULT_PITCH, "automatic", "medium",
                                                     camera=cams[30], sigma_px=3.0)))
    sol = solve_shot(n, 640, 360, times, anchors, _pairs(cams, rng))
    assert sol is not None and sol.rejected == {30}
    assert np.allclose(sol.centre, CENTRE, atol=0.5)
    errors = [_pitch_error(sol.camera(t, 640, 360), cams[t]) for t in range(n)]
    assert max(errors) < 2.0
    assert np.allclose(sol.focals, [c.focal_px for c in cams], rtol=0.01)
    assert np.all(sol.image_sigma < 5) and np.all(sol.image_sigma > 0)
    # Without the flow, interpolating the keyframes alone is much worse mid-pan.
    loose = keyframes_only(n, 640, 360, times, anchors[:4])
    assert max(_pitch_error(loose[t], cams[t]) for t in range(n)) > max(errors)


def test_a_single_keyframe_and_the_flow_carry_the_whole_shot():
    rng = np.random.default_rng(8)
    n = 40
    cams = panning_zoom(n, 640, 360, lens_k=0.0)
    sol = solve_shot(n, 640, 360, [i / 25 for i in range(n)], [Anchor(20, 20, calibration_of(cams[20]))],
                     _pairs(cams, rng, noise=0.1))
    assert max(_pitch_error(sol.camera(t, 640, 360), cams[t]) for t in range(n)) < 3.0


# --- interpolation ---------------------------------------------------------------------------


def test_interpolation_is_spherical_in_rotation_and_geometric_in_focal():
    a = broadcast_camera(CENTRE, 0, 10, 1000, 640, 360)
    b = broadcast_camera(CENTRE, 20, 10, 4000, 640, 360)
    r, f, k = interpolate_poses([0.0, 1.0], np.stack([a.rotation, b.rotation]), [1000, 4000], [0.0, 0.02],
                                [0.5, 2.0])
    assert f[0] == pytest.approx(2000) and k[0] == pytest.approx(0.01)
    half = Rotation.from_matrix(r[0] @ a.rotation.T).magnitude()
    assert half == pytest.approx(Rotation.from_matrix(b.rotation @ a.rotation.T).magnitude() / 2)
    assert np.allclose(r[1], b.rotation)  # held beyond the end


# --- the whole pipeline ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def clip(world):
    """45 frames of a panning, zooming camera, then a cut to another."""
    cams = panning_zoom(45, W, H, lens_k=0.02)
    other = [broadcast_camera(CENTRE + [25, 0, 0], 15, 22, 900, W, H, 0.01)] * 12
    truth = cams + other
    images = [render(world, c, players_at(i, width=W, height=H), graphics=True) for i, c in enumerate(truth)]
    return images, truth


def test_track_incident_follows_the_camera_through_its_shot_only(clip):
    images, truth = clip
    calibrator = TruthCalibrator(images, truth)
    track = track_incident(ArrayFrames(images), 22, calibrator, TrackingSettings(before_s=5, after_s=5))
    assert track.status == "ok"
    assert [(b.kind, b.first_frame) for b in track.boundaries] == [("cut", 45)]
    assert track.shot.first_frame == 0 and track.shot.last_frame == 44
    assert [s.analysed for s in track.shots] == [True, False]
    assert any("cuts to another shot at frame 45" in w for w in track.warnings)
    assert max(calibrator.calls) < 45  # nothing after the cut is calibrated
    assert len(track.frames) == 45 and track.frames[22].index == 22
    assert track.keyframes[0].reason in ("incident", "shot_end") and any(k.reason == "incident" for k in track.keyframes)
    assert np.allclose(track.position_m, CENTRE, atol=1.0)
    for f in track.frames:
        assert _pitch_error(camera_at(track, f), truth[f.index]) < 3.0
        assert f.focal_px == pytest.approx(truth[f.index].focal_px, rel=0.02)
    m = track.movement
    assert m.label == "moving" and m.zoom_ratio == pytest.approx(1.6, rel=0.03)
    assert m.kinds.get("pan", 0) > 20 and m.kinds.get("zoom_in", 0) > 20
    # Between two frames, the camera is interpolated.
    mid = camera_at_time(track, (track.frames[10].time_s + track.frames[11].time_s) / 2)
    assert truth[10].focal_px < mid.focal_px < truth[11].focal_px


def test_a_saved_calibration_is_kept_and_a_static_camera_needs_no_more(world):
    cam = broadcast_camera(CENTRE, 5, 14, 700, W, H, 0.0)
    images = [render(world, cam, players_at(i, width=W, height=H)) for i in range(20)]
    calibrator = TruthCalibrator(images, [cam] * 20)
    saved = keyframe_from_mapping(cam.ground_homography(), 0.0, W, H, DEFAULT_PITCH, None, lens_measured=False)
    track = track_incident(ArrayFrames(images), 10, calibrator, TrackingSettings(), saved=saved)
    assert track.status == "ok" and track.movement.label == "static"
    assert calibrator.calls == []
    assert [k.source for k in track.keyframes] == ["saved"]
    assert all(_pitch_error(camera_at(track, f), cam) < 1.0 for f in track.frames)


def test_every_shot_is_calibrated_afresh_after_a_cut(clip):
    images, truth = clip
    calibrator = TruthCalibrator(images, truth)
    tracks = track_clip(ArrayFrames(images), 0, len(images) - 1, calibrator)
    assert [(t.shot.first_frame, t.shot.last_frame) for t in tracks] == [(0, 44), (45, 56)]
    assert all(t.status == "ok" for t in tracks)
    assert any(i >= 45 for i in calibrator.calls)
    assert np.allclose(tracks[1].position_m, CENTRE + [25, 0, 0], atol=1.5)


def test_a_shot_that_cannot_be_calibrated_fails_with_a_reason(clip):
    images, truth = clip
    calibrator = TruthCalibrator(images, truth, fail=set(range(len(images))))
    track = track_incident(ArrayFrames(images), 22, calibrator, TrackingSettings())
    assert track.status == "failed" and track.frames == []
    assert any("could be calibrated" in w or "calibrated reliably" in w for w in track.warnings)
    assert all(k.status == "failed" for k in track.keyframes)


class LineCalibrator(TruthCalibrator):
    """Also reports the frames' line pixels, as the hybrid calibrator does."""

    def __init__(self, *args, confidence: str = "high", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.confidence = confidence

    def with_lines(self, images, dims, fixed, position):
        from dataclasses import replace

        out = []
        for im, cal in zip(images, self(images, dims, fixed, position)):
            cam = self.cameras[self.index[id(im)]]
            if cal is not None and self.confidence == "low":
                cal = replace(cal, confidence="low", reliable=False)
            out.append((cal, self.found(cam)))
        return out

    @staticmethod
    def found(cam: Camera):
        """Drawn at 960 wide, the synthetic evidence's size, and scaled."""
        from dataclasses import replace

        from backend.vision.calibration.hybrid_calibration.calibrator import PreparedFrame
        from tests.unit.test_hybrid_calibration import synthetic_detection, synthetic_evidence

        unit = 960 / cam.width
        h = Camera(cam.focal_px * unit, cam.rotation, cam.centre, 960, 540, cam.lens_k).ground_homography()
        evidence = synthetic_evidence(h, cam.lens_k, noise=0.3)
        detection = synthetic_detection(h, cam.lens_k)
        keypoints = [k.model_copy(update={"u": k.u / unit, "v": k.v / unit}) for k in detection.keypoints]
        return PreparedFrame(detection.model_copy(update={"image_width": cam.width, "image_height": cam.height,
                                                          "keypoints": keypoints}),
                             replace(evidence, points=evidence.points / unit), None, {})


def test_the_shots_lines_sharpen_the_track(clip):
    images, truth = clip
    settings = TrackingSettings(before_s=5, after_s=5)
    errors = {}
    for kind in (TruthCalibrator, LineCalibrator):
        track = track_incident(ArrayFrames(images), 22, kind(images, truth, px=3.0), settings)
        errors[kind] = np.median([_pitch_error(camera_at(track, f), truth[f.index]) for f in track.frames])
        assert (track.lines is None) is (kind is TruthCalibrator)
    assert errors[LineCalibrator] < 0.6 * errors[TruthCalibrator]
    assert not track.lines.rescued and len(track.lines.frames) == len(track.keyframes)
    assert all(f.points > 50 and f.markings >= 2 and f.rms_px < 1.0 for f in track.lines.frames)
    assert holds_firmly(track, track.frames[22])


def test_the_frames_around_say_when_they_disagree_with_a_saved_calibration(clip):
    images, truth = clip
    settings = TrackingSettings(before_s=5, after_s=5)
    right = truth[22].ground_homography()
    # The pitch 2 m along, as with one line taken for another: a track through it follows the user.
    slid = right @ np.array([[1.0, 0, 2.0], [0, 1, 0], [0, 0, 1]])
    apart = {}
    for name, h, measured in (("right", right, True), ("slid", slid, True), ("by hand", right, False)):
        saved = keyframe_from_mapping(h, 0.02, W, H, DEFAULT_PITCH, None, lens_measured=measured)
        track = track_incident(ArrayFrames(images), 22, LineCalibrator(images, truth), settings, saved=saved)
        assert track.status == "ok"
        apart[name] = track.saved_apart_px
    assert apart["right"] < 6 and apart["slid"] > 20
    assert apart["by hand"] is None  # one without a lens is not held against these


def test_lines_the_network_misnames_are_left_out(clip):
    """As on footage it never learned from: the names contradict the keyframes."""
    from dataclasses import replace

    images, truth = clip

    class Misnaming(LineCalibrator):
        @staticmethod
        def found(cam):
            frame = LineCalibrator.found(cam)
            probs = np.roll(frame.evidence.probs, 7, axis=1)
            blank = frame.detection.model_copy(update={"keypoints": []})
            return replace(frame, evidence=replace(frame.evidence, probs=probs), detection=blank)

    settings = TrackingSettings(before_s=5, after_s=5)
    track = track_incident(ArrayFrames(images), 22, Misnaming(images, truth), settings)
    plain = track_incident(ArrayFrames(images), 22, TruthCalibrator(images, truth), settings)
    assert track.status == "ok" and track.lines is None and track.position_m == plain.position_m


def test_a_shot_of_weak_frames_rests_on_all_their_lines_together(clip):
    images, truth = clip
    calibrator = LineCalibrator(images, truth, px=2.0, confidence="low")
    track = track_incident(ArrayFrames(images), 22, calibrator, TrackingSettings(before_s=5, after_s=5))
    assert track.status == "ok" and track.lines.rescued
    assert any("fitting the painted lines" in w for w in track.warnings)
    assert np.median([_pitch_error(camera_at(track, f), truth[f.index]) for f in track.frames]) < 2.0
    assert {k.status for k in track.keyframes} == {"unreliable"} and not holds_firmly(track, track.frames[22])
    # Without their lines there is nothing to rest on.
    alone = track_incident(ArrayFrames(images), 22, calibrator, TrackingSettings(before_s=5, after_s=5, lines=None))
    assert alone.status == "failed"


def test_boundaries_model_round_trip():
    b = ShotBoundary(kind="cut", last_frame=3, first_frame=4, histogram_distance=0.5)
    assert ShotBoundary.model_validate_json(b.model_dump_json()) == b


def test_ground_start_puts_the_pitch_where_the_tracked_camera_sees_it():
    from backend.vision.calibration.camera_model import look_at
    from backend.vision.calibration.camera_tracking import CameraTrack, TrackedFrame, ground_start
    from backend.vision.calibration.models import PitchDimensions

    cam = look_at([52.0, 15.0, 100.0], [20.0, 0.0, 30.0], 2000.0, 1280, 720)
    frame = TrackedFrame(index=7, pts=7, time_s=0.28, source="tracked", focal_px=cam.focal_px, fov_deg=(35.0, 20.0),
                         rotation_world_to_camera=cam.rotation.tolist(), lens_k=0.0, pan_deg=0.0, tilt_deg=0.0,
                         roll_deg=0.0)
    track_dims = PitchDimensions(length=105.0, width=68.0)
    track = CameraTrack(status="ok", image_width=1280, image_height=720, window=(0, 10), incident_frame=7,
                        dimensions=track_dims, position_m=tuple(cam.centre), frames=[frame])
    pitch = np.array([[16.5, 13.84], [11.0, 34.0], [0.0, 24.84]])
    expected, _ = cam.project_undistorted(np.column_stack([pitch[:, 0], np.zeros(3), pitch[:, 1]]))

    def image(h, pts):
        q = np.column_stack([pts, np.ones(len(pts))]) @ h.T
        return q[:, :2] / q[:, 2:]

    assert np.allclose(image(ground_start(track, frame, track_dims), pitch), expected, atol=1e-6)
    # For another pitch size, the same corners land where the track's do.
    other = PitchDimensions(length=100.0, width=64.0)
    corners = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 64.0], [0.0, 64.0]])
    track_corners = corners * [105.0 / 100.0, 68.0 / 64.0]
    assert np.allclose(image(ground_start(track, frame, other), corners),
                       image(ground_start(track, frame, track_dims), track_corners), atol=1e-6)
