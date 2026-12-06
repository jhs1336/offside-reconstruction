"""Players and the ball in the world: ground projections kept apart from the
bodies over them, root transforms, feet against the ground contacts, and
the ball's height from its path through the neighbouring frames."""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend.vision.ball.models import BallDetection, BallDetectorInfo, BallTrack, BallTrackPoint
from backend.vision.calibration.camera_model.camera import look_at
from backend.vision.ground_positions.models import FootPosition
from backend.vision.selection import ScenePerson
from backend.vision.detection.models import BoundingBox
from backend.vision.world.ball import (
    BallContact,
    BallInputs,
    BallObservation,
    contact_from,
    fit_trajectory,
    reconstruct_ball,
    size_depth_m,
    window_around,
)
from backend.vision.world.frames import world_to_image
from backend.vision.world.models import BALL_DIAMETER_M, BALL_RADIUS_M
from backend.vision.world.people import FOOT_POINTS, BodyInput, person_object, root_transform
from backend.vision.world.transform import Similarity

W, H = 1280, 720
FPS = 25.0
LANDMARKS = ("neck", "pelvis", "left_hip", "right_hip", *FOOT_POINTS["left"], *FOOT_POINTS["right"])


def _camera(t: float = 0.0):
    """A broadcast camera panning slowly, as a camera track's frames do."""
    target = np.array([45.0 + 4.0 * t, 0.0, 34.0])
    return look_at([52.5, 18.0, 100.0], target, 1500.0 * (1 + 0.05 * t), W, H, roll_deg=0.5, lens_k=-0.05)


# --- the ball ------------------------------------------------------------------


def _observations(path, frames=range(-15, 16), noise=0.6, seed=0, kick_at=None):
    rng = np.random.default_rng(seed)
    out = []
    for k in frames:
        t = k / FPS
        cam = _camera(t)
        p = np.asarray(path(t), float)
        pix = world_to_image(cam, p[None])[0] + rng.normal(0, noise, 2)
        depth = float(cam.rotation[2] @ (p - cam.centre))
        size = cam.focal_px * BALL_DIAMETER_M / depth / 1.0175 * math.exp(rng.normal(0, 0.05))
        out.append(BallObservation(frame_index=100 + k, time_s=t, image=tuple(pix), camera=cam, sigma_px=3.5,
                                   size_px=size, kick=kick_at is not None and k == kick_at))
    return out


def _incident(path, observations):
    cam = _camera(0.0)
    image = tuple(world_to_image(cam, np.asarray(path(0.0), float)[None])[0])
    return BallInputs(image=image, camera=cam, size_px=observations[15].size_px, observations=tuple(observations))


def _ground_pass(t):
    # Dribbled slowly, then passed along the pitch at the incident frame.
    start = np.array([48.0, BALL_RADIUS_M, 30.0])
    if t < 0:
        return start + np.array([1.5, 0.0, 0.5]) * t
    return start + np.array([12.0, 0.0, -5.0]) * t + 0.5 * np.array([-1.0, 0.0, 0.4]) * t * t


def _flight(p0, v0, t, drag=0.015, h=0.001):
    """Free flight with gravity and air drag, integrated (backwards for t < 0)."""
    p, v = np.array(p0, float), np.array(v0, float)
    step = h if t >= 0 else -h
    for _ in range(int(round(abs(t) / h))):
        a = np.array([0.0, -9.81, 0.0]) - drag * np.linalg.norm(v) * v
        v = v + a * step
        p = p + v * step
    return p


def _header(t):
    # Arriving from the right and going back up to the left at 2.3 m.
    start = (50.0, 2.3, 32.0)
    return _flight(start, (-9.0, -3.0, 2.0) if t < 0 else (-11.0, 4.0, -3.0), t)


def test_a_ground_pass_is_on_the_pitch():
    obs = _observations(_ground_pass)
    result = fit_trajectory(obs)
    assert not isinstance(result, str)
    assert not result.flies and result.chosen.rms_px < 2.0
    r = reconstruct_ball(_incident(_ground_pass, obs))
    assert r.state == "ground" and r.method == "ground_plane" and r.height_m == pytest.approx(BALL_RADIUS_M)
    assert r.trajectory is not None and r.trajectory.model == "rolling"
    assert {h.kind for h in r.hypotheses} == {"ground_plane", "size", "rolling", "ballistic"}


def test_a_header_is_read_in_the_air_from_its_path():
    obs = _observations(_header)
    r = reconstruct_ball(_incident(_header, obs))
    assert r.state == "airborne" and r.method == "trajectory"
    # Moving across the view, its depth is loosely held: the truth within two sigmas.
    assert r.sigma_m is not None and 0 < r.sigma_m < 1.0 and abs(r.height_m - 2.3) <= 2 * r.sigma_m
    assert r.height_m > 1.2
    assert r.automatic_state == "airborne" and r.trajectory.model == "ballistic"
    assert r.trajectory.pieces == ["ballistic", "ballistic"] and r.trajectory.break_s == pytest.approx(0.0, abs=0.09)
    # The path covers every frame from the first detection to the last.
    frames = [p.frame_index for p in r.trajectory.path]
    assert frames == list(range(85, 116)) and all(p.observed for p in r.trajectory.path)
    assert r.trajectory.position_m[1] == pytest.approx(r.height_m, abs=1e-3)


def r_height(inputs):
    return reconstruct_ball(inputs).height_m


def test_the_user_sets_the_height_or_the_point_under_the_ball():
    obs = _observations(_header)
    inputs = _incident(_header, obs)
    manual = reconstruct_ball(BallInputs(**{**inputs.__dict__, "manual_height_m": 1.0}))
    assert manual.method == "manual" and manual.height_m == 1.0 and manual.state == "airborne"
    assert manual.automatic_state == "airborne" and manual.automatic_height_m == r_height(inputs)
    under = reconstruct_ball(BallInputs(**{**inputs.__dict__, "manual_under_pitch_m": (50.0, 32.0)}))
    assert under.method == "manual_point_under" and under.height_m == pytest.approx(2.3, abs=0.05)
    on_ground = reconstruct_ball(BallInputs(**{**inputs.__dict__, "manual_height_m": BALL_RADIUS_M}))
    assert on_ground.state == "ground"


def test_without_neighbouring_frames_the_ball_is_assumed_on_the_pitch():
    cam = _camera()
    p = np.array([[50.0, 2.0, 30.0]])
    image = tuple(world_to_image(cam, p)[0])
    depth = float(cam.rotation[2] @ (p[0] - cam.centre))
    size = cam.focal_px * BALL_DIAMETER_M / depth / 1.0175
    r = reconstruct_ball(BallInputs(image=image, camera=cam, size_px=size))
    assert r.state == "unknown" and r.height_m == pytest.approx(BALL_RADIUS_M) and r.trajectory is None
    assert any("assumed on the pitch" in n for n in r.notes)
    # The apparent size alone reads it about right, with a wide spread.
    s = next(h for h in r.hypotheses if h.kind == "size")
    assert s.height_m == pytest.approx(2.0, abs=0.05) and s.sigma_m > 0.5
    assert size_depth_m(cam, size) == pytest.approx(depth, rel=1e-6)


def test_too_few_detections_are_said():
    obs = _observations(_header, frames=range(-2, 2))
    assert "at least" in fit_trajectory(obs)
    r = reconstruct_ball(BallInputs(image=(640.0, 400.0), camera=_camera(), observations=tuple(obs)))
    assert r.state == "unknown" and any("at least" in n for n in r.notes)


def test_the_window_stops_at_other_kicks_and_breaks_at_one_near_the_incident():
    obs = _observations(_ground_pass, kick_at=-10)
    kept, breaks = window_around(obs)
    assert kept[0].frame_index == 90 and len(breaks) == 2 * 2 + 1
    obs = _observations(_ground_pass, kick_at=1)
    kept, breaks = window_around(obs)
    assert kept[0].frame_index == 85 and breaks == [pytest.approx(1 / FPS)]


def test_observations_from_a_track_keep_only_detected_points(monkeypatch):
    import backend.vision.calibration.camera_tracking.models as camera_tracking
    from backend.vision.world.ball import observations_from_track

    class _CameraTrack:
        status, position_m, repeated_frames, frame_rate = "ok", (52.5, 18.0, 100.0), [102], FPS

        def frame(self, index):
            return index if 99 <= index <= 103 else None

    def point(i, source):
        d = BallDetection(x=600.0 + i, y=400.0, width=12.0, height=11.0, confidence=0.9, frame_index=i)
        return BallTrackPoint(frame_index=i, x=600.0 + i, y=400.0, source=source, uncertainty_px=3.0,
                              reliability=0.9, detection=d if source == "detected" else None)

    track = BallTrack(created_at="2026-12-06T00:00:00Z", detector=BallDetectorInfo(name="x", keep_threshold=0.1),
                      tracker={}, first_frame_index=99, last_frame_index=104, fps=FPS, segments=[], frames=[],
                      points=[point(99, "detected"), point(100, "flow"), point(101, "detected"),
                              point(102, "detected"), point(103, "interpolated"), point(104, "detected")])
    monkeypatch.setattr(camera_tracking, "camera_at", lambda track_, frame: _camera())
    obs = observations_from_track(track, _CameraTrack(), 101)
    # 100 and 103 are not detections, 102 is a repeated frame, 104 is off the camera track.
    assert [o.frame_index for o in obs] == [99, 101]
    assert obs[0].time_s == pytest.approx(-2 / FPS) and obs[0].size_px == pytest.approx(11.5)


def _box_person(key, pitch, box):
    return ScenePerson(key=key, origin="detection", class_name="player", team=0, image=(0.0, 0.0), pitch_m=pitch,
                       method="feet", uncertainty_m=0.25, box=BoundingBox(x_min=box[0], y_min=box[1], x_max=box[2],
                                                                         y_max=box[3]))


def test_the_ball_is_on_the_person_whose_box_it_is_in():
    people = [_box_person("det_000", (50.0, 30.0), (600, 300, 660, 420)),
              _box_person("det_001", (51.0, 30.0), (640, 310, 700, 430))]
    # In both boxes: the one whose centre it is nearer, in box units.
    c = contact_from((650.0, 330.0), people)
    assert c.key == "det_000" and c.pitch_m == (50.0, 30.0) and c.spread_m == pytest.approx(math.hypot(0.25, 0.35))
    assert contact_from((690.0, 420.0), people).key == "det_001"
    # Just outside a box, within its margin, and well outside.
    assert contact_from((598.0, 300.0), people).key == "det_000"
    assert contact_from((100.0, 100.0), people) is None


def test_a_header_without_a_path_is_read_from_the_player_it_touches():
    cam = _camera()
    head = np.array([[50.0, 2.2, 32.0]])
    image = tuple(world_to_image(cam, head)[0])
    contact = BallContact(key="det_003", pitch_m=(50.0, 32.0), sigma_m=0.25)
    r = reconstruct_ball(BallInputs(image=image, camera=cam, contact=contact))
    assert r.state == "airborne" and r.method == "contact" and r.height_m == pytest.approx(2.2, abs=0.01)
    assert r.trajectory is None and next(h for h in r.hypotheses if h.kind == "contact").sigma_m > 0
    # A ball on the pitch a little in front of a player's feet stays on the pitch.
    feet = np.array([[50.0, BALL_RADIUS_M, 31.6]])
    on_pitch = reconstruct_ball(BallInputs(image=tuple(world_to_image(cam, feet)[0]), camera=cam, contact=contact))
    assert on_pitch.state == "ground" and on_pitch.height_m == pytest.approx(BALL_RADIUS_M)
    # A ray far above anyone's reach over the player: not on them.
    high = np.array([[50.0, 6.0, 32.0]])
    over = reconstruct_ball(BallInputs(image=tuple(world_to_image(cam, high)[0]), camera=cam, contact=contact))
    assert over.state == "ground" and any("higher than a player reaches" in n for n in over.notes)


def test_the_path_after_a_header_is_tied_to_the_player():
    # Only the flight after the header is seen (the tracker's kick at the
    # incident frame, three detections before it): one piece, tied to the head.
    obs = _observations(_header, frames=[-3, -2, -1, *range(0, 12)], kick_at=0)
    kept, breaks = window_around(obs)
    assert [o.frame_index - 100 for o in kept] == list(range(0, 12)) and breaks == []
    inputs = _incident(_header, _observations(_header))
    contact = BallContact(key="det_003", pitch_m=(50.0, 32.0), sigma_m=0.25)
    r = reconstruct_ball(BallInputs(image=inputs.image, camera=inputs.camera, observations=tuple(obs), contact=contact))
    assert r.state == "airborne" and r.method == "trajectory" and r.height_m == pytest.approx(2.3, abs=0.2)
    assert r.trajectory.pieces == ["ballistic"]


def test_candidates_on_the_trackers_bridged_points_count_as_detections(monkeypatch):
    import backend.vision.calibration.camera_tracking.models as camera_tracking
    from backend.vision.ball.models import BallFrameDetections
    from backend.vision.world.ball import observations_from_track

    class _CameraTrack:
        status, position_m, repeated_frames, frame_rate = "ok", (52.5, 18.0, 100.0), [], FPS

        def frame(self, index):
            return index

    def cand(i, x, score):
        return BallDetection(x=x, y=400.0, width=10.0, height=10.0, confidence=score, frame_index=i)

    points = [BallTrackPoint(frame_index=i, x=600.0 + i, y=400.0, source=src, uncertainty_px=3.0, reliability=0.5)
              for i, src in ((1, "flow"), (2, "interpolated"), (3, "flow"), (4, "predicted"))]
    frames = [BallFrameDetections(frame_index=i, image_size=(W, H), detections=d) for i, d in (
        (1, [cand(1, 603.0, 0.2), cand(1, 300.0, 0.6)]),  # on the path (2 px off), and elsewhere
        (2, [cand(2, 640.0, 0.3)]),  # 38 px off: not the ball
        (4, [cand(4, 604.0, 0.4)]))]  # a predicted point: never used
    track = BallTrack(created_at="2026-12-06T00:00:00Z", detector=BallDetectorInfo(name="x", keep_threshold=0.1),
                      tracker={}, first_frame_index=1, last_frame_index=4, fps=FPS, segments=[], frames=frames,
                      points=points)
    monkeypatch.setattr(camera_tracking, "camera_at", lambda track_, frame: _camera())
    obs = observations_from_track(track, _CameraTrack(), 1)
    assert [(o.frame_index, o.image, o.on_path) for o in obs] == [(1, (603.0, 400.0), True)]
    assert obs[0].size_px == 10.0


# --- players --------------------------------------------------------------------


def _skeleton(at=(50.0, 30.0), lift=0.0, facing=90.0, stance=0.3) -> np.ndarray:
    """A standing person's torso and feet at a pitch point, facing a heading."""
    f = np.array([math.cos(math.radians(facing)), 0.0, math.sin(math.radians(facing))])
    left = np.cross([0.0, 1.0, 0.0], f)
    base = np.array([at[0], lift, at[1]])
    pts = {"neck": base + [0, 1.5, 0], "pelvis": base + [0, 0.95, 0], "left_hip": base + [0, 0.95, 0] + 0.12 * left,
           "right_hip": base + [0, 0.95, 0] - 0.12 * left}
    for side, sign in (("left", 1), ("right", -1)):
        foot = base + sign * stance / 2 * left
        for name, off in zip(FOOT_POINTS[side], ([0, 0.08, 0], [0, 0.0, 0], 0.18 * f, 0.15 * f)):
            pts[name] = foot + off
    return np.array([pts[n] for n in LANDMARKS])


def _body(keypoints, facing=90.0) -> BodyInput:
    support = keypoints[[LANDMARKS.index(n) for n in (*FOOT_POINTS["left"], *FOOT_POINTS["right"])]][:, [0, 2]].mean(0)
    return BodyInput(approach="hybrid", mesh="det_000", source_frame="body_model", to_world=Similarity.identity(),
                     support_pitch_m=tuple(support), lowest_m=float(keypoints[:, 1].min()), stature_m=1.8,
                     facing_deg=facing, keypoints=keypoints, names=LANDMARKS, levels={"pelvis": "high"})


def _person(at=(50.0, 30.0), feet=(), airborne=None, height=None, method="feet") -> ScenePerson:
    return ScenePerson(key="det_000", origin="detection", class_name="player", team=0, image=(640.0, 400.0),
                       pitch_m=at, method=method, uncertainty_m=0.2, feet=list(feet), airborne=airborne,
                       airborne_height_m=height)


def _foot(side, pitch):
    return FootPosition(side=side, keypoints=["heel"], image=(0.0, 0.0), pitch_m=pitch)


def test_the_root_frame_is_the_pelvis_turned_to_the_facing():
    k = _skeleton(facing=30.0)
    root = root_transform(_body(k, facing=None))
    assert root.facing_source == "joints" and root.facing_deg == pytest.approx(30.0, abs=0.5)
    r = np.array(root.rotation)
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-5)
    assert np.linalg.det(r) == pytest.approx(1.0) and r[:, 1] == pytest.approx([0, 1, 0])
    assert root.origin_m == pytest.approx((50.0, 0.95, 30.0)) and root.pelvis_above_feet_m == pytest.approx(0.95)
    assert root_transform(_body(k, facing=30.0)).facing_source == "summary"


def test_feet_on_the_pitch_align_with_the_feet_ground_positions_saw():
    k = _skeleton(at=(50.0, 30.0), facing=90.0)  # left foot at x + 0.15, right at x - 0.15
    # Only the left foot was seen, 0.3 m further along x: that foot is matched
    # (its centre: x + 0.15, and its toes put it 0.0825 m forward).
    p = _person(at=(50.45, 30.0), feet=[_foot("left", (50.15 + 0.3, 30.0825))])
    kept = person_object(p, _body(k), "image")
    assert kept.alignment.matched == "contact_feet" and kept.alignment.mode == "kept"
    left = next(f for f in kept.feet if f.side == "left")
    assert left.used and left.on_ground and not left.swapped
    assert kept.alignment.offset_m == pytest.approx(0.3, abs=0.01)
    moved = person_object(p, _body(k), "ground")
    left = next(f for f in moved.feet if f.side == "left")
    assert left.contact_offset_m == pytest.approx(0.0, abs=1e-3)
    assert moved.body.scene_offset_m == pytest.approx((0.3, 0.0, 0.0), abs=0.01)
    # The ground projection is the selection's, whatever the body did.
    assert moved.ground.pitch_m == (50.45, 30.0) and moved.root.origin_m[0] == pytest.approx(50.3, abs=0.01)
    assert {j.name for j in moved.pose} == set(LANDMARKS) and moved.pose[1].level == "high"


def test_swapped_feet_are_matched_the_other_way():
    k = _skeleton(facing=90.0)
    body_left = k[LANDMARKS.index("left_heel")][[0, 2]]
    body_right = k[LANDMARKS.index("right_heel")][[0, 2]]
    p = _person(feet=[_foot("left", tuple(body_right + [0.03, 0.06])), _foot("right", tuple(body_left + [0.03, 0.06]))])
    o = person_object(p, _body(k), "image")
    assert all(f.swapped for f in o.feet) and o.alignment.offset_m < 0.05
    assert any("swapped" in n for n in o.notes)


def test_a_jumping_player_stays_over_their_ground_projection():
    # The track has them in the air, lower foot 0.4 m up; the body agrees.
    k = _skeleton(lift=0.4)
    p = _person(airborne=True, height=0.4, method="temporal")
    o = person_object(p, _body(k), "ground")
    assert o.alignment.matched == "support" and o.corrections == []
    assert o.height_m == pytest.approx(0.4) and o.root.pelvis_height_m == pytest.approx(1.35)
    assert all(not f.on_ground for f in o.feet)
    assert o.ground.airborne and o.ground.pitch_m == (50.0, 30.0) and o.ground.airborne_height_m == 0.4
    assert any("In the air" in n for n in o.notes)
    # A body that came out on the pitch is lifted to the track's height.
    lifted = person_object(p, _body(_skeleton()), "image")
    h = next(c for c in lifted.corrections if c.kind == "height")
    assert h.applied and lifted.body.scene_offset_m[1] == pytest.approx(0.4)
    # With no body, they stand at their ground projection, their feet up.
    plain = person_object(p)
    assert plain.position_m == (50.0, 0.4, 30.0) and plain.pitch_m == (50.0, 30.0) and plain.ground.airborne


def test_the_vertical_follows_the_track_and_only_lifts_without_one():
    floating = _body(_skeleton(lift=0.2))
    on_pitch = person_object(_person(airborne=False), floating)
    assert on_pitch.body.scene_offset_m[1] == pytest.approx(-0.2) and on_pitch.height_m == pytest.approx(0.0)
    unknown = person_object(_person(airborne=None), floating)
    assert unknown.body.scene_offset_m[1] == 0.0 and unknown.height_m == pytest.approx(0.2)
    sunk = person_object(_person(airborne=None), _body(_skeleton(lift=-0.1)))
    assert sunk.body.scene_offset_m[1] == pytest.approx(0.1)
    noise = person_object(_person(airborne=False), _body(_skeleton(lift=0.03)))
    assert noise.body.scene_offset_m[1] == 0.0 and noise.corrections == []
