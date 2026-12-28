"""Ground positions on synthetic people seen through a known camera."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.calibration.camera_model.camera import look_at
from backend.vision.ground_positions.contact import ContactSettings, frame_position, mask_contact
from backend.vision.ground_positions.pose import (
    INPUT_H,
    INPUT_W,
    crop_geometry,
    crop_matrix,
    decode_heatmaps,
    heatmap_to_source,
)
from backend.vision.ground_positions.projection import GroundProjector
from backend.vision.ground_positions.skeleton import FLAT_HEIGHT_M, FLIP_INDEX, INDEX, KEYPOINTS
from backend.vision.ground_positions.temporal import TemporalSettings, fill_gaps
from backend.vision.ground_positions.track import TrackInput, locate_track, to_models

W, H = 1920, 1080
GRAVITY = 9.81


def broadcast_camera():
    """A main camera on the far side of the pitch: 14 m beyond the bottom
    touchline, 12 m up, looking at the centre spot."""
    return look_at(np.array([52.5, 12.0, 82.0]), np.array([52.5, 0.0, 34.0]), 2400.0, W, H)


def person_points(cam, ground: np.ndarray, lift: dict[str, float] | None = None, forward=(1.0, 0.0),
                  hips_height: float = 0.89) -> tuple[np.ndarray, np.ndarray]:
    """Keypoints ``(K, 3)`` and box of a person standing over ``ground``
    (pitch x, z), feet 0.2 m apart across ``forward``; ``lift`` raises a
    foot (m)."""
    lift = lift or {}
    f = np.array([forward[0], 0.0, forward[1]])
    side = np.cross(f, [0.0, 1.0, 0.0])
    points = np.zeros((len(KEYPOINTS), 3))
    centre = np.array([ground[0], 0.0, ground[1]])
    world = {}
    for s, sign, names in (("left", -1, ("L_Ankle", "l_ankle", "l_mankle", "l_calc", "l_5meta", "l_toe",
                                          "l_big_toe")),
                           ("right", 1, ("R_Ankle", "r_ankle", "r_mankle", "r_calc", "r_5meta", "r_toe",
                                         "r_big_toe"))):
        foot = centre + sign * 0.1 * side + np.array([0.0, lift.get(s, 0.0), 0.0])
        for n in names:
            key = n.split("_", 1)[1].lower()
            # Placed so that the ankle points and the sole points each
            # average to the foot's centre on the pitch.
            along = {"calc": -0.05, "5meta": 0.01, "toe": 0.02, "big_toe": 0.02}.get(key, 0.0)
            world[n] = foot + along * f + np.array([0.0, FLAT_HEIGHT_M[n], 0.0])
    # The body rises with the lower foot (a jump), not with one lifted foot.
    body = hips_height + min(lift.get("left", 0.0), lift.get("right", 0.0))
    world["L_Hip"] = centre - 0.12 * side + np.array([0.0, body, 0.0])
    world["R_Hip"] = centre + 0.12 * side + np.array([0.0, body, 0.0])
    world["Nose"] = centre + np.array([0.0, 1.7, 0.0])
    for n, p in world.items():
        uv = cam.project(p[None])[0][0]
        points[INDEX[n]] = (uv[0], uv[1], 0.9)
    seen = points[points[:, 2] > 0, :2]
    top = cam.project((centre + [0.0, 1.85, 0.0])[None])[0][0]
    box = np.array([seen[:, 0].min() - 4, top[1], seen[:, 0].max() + 4, seen[:, 1].max() + 2])
    return points, box


def test_skeleton_flip_pairs():
    assert KEYPOINTS[FLIP_INDEX[INDEX["L_Ankle"]]] == "R_Ankle"
    assert KEYPOINTS[FLIP_INDEX[INDEX["l_calc"]]] == "r_calc"
    assert KEYPOINTS[FLIP_INDEX[INDEX["lshoulder"]]] == "rshoulder"
    assert KEYPOINTS[FLIP_INDEX[INDEX["sternum"]]] == "sternum"
    assert sorted(FLIP_INDEX) == list(range(len(KEYPOINTS)))


def test_crop_round_trip():
    box = np.array([100.0, 200.0, 140.0, 300.0])
    g = crop_geometry(box, 1.25)
    m = crop_matrix(g)
    # The source point mapping to the last heatmap cell maps back to it.
    corner = np.array([[47.0, 63.0]])
    src = heatmap_to_source(corner, g, 48, 64)[0]
    crop = m @ np.array([src[0], src[1], 1.0])
    assert crop == pytest.approx([INPUT_W - 1, INPUT_H - 1], abs=1e-3)


def test_dark_finds_subcell_peak():
    yy, xx = np.mgrid[0:64, 0:48]
    hm = np.exp(-((xx - 20.3) ** 2 + (yy - 31.7) ** 2) / (2 * 2.0 ** 2)).astype(np.float32)
    xy, score = decode_heatmaps(hm[None, None], 11)
    assert xy[0, 0] == pytest.approx([20.3, 31.7], abs=0.1)
    assert score[0, 0] == pytest.approx(1.0, abs=0.05)


def test_standing_person_through_camera_and_homography():
    cam = broadcast_camera()
    ground = np.array([60.0, 30.0])
    points, box = person_points(cam, ground)
    with_camera = frame_position("det_000", points, box, GroundProjector.of_camera(cam))
    assert with_camera.method == "feet" and with_camera.feet_count == 2 and with_camera.confidence == "high"
    assert np.array(with_camera.pitch_m) == pytest.approx(ground, abs=0.01)
    homography = GroundProjector.of_homography(cam.ground_homography(), 0.0, W, H)
    alone = frame_position("det_000", points, box, homography)
    assert np.array(alone.pitch_m) == pytest.approx(ground, abs=0.1)
    # The box's bottom is below the feet in the image, so nearer the camera.
    box_only = frame_position("det_000", None, box, GroundProjector.of_camera(cam))
    assert box_only.method == "box" and box_only.confidence == "low"
    assert box_only.uncertainty_m > with_camera.uncertainty_m


def test_hidden_feet_fall_back_to_the_surest_of_hips_and_mask():
    cam = broadcast_camera()
    proj = GroundProjector.of_camera(cam)
    ground = np.array([40.0, 20.0])
    points, box = person_points(cam, ground)
    hidden = points.copy()
    for n in ("L_Ankle", "R_Ankle", "l_ankle", "r_ankle", "l_mankle", "r_mankle", "l_calc", "r_calc", "l_5meta",
              "r_5meta", "l_toe", "r_toe", "l_big_toe", "r_big_toe"):
        hidden[INDEX[n], 2] = 0.1
    hips = frame_position("p", hidden, box, proj)
    assert hips.method == "hips" and hips.feet_count == 0
    assert np.array(hips.pitch_m) == pytest.approx(ground, abs=0.05)
    mask = np.zeros((H, W), bool)
    x0, y0, x1, y1 = box.astype(int)
    mask[y0:y1 - 2, x0 + 3:x1 - 3] = True
    # Both available: the one predicted surer (for this size, the hips).
    both = frame_position("p", hidden, box, proj, mask=mask)
    assert both.method == "hips"
    no_hips = hidden.copy()
    no_hips[[INDEX["L_Hip"], INDEX["R_Hip"]], 2] = 0.1
    found = frame_position("p", no_hips, box, proj, mask=mask)
    assert found.method == "mask" and found.confidence == "medium"
    assert found.uncertainty_m > both.uncertainty_m
    assert mask_contact(mask, box) is not None


def _track(cam, grounds, lifts, times, hide=()):
    proj = GroundProjector.of_camera(cam)
    out = []
    for i, (g, lift, t) in enumerate(zip(grounds, lifts, times)):
        points, box = person_points(cam, g, lift)
        if i in hide:
            points[:, 2] = 0.0
        out.append(TrackInput(track_id=1, frame_index=i, time_s=float(t), box=box, points=points, projector=proj,
                              key=f"o{i}"))
    return out


def test_lifted_foot_is_found_along_the_track():
    cam = broadcast_camera()
    times = np.arange(25) / 25
    grounds = [np.array([50.0 + 2.0 * t, 25.0]) for t in times]
    lifts = [{"right": 0.3} if i == 12 else {} for i in range(25)]
    r = locate_track(_track(cam, grounds, lifts, times))
    feet = {f.side: f for f in r.foot_positions[12]}
    assert feet["right"].planted is False
    assert feet["right"].height_m == pytest.approx(0.3, abs=0.05)
    assert feet["left"].planted is True
    assert r.pitch[12] == pytest.approx(grounds[12], abs=0.05)
    assert not r.airborne.any()


def test_a_jump_is_found_and_its_ground_projection_kept_apart():
    cam = broadcast_camera()
    fps = 25
    times = np.arange(50) / fps
    t0, t1 = 0.8, 1.44  # take-off and landing: a 0.5 m header jump
    grounds = [np.array([45.0 + 3.0 * t, 40.0 - 1.0 * t]) for t in times]
    lifts = []
    for t in times:
        h = GRAVITY / 2 * (t - t0) * (t1 - t) if t0 < t < t1 else 0.0
        lifts.append({"left": h, "right": h})
    r = locate_track(_track(cam, grounds, lifts, times))
    assert len(r.spans) == 1
    i0, i1 = r.spans[0]
    assert times[i0] == pytest.approx(t0, abs=0.13) and times[i1] == pytest.approx(t1, abs=0.13)
    peak = GRAVITY * (t1 - t0) ** 2 / 8
    assert np.nanmax(r.low[i0:i1 + 1]) == pytest.approx(peak, abs=0.06)
    for i in range(i0, i1 + 1):
        assert r.method[i] == "temporal" and r.airborne[i]
        assert r.pitch[i] == pytest.approx(grounds[i], abs=0.15)
        for foot in r.foot_positions[i]:
            assert foot.planted is False
            assert foot.world_m[1] == pytest.approx(lifts[i][foot.side], abs=0.06)
    # Taking the feet as on the ground would have put the player far off.
    mid = (i0 + i1) // 2
    naive = np.mean([f.pitch for f in r.feet[mid]], axis=0)
    assert np.linalg.norm(naive - grounds[mid]) > 0.5
    positions, jumps = to_models({1: r})
    assert len(jumps) == 1 and jumps[0].peak_height_m == pytest.approx(peak, abs=0.06)
    assert sum(p.position.airborne for p in positions) == i1 - i0 + 1


def test_hidden_feet_are_filled_along_the_track():
    cam = broadcast_camera()
    times = np.arange(40) / 25
    grounds = [np.array([30.0 + 4.0 * t, 50.0]) for t in times]
    hide = set(range(15, 25))
    r = locate_track(_track(cam, grounds, [{}] * 40, times, hide))
    for i in hide:
        assert r.method[i] == "temporal"
        assert r.pitch[i] == pytest.approx(grounds[i], abs=0.05)


def test_fill_gaps_interpolates_and_extrapolates():
    times = np.arange(10, dtype=float) * 0.1
    pts = np.column_stack([times * 2, np.zeros(10)])
    pts[[4, 5, 9]] = np.nan
    var = np.full(10, 0.01)
    out, v, kind = fill_gaps(times, pts, var, TemporalSettings())
    assert kind.tolist() == [0, 0, 0, 0, 1, 1, 0, 0, 0, 2]
    assert out[4] == pytest.approx([0.8, 0.0]) and out[9] == pytest.approx([1.8, 0.0], abs=0.02)
    assert v[4] > 0.01 / 2


def test_contact_settings_variants():
    cam = broadcast_camera()
    points, box = person_points(cam, np.array([52.0, 30.0]))
    proj = GroundProjector.of_camera(cam)
    for variant in ("ankles", "sole", "all"):
        p = frame_position("x", points, box, proj, settings=ContactSettings(foot_points=variant))
        assert np.array(p.pitch_m) == pytest.approx([52.0, 30.0], abs=0.03)


def test_track_positions_through_a_camera_track():
    """The API's track path: each frame's camera from the camera track, the
    keypoints saved by the tracking job, and a jump found and reported."""
    from types import SimpleNamespace

    from backend.api.ground_positions import track_positions
    from backend.vision.calibration.camera_tracking.models import CameraTrack, TrackedFrame
    from backend.vision.detection.models import BoundingBox
    from backend.vision.ground_positions.models import PoseModelInfo

    cam = broadcast_camera()
    fps, t0, t1 = 25, 0.8, 1.44
    times = np.arange(50) / fps
    frames, observations, poses = [], [], []
    for i, t in enumerate(times):
        frames.append(TrackedFrame(index=100 + i, pts=100 + i, time_s=float(t), source="keyframe",
                                   focal_px=cam.focal_px, fov_deg=cam.fov_deg,
                                   rotation_world_to_camera=cam.rotation.tolist(), lens_k=0.0, pan_deg=0.0,
                                   tilt_deg=0.0, roll_deg=0.0))
        h = GRAVITY / 2 * (t - t0) * (t1 - t) if t0 < t < t1 else 0.0
        points, box = person_points(cam, np.array([45.0 + 3.0 * t, 40.0]), {"left": h, "right": h})
        det = SimpleNamespace(id=f"det_{i:03d}", put_back=None, box=BoundingBox(x_min=box[0], y_min=box[1], x_max=box[2],
                                                                 y_max=box[3]))
        observations.append(SimpleNamespace(track_id=7, frame_index=100 + i, time_s=float(t), detection=det))
        poses.append(SimpleNamespace(track_id=7, frame_index=100 + i, points=points.tolist()))
    camera = CameraTrack(status="ok", image_width=W, image_height=H, window=(100, 149),
                         position_m=tuple(cam.centre.tolist()), frames=frames)
    tracks = SimpleNamespace(result=SimpleNamespace(width=W, height=H, observations=observations,
                                                    frames=[SimpleNamespace(frame_index=f.index) for f in frames]))
    info = PoseModelInfo(architecture="synthetic", weights="none", trained_on="none", input_size=(256, 192),
                         device="cpu", half_precision=False, flip_test=False, keypoints=list(KEYPOINTS))
    result = track_positions(tracks, SimpleNamespace(poses=poses, pose_model=info), camera)
    assert result.calibrated_frames == 50 and len(result.positions) == 50
    assert len(result.airborne) == 1 and result.airborne[0].track_id == 7
    jump = result.airborne[0]
    assert jump.duration_s == pytest.approx(t1 - t0, abs=0.13)
    up = [p for p in result.positions if p.position.airborne]
    assert up and all(p.position.method == "temporal" for p in up)
    # Each foot is placed at the body's depth; these feet are 0.2 m apart
    # along the view, so each is off by a few cm, the two in opposite ways.
    for p in up:
        t = times[p.frame_index - 100]
        truth = GRAVITY / 2 * (t - t0) * (t1 - t)
        feet = p.position.feet
        assert all(f.planted is False for f in feet)
        assert np.mean([f.world_m[1] for f in feet]) == pytest.approx(truth, abs=0.03)


# --- the pose network behind the keypoints -------------------------------------------


def test_the_network_is_chosen_by_name_environment_or_default(monkeypatch) -> None:
    from backend.vision.ground_positions.networks import DEFAULT_NETWORK, SWITCH, pose_network

    monkeypatch.delenv(SWITCH, raising=False)
    assert pose_network().name == DEFAULT_NETWORK
    for name in ("synthpose-b", "rtmpose-l-halpe26"):
        monkeypatch.setenv(SWITCH, name)
        assert pose_network().name == name
    assert pose_network("synthpose-b").name == "synthpose-b"
    with pytest.raises(ValueError, match="Unknown pose network"):
        pose_network("no-such-network")


def test_a_record_is_read_with_the_settings_of_the_network_that_made_it(monkeypatch) -> None:
    from backend.vision.ground_positions.contact import DEFAULT_CONTACT
    from backend.vision.ground_positions.models import PoseModelInfo
    from backend.vision.ground_positions.networks import NETWORKS, SWITCH, contact_for, temporal_for
    from backend.vision.ground_positions.temporal import DEFAULT_TEMPORAL

    def info(architecture: str) -> PoseModelInfo:
        return PoseModelInfo(architecture=architecture, weights="", trained_on="", input_size=(256, 192),
                             device="cpu", half_precision=False, flip_test=False, keypoints=list(KEYPOINTS))

    for used in NETWORKS:
        monkeypatch.setenv(SWITCH, used)  # whichever is in use now
        for network in NETWORKS.values():
            assert contact_for(info(network.architecture)) is network.contact
            assert temporal_for(info(network.architecture)) is network.temporal
        assert contact_for(info("another")) is DEFAULT_CONTACT
        assert temporal_for(info("another")) is DEFAULT_TEMPORAL


def test_rtmpose_keypoints_in_synthposes_layout_give_the_landmarks_back() -> None:
    from backend.vision.pose.landmarks import INDEX as LANDMARK, in_synthpose_layout, to_landmarks

    landmarks = np.random.default_rng(0).uniform(1, 900, (3, 26, 3))
    landmarks[1, LANDMARK["left_heel"]] = (np.nan, np.nan, 0.0)
    slots = in_synthpose_layout(landmarks)
    assert slots.shape == (3, len(KEYPOINTS), 3) and np.isfinite(slots).all()
    back, _ = to_landmarks(slots, "synthpose52")
    for name in ("left_ankle", "right_heel", "left_big_toe", "right_small_toe", "left_hip", "nose"):
        assert np.allclose(back[0, LANDMARK[name]], landmarks[0, LANDMARK[name]])
    # A landmark the network did not give is left unseen, not made up.
    assert back[1, LANDMARK["left_heel"], 2] == 0
    assert slots[0, INDEX["l_mankle"], 2] == 0


def test_a_standing_person_is_placed_with_rtmposes_points_and_heights() -> None:
    from backend.vision.ground_positions.networks import NETWORKS, RTMPOSE, RTMPOSE_FLAT_HEIGHT_M

    cam = broadcast_camera()
    centre = np.array([60.0, 30.0])
    points = np.zeros((len(KEYPOINTS), 3))
    for side, dz in (("l", -0.1), ("r", 0.1)):
        for name in (f"{side.upper()}_Ankle", f"{side}_calc", f"{side}_big_toe", f"{side}_5meta"):
            world = np.array([centre[0], RTMPOSE_FLAT_HEIGHT_M[name], centre[1] + dz])
            points[INDEX[name]] = (*cam.project(world[None])[0][0], 0.45)
    box = np.array([900.0, 400.0, 940.0, 500.0])
    found = frame_position("a", points, box, GroundProjector.of_camera(cam), None, NETWORKS[RTMPOSE].contact)
    assert found.method == "feet" and found.feet_count == 2
    assert np.allclose(found.pitch_m, centre, atol=1e-3)
    # SynthPose's settings do not count points this unsure as seen.
    assert frame_position("a", points, box, GroundProjector.of_camera(cam)).method != "feet"


def test_a_stray_foot_point_is_dropped_and_the_rest_of_the_foot_kept() -> None:
    from backend.vision.ground_positions.networks import drop_stray_feet

    box = np.array([[900.0, 400.0, 940.0, 500.0]])
    points = np.zeros((1, len(KEYPOINTS), 3))
    for name, uv in {"L_Ankle": (915, 488), "l_calc": (912, 491), "l_big_toe": (920, 398), "l_5meta": (919, 494),
                     "R_Ankle": (930, 489), "r_big_toe": (936, 496)}.items():
        points[0, INDEX[name]] = (*uv, 0.5)
    points[0, INDEX["Nose"]] = (920, 410, 0.9)
    before = points.copy()
    out = drop_stray_feet(points, box)
    assert (points == before).all()  # the input is left alone
    assert out[0, INDEX["l_big_toe"], 2] == 0  # above the head
    kept = [i for n, i in INDEX.items() if n != "l_big_toe"]
    assert (out[0, kept] == before[0, kept]).all()
    # Two points far apart: the surer one stays.
    pair = np.zeros((1, len(KEYPOINTS), 3))
    pair[0, INDEX["L_Ankle"]] = (915, 488, 0.8)
    pair[0, INDEX["l_big_toe"]] = (920, 398, 0.5)
    out = drop_stray_feet(pair, box)
    assert out[0, INDEX["L_Ankle"], 2] == 0.8 and out[0, INDEX["l_big_toe"], 2] == 0
