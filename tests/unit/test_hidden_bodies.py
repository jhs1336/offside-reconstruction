"""Someone partly hidden behind another player: where they stand along their track, and
their body, from what is seen of them and from themselves in the clear. Stand-in bodies."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from backend.api import clear_frames as clear
from backend.api.ground_positions import track_positions
from backend.vision.calibration.camera_tracking.models import CameraTrack, TrackedFrame
from backend.vision.detection.models import BoundingBox
from backend.vision.ground_positions.models import GroundPosition, PoseModelInfo
from backend.vision.ground_positions.skeleton import KEYPOINTS
from backend.vision.pose.landmarks import INDEX
from backend.vision.reconstruction.hybrid import HybridSettings, fit
from backend.vision.reconstruction.hybrid import hidden as hidden_fit
from backend.vision.reconstruction.hybrid.body import FREE_DOFS
from backend.vision.reconstruction.hybrid.fit import Hidden
from backend.vision.reconstruction.hybrid.hidden import LEG_PARAMETERS, MOST, Known, _away
from backend.vision.reconstruction.mhr import MHR_INDEX, SUPPORT
from tests.unit.test_ground_positions import H, W, broadcast_camera, person_points
from tests.unit.test_hybrid_reconstruction import _scene, _target

HIDDEN = range(20, 28)


def box_of(b) -> BoundingBox:
    return BoundingBox(x_min=b[0], y_min=b[1], x_max=b[2], y_max=b[3])


def followed(put_back: bool):
    """Two players running together, one of them behind the other in ``HIDDEN``: there the
    network gives him the other's legs."""
    cam, frames, seen, poses, truth = broadcast_camera(), [], [], [], {}
    for i in range(50):
        frames.append(TrackedFrame(index=i, pts=i, time_s=i / 25, source="keyframe", focal_px=cam.focal_px, fov_deg=cam.fov_deg,
                                   rotation_world_to_camera=cam.rotation.tolist(), lens_k=0.0, pan_deg=0.0, tilt_deg=0.0, roll_deg=0.0))
        truth[i] = np.array([45.0 + 0.2 * i, 40.0])
        front, front_box = person_points(cam, truth[i] + (0.3, 1.2))
        behind, behind_box = person_points(cam, truth[i])
        if i in HIDDEN:
            for k, name in enumerate(KEYPOINTS):
                if any(part in name.lower() for part in ("ankle", "knee", "toe", "calc", "meta")):
                    behind[k] = front[k]
        back = "tracks" if put_back and i == 24 else None
        for track, points, b in ((1, front, front_box), (2, behind, behind_box)):
            seen.append(SimpleNamespace(track_id=track, frame_index=i, time_s=i / 25, pts=i, detection=SimpleNamespace(
                id=f"det_{track:03d}", box=box_of(b), class_name="player", put_back=back if track == 2 else None)))
            poses.append(SimpleNamespace(track_id=track, frame_index=i, points=points.tolist()))
    camera = CameraTrack(status="ok", image_width=W, image_height=H, window=(0, 49), position_m=tuple(cam.centre.tolist()), frames=frames)
    tracks = SimpleNamespace(result=SimpleNamespace(width=W, height=H, observations=seen, frames=[SimpleNamespace(frame_index=i) for i in range(50)]))
    info = PoseModelInfo(architecture="synthetic", weights="none", trained_on="none", input_size=(256, 192), device="cpu", half_precision=False,
                         flip_test=False, keypoints=list(KEYPOINTS))
    found = track_positions(tracks, SimpleNamespace(poses=poses, pose_model=info), camera)
    return {(p.track_id, p.frame_index): p.position for p in found.positions}, truth


def test_someone_behind_another_is_not_put_on_the_others_feet() -> None:
    as_anyone, truth = followed(put_back=False)
    now, _ = followed(put_back=True)

    def off(where, frames=HIDDEN) -> float:
        return max(float(np.linalg.norm(np.subtract(where[2, i].pitch_m, truth[i]))) for i in frames)

    assert off(as_anyone) > 0.6 and off(now) < 0.2
    assert {now[2, i].method for i in HIDDEN} == {"temporal"} and now[2, 24].uncertainty_m > now[2, 5].uncertainty_m
    # The other one is where they were.
    assert all(now[1, i].pitch_m == as_anyone[1, i].pitch_m for i in range(50))


# --- which frames show them ------------------------------------------------------------


def store_of(share_from: int = 24, status: str = "ok"):
    """One person alone but for the frames ``share_from`` to 40, when another stands in front."""
    cam, seen, ground = broadcast_camera(), [], []
    for i in range(60):
        ours = BoundingBox(x_min=100 + i, y_min=100, x_max=140 + i, y_max=200)
        other = BoundingBox(x_min=105 + i, y_min=110, x_max=145 + i, y_max=210) if share_from <= i <= 40 else BoundingBox(x_min=600, y_min=100, x_max=640, y_max=200)
        for track, b in ((1, other), (2, ours)):
            seen.append(SimpleNamespace(track_id=track, frame_index=i, pts=10 * i, detection=SimpleNamespace(id=f"det_{track:03d}", box=b)))
        ground.append(SimpleNamespace(track_id=2, frame_index=i, position=GroundPosition(
            id="d", method="hips" if i == 22 else "feet", image=(0, 0), pitch_m=(50, 30), covariance_m2=((0.01, 0), (0, 0.01)), uncertainty_m=0.1, confidence="high",
            feet_count=1 if i == 21 else 2, airborne=i == 20)))
    frames = [TrackedFrame(index=i, pts=i, time_s=i / 25, source="keyframe", focal_px=cam.focal_px, fov_deg=cam.fov_deg, rotation_world_to_camera=cam.rotation.tolist(),
                           lens_k=0.0, pan_deg=0.0, tilt_deg=0.0, roll_deg=0.0) for i in range(60)]
    track = CameraTrack(status=status, image_width=W, image_height=H, window=(0, 59), position_m=tuple(cam.centre.tolist()), frames=frames, repeated_frames=[19])
    return SimpleNamespace(
        get_player_tracks=lambda _: SimpleNamespace(created_at=1, incident_frame_index=30, result=SimpleNamespace(width=W, height=H, observations=seen)),
        get_camera_track=lambda _: SimpleNamespace(created_at=2, track=track),
        get_track_positions=lambda _: SimpleNamespace(tracks_created_at=1, camera_track_created_at=2, result=SimpleNamespace(positions=ground)))


def test_the_nearest_frames_in_which_they_are_in_the_clear() -> None:
    chosen = [m.frame_index for m in clear.clear_moments(store_of(), "inc", {"det_020": 2})["det_020"]]
    # Not in the air, on one foot, without feet, repeated or behind somebody; and apart from each other.
    assert chosen[0] == 23 and len(chosen) == MOST and all(abs(a - b) >= clear.APART for a in chosen for b in chosen if a != b)
    assert not set(chosen) & {19, 20, 21, 22, *range(24, 41)} and any(f > 40 for f in chosen)
    assert min(abs(m.frame_index - 30) for m in clear.clear_moments(store_of(), "inc", {"det_020": 2}, skip=12)["det_020"]) > 12
    # Hidden all along, or without a camera: there are none.
    assert clear.clear_moments(store_of(share_from=0), "inc", {"det_020": 2}) .get("det_020", [])[0].frame_index == 41
    assert clear.clear_moments(store_of(status="failed"), "inc", {"det_020": 2}) == {}


def test_what_is_known_of_someone_is_kept() -> None:
    known = Known(frames=(3, 9), stature_m=1.66, stature_sigma_m=0.05, shape=(0.1,), scale=(0.2, 0.3))
    assert set(LEG_PARAMETERS) <= set(FREE_DOFS)
    assert clear.unpack_known(clear.pack_known(known)) == known


# --- the fit ---------------------------------------------------------------------------


def seen_above(target, *names: str):
    """Only these landmarks are seen of them."""
    lm = target.landmarks.copy()
    lm[[i for n, i in INDEX.items() if n not in names], 2] = 0.0
    return replace(target, landmarks=lm)


UPPER = ("nose", "neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow")


def test_someone_hidden_has_their_own_height_not_an_average_players() -> None:
    camera, truth, est, v_cam, t = _scene(size=0.9)
    target, _ = _target(camera, truth * [1, 0.92, 1], est, v_cam, t)  # shorter than the class: 1.66 m
    target = seen_above(replace(target, ground=None), *UPPER)
    usual = fit(lambda _: est, camera, [target], HybridSettings(uncertainty=False)).people[0]
    own = fit(lambda _: est, camera, [replace(target, hidden=Hidden(stature=(1.66, 0.03)))], HybridSettings(uncertainty=False)).people[0]
    assert abs(own.stature_m - 1.66) < 0.03 < abs(usual.stature_m - 1.66)


def test_hidden_legs_go_where_they_can_be_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hidden_fit, "SLACK_PX", 0.0)  # they are 36 px tall here
    camera, truth, est, v_cam, t = _scene(truth_pose=(0.5, -0.3), est_pose=(-0.4, 0.6), size=0.95)
    target, _ = _target(camera, truth, est, v_cam, t)
    pixels = camera.project(truth)[0]
    target = seen_above(replace(target, box=(*pixels.min(0), *pixels.max(0))), *UPPER, "left_hip", "right_hip")
    legs = [MHR_INDEX[f"{side}_{name}"] for side in ("left", "right") for name in ("knee", "ankle", "heel", "big_toe")]
    # Whoever is in front covers just where the legs really are.
    cover = np.zeros((camera.height, camera.width), bool)
    for x, y in pixels[legs]:
        cover[int(y) - 1:int(y) + 2, int(x) - 1:int(x) + 2] = True
    away, corner = _away(cover, target.box)
    settings = HybridSettings(uncertainty=False, hidden_sigma=0.01, min_pixel_sigma=0.5, loose_sigma_rad=1.0)

    def outside(hidden) -> float:
        """How far (px) the fitted legs are from it, on average."""
        f = fit(lambda _: est, camera, [replace(target, hidden=hidden)], settings).people[0]
        at = np.round(camera.project(f.keypoints[legs])[0]).astype(int) - corner
        return float(away[at[:, 1], at[:, 0]].mean())

    assert outside(None) > 1.0 and outside(Hidden(loose=(0, 1), away=away, corner=corner)) < 0.3 * outside(None)


def test_someone_hidden_stays_where_their_track_has_them() -> None:
    camera, truth, est, v_cam, t = _scene(size=0.9)
    target, _ = _target(camera, truth, est, v_cam, t)
    ray = np.array([50.0, 30.0]) - camera.centre[[0, 2]]
    place = np.array([50.0, 30.0]) + 2.5 * ray / np.linalg.norm(ray)  # 2.5 m further off than they look, by their size
    target = seen_above(replace(target, ground=replace(target.ground, pitch_m=tuple(place), covariance_m2=((0.02, 0.0), (0.0, 0.02)))), *UPPER)

    def off(hidden) -> float:
        k = fit(lambda _: est, camera, [replace(target, hidden=hidden)], HybridSettings(uncertainty=False)).people[0].keypoints
        return float(np.linalg.norm(k[list(SUPPORT)][:, [0, 2]].mean(0) - place))

    # For anyone else so far a place is taken for a wrong one. Theirs is all there is to say how far away they are.
    assert off(None) > 1.5 and off(Hidden()) < 1.0


def test_nobody_else_is_fitted_any_differently() -> None:
    scenes = [_scene(truth_pose=(0.3, 0.0)), _scene(size=1.05, at=(60.0, 20.0))]
    alone, _ = _target(*scenes[0])
    settings = HybridSettings(uncertainty=False)
    before = fit(lambda _: scenes[0][2], scenes[0][0], [alone], settings).people[0]
    again = fit(lambda _: scenes[0][2], scenes[0][0], [replace(alone, hidden=None)], replace(settings, loose_sigma_rad=9.0, hidden_sigma=9.0, hidden_position_scale=99.0)).people[0]
    assert before.stature_m == pytest.approx(again.stature_m) and np.allclose(before.vertices, again.vertices)
