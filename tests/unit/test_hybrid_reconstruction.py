"""Body reconstruction, approach C (hybrid), without the real model: a
stand-in articulated body (two legs that swing) is estimated at the wrong
depth, size, leg pose or lean, and the fit must bring it back to what the
frame and the pitch show, keeping what they do not show."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from backend.vision.calibration.camera_model.camera import look_at
from backend.vision.pose.landmarks import INDEX, LANDMARKS
from backend.vision.reconstruction.appearance import PersonInput
from backend.vision.reconstruction.geometric.problem import GroundEvidence
from backend.vision.reconstruction.glb import read_glb, write_glb
from backend.vision.reconstruction.hybrid import FitTarget, HybridSettings, Start, fit, reconstruct
from backend.vision.reconstruction.hybrid.fit import foot_masks, rotation_matrix
from backend.vision.reconstruction.mhr import MHR70, MHR_INDEX, SUPPORT, to_canonical
from backend.vision.reconstruction.models import BodyModelInfo, FrameHybrid
from backend.vision.reconstruction.placement import CameraFrameBody, GroundAnchor, place
from backend.vision.reconstruction.sam3d import BodyEstimate

W, H = 1280, 720
STATURE = 1.8


def _camera():
    # A main broadcast camera: 20 m up, 35 m back from the near touchline.
    return look_at([52.5, 20.0, 103.0], [52.5, 0.0, 34.0], 1400.0, W, H)


# --- a stand-in body --------------------------------------------------------

#: Body-local keypoints of a 1.8 m person standing (x to their left, y up, z forward).
_LOCAL = {
    "nose": (0.0, 1.66, 0.10), "left_eye": (0.03, 1.70, 0.08), "right_eye": (-0.03, 1.70, 0.08),
    "left_ear": (0.08, 1.68, 0.0), "right_ear": (-0.08, 1.68, 0.0), "neck": (0.0, 1.50, 0.0),
    "left_shoulder": (0.20, 1.45, 0.0), "right_shoulder": (-0.20, 1.45, 0.0),
    "left_elbow": (0.25, 1.15, -0.03), "right_elbow": (-0.25, 1.15, -0.03),
    "left_wrist": (0.26, 0.88, 0.05), "right_wrist": (-0.26, 0.88, 0.05),
    "left_hip": (0.10, 0.95, 0.0), "right_hip": (-0.10, 0.95, 0.0),
    "left_knee": (0.11, 0.52, 0.02), "right_knee": (-0.11, 0.52, 0.02),
    "left_ankle": (0.11, 0.08, -0.02), "right_ankle": (-0.11, 0.08, -0.02),
    "left_heel": (0.11, 0.03, -0.07), "right_heel": (-0.11, 0.03, -0.07),
    "left_big_toe": (0.09, 0.02, 0.16), "right_big_toe": (-0.09, 0.02, 0.16),
    "left_small_toe": (0.14, 0.02, 0.13), "right_small_toe": (-0.14, 0.02, 0.13),
}
_LEG = {"left": ("left_knee", "left_ankle", "left_heel", "left_big_toe", "left_small_toe"),
        "right": ("right_knee", "right_ankle", "right_heel", "right_big_toe", "right_small_toe")}


def _template() -> tuple[np.ndarray, np.ndarray, dict[str, list[int]]]:
    """70 keypoints (hands at the wrists) and the vertices: the keypoints,
    two sole points per foot and the top of the head. Which vertices each
    leg moves."""
    kp = np.zeros((70, 3))
    for name in MHR70:
        side = "left" if name.startswith("left") else "right"
        kp[MHR70.index(name)] = _LOCAL.get(name, _LOCAL[f"{side}_wrist"] if "_" in name else _LOCAL["neck"])
    soles = [(0.11, 0.0, -0.08), (0.10, 0.0, 0.17), (-0.11, 0.0, -0.08), (-0.10, 0.0, 0.17)]
    verts = np.vstack([kp, soles, [(0.0, STATURE, 0.0)]])
    legs = {side: [MHR_INDEX[n] for n in names] + ([70, 71] if side == "left" else [72, 73])
            for side, names in _LEG.items()}
    return kp, verts, legs


class Toy:
    """N bodies (``PosableBodies``): each leg swings about its hip's
    left-right axis by one free parameter. ``orient`` takes body-local
    points to camera axes (the model's estimate of the body's turn) and
    ``size`` is the model's idea of the person's size."""

    def __init__(self, orient: np.ndarray, size: np.ndarray, pose0: np.ndarray) -> None:
        kp, verts, legs = _template()
        self.device = torch.device("cpu")
        self.count, self.dofs = len(orient), 2
        self.verts = torch.as_tensor(verts, dtype=torch.float32)
        self.legs = legs
        self.orient = torch.as_tensor(np.asarray(orient), dtype=torch.float32)
        self.size = torch.as_tensor(np.asarray(size), dtype=torch.float32)
        self.pose0 = torch.as_tensor(np.asarray(pose0), dtype=torch.float32)

    def local(self, delta: torch.Tensor) -> torch.Tensor:
        pose = self.pose0 + delta
        out = self.verts.expand(len(delta), -1, -1).clone()
        for d, side in enumerate(("left", "right")):
            hip = self.verts[MHR_INDEX[f"{side}_hip"]]
            a = pose[:, d]
            c, s = torch.cos(a), torch.sin(a)
            # Rotation about x: forward swing raises the foot forwards.
            zero, one = torch.zeros_like(a), torch.ones_like(a)
            R = torch.stack([one, zero, zero, zero, c, -s, zero, s, c], -1).reshape(-1, 3, 3)
            idx = self.legs[side]
            out[:, idx] = hip + (out[:, idx] - hip) @ R.transpose(1, 2)
        return out * self.size[:, None, None]

    def __call__(self, delta):
        v = self.local(delta) @ self.orient.transpose(1, 2)
        return v, v[:, :70]

    def params(self, delta):
        return [{"legs": [float(a) for a in (self.pose0[i].numpy() + d)]} for i, d in enumerate(delta)]


def _yaw(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def _tilt_towards(camera, at: np.ndarray, deg: float) -> np.ndarray:
    """A rotation leaning the body's up axis towards the camera by ``deg``."""
    towards = camera.centre - at
    towards[1] = 0
    towards /= np.linalg.norm(towards)
    axis = np.cross([0.0, 1.0, 0.0], towards)
    axis /= np.linalg.norm(axis)
    return rotation_matrix(torch.as_tensor(axis[None] * math.radians(deg))).numpy()[0]


def _scene(truth_pose=(0.0, 0.0), est_pose=(0.0, 0.0), size=0.9, tilt=0.0, at=(50.0, 30.0), yaw=20.0):
    """The truth (world vertices) and the model's estimate of it: right
    rays, the wrong depth (``size``), and possibly the wrong leg pose and a
    lean towards the camera."""
    camera = _camera()
    pos = np.array([at[0], 0.0, at[1]])
    Rb = _yaw(yaw)
    truth_body = Toy(np.eye(3)[None], np.ones(1), np.array([truth_pose]))
    local = truth_body.local(torch.zeros((1, 2))).numpy()[0]
    truth = pos + local @ Rb.T
    truth = truth - [0, truth[:, 1].min(), 0]  # standing on the pitch
    # The model's estimate: body-local to camera axes, scaled by ``size`` about the camera.
    Rt = _tilt_towards(camera, pos, tilt) if tilt else np.eye(3)
    orient = camera.rotation @ Rt @ Rb
    est = Toy(orient[None], np.array([size]), np.array([est_pose]))
    v_cam = est(torch.zeros((1, 2)))[0].numpy()[0]
    # Its translation puts its hips on the truth's hips' ray, at ``size`` times the distance.
    hips_w = (truth[MHR_INDEX["left_hip"]] + truth[MHR_INDEX["right_hip"]]) / 2
    hips_c = (v_cam[MHR_INDEX["left_hip"]] + v_cam[MHR_INDEX["right_hip"]]) / 2
    t = size * camera.to_camera(hips_w[None])[0] - hips_c
    return camera, truth, est, v_cam, t


def _target(camera, truth, est, v_cam, t, landmarks=True, ground=True, class_name="player"):
    body = CameraFrameBody(v_cam + t, v_cam[:70] + t, float(est.size[0]) * STATURE)
    placed = place(camera, body, "contact")
    lm = None
    if landmarks:
        pix = to_canonical(camera.project(truth[:70])[0])
        lm = np.column_stack([pix, np.where(np.isfinite(pix[:, 0]), 1.0, 0.0)])
    g = None
    if ground:
        support = truth[list(SUPPORT)][:, [0, 2]].mean(axis=0)
        g = GroundEvidence(tuple(support), ((0.01, 0.0), (0.0, 0.01)), "feet")
    start = Start(translation=t, scale=placed.scale, shift=np.zeros(3), rest_height_m=float(est.size[0]) * STATURE)
    return FitTarget("p1", class_name, (600.0, 300.0, 640.0, 400.0), lm, g, start), placed


def _pixels(camera, kp):
    return to_canonical(camera.project(kp)[0])


# --- pieces -------------------------------------------------------------------

def test_rotation_matrix_is_rodrigues_and_smooth_at_zero():
    from scipy.spatial.transform import Rotation

    w = np.array([[0.3, -0.2, 0.5], [0.0, 0.0, 0.0], [1e-7, 0.0, 0.0]])
    R = rotation_matrix(torch.as_tensor(w, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(R, Rotation.from_rotvec(w).as_matrix(), atol=1e-9)
    x = torch.zeros((1, 3), dtype=torch.float64, requires_grad=True)
    rotation_matrix(x)[0, 0, 1].backward()
    assert torch.isfinite(x.grad).all()


def test_foot_masks_split_the_feet():
    kp, verts, legs = _template()
    masks = foot_masks(verts, kp, 0.12)
    assert masks[0, 70] and masks[0, 71] and masks[1, 72] and masks[1, 73]
    assert not (masks[0] & masks[1]).any() and not masks[:, MHR_INDEX["nose"]].any()


# --- the fit ------------------------------------------------------------------

def test_the_right_estimate_stays_where_it_is():
    camera, truth, est, v_cam, t = _scene(size=0.9)
    target, placed = _target(camera, truth, est, v_cam, t)
    f = fit(lambda rows: est, camera, [target], HybridSettings(uncertainty=False)).people[0]
    # A's contact placement already recovers it (size from the image); the fit keeps it.
    np.testing.assert_allclose(f.start_vertices, truth, atol=1e-4)
    # Within what the stature prior (1.81 m, against 1.80) pulls it.
    np.testing.assert_allclose(f.vertices, truth, atol=0.03)
    assert f.stature_m == pytest.approx(STATURE, abs=0.015)
    assert sum(f.energies.values()) <= sum(f.start_energies.values()) + 1e-6


def test_the_fit_bends_the_legs_onto_the_landmarks():
    camera, truth, est, v_cam, t = _scene(truth_pose=(0.35, -0.2), est_pose=(0.0, 0.0), size=0.95)
    target, placed = _target(camera, truth, est, v_cam, t)
    legs = [INDEX[n] for side in _LEG.values() for n in side]
    start_px = np.linalg.norm(_pixels(camera, placed.keypoints) - _pixels(camera, truth[:70]), axis=1)[legs].max()
    f = fit(lambda rows: est, camera, [target], HybridSettings(pose_sigma_rad=1.0, uncertainty=False)).people[0]
    err = np.linalg.norm(_pixels(camera, f.keypoints) - _pixels(camera, truth[:70]), axis=1)
    assert err[legs].max() < 0.5 and start_px > 2
    np.testing.assert_allclose(f.delta, [0.35, -0.2], atol=0.05)
    support = f.keypoints[list(SUPPORT)][:, [0, 2]].mean(axis=0)
    np.testing.assert_allclose(support, truth[list(SUPPORT)][:, [0, 2]].mean(axis=0), atol=0.05)
    assert f.vertices[:, 1].min() == pytest.approx(0.0, abs=0.02)


def test_a_tight_pose_prior_keeps_the_model_pose():
    camera, truth, est, v_cam, t = _scene(truth_pose=(0.35, -0.2), size=0.95)
    target, _ = _target(camera, truth, est, v_cam, t)
    f = fit(lambda rows: est, camera, [target], HybridSettings(pose_sigma_rad=0.005, uncertainty=False)).people[0]
    assert np.abs(f.delta).max() < 0.02


def test_a_lean_along_the_ray_is_taken_out_and_the_size_follows():
    """Leaning towards the camera barely changes the image: the upright
    prior decides, and the body is stood up where it stands."""
    camera, truth, est, v_cam, t = _scene(tilt=15.0, size=0.9)
    target, placed = _target(camera, truth, est, v_cam, t)
    f = fit(lambda rows: est, camera, [target], HybridSettings()).people[0]

    def trunk(kp):
        up = kp[MHR_INDEX["neck"]] - (kp[MHR_INDEX["left_hip"]] + kp[MHR_INDEX["right_hip"]]) / 2
        return math.degrees(math.acos(up[1] / np.linalg.norm(up)))

    assert trunk(f.start_keypoints) > 12 and trunk(f.keypoints) < 4
    assert abs(f.stature_m - STATURE) < abs(placed.stature_m - STATURE) + 0.01
    np.testing.assert_allclose(f.vertices, truth, atol=0.08)
    # The spreads: the size is pinned to a few centimetres, the place along the ray to a few tens.
    assert 0 < f.stature_sigma_m < 0.065 and 0 < f.depth_sigma_m < 0.5 and 0 < f.position_sigma_m < 0.5


def test_without_2d_the_body_keeps_its_image():
    camera, truth, est, v_cam, t = _scene(tilt=8.0)
    target, placed = _target(camera, truth, est, v_cam, t, landmarks=False)
    own = to_canonical(camera.project(placed.keypoints)[0])
    f = fit(lambda rows: est, camera, [target], HybridSettings(uncertainty=False), [own]).people[0]
    assert f.self_targets
    assert np.nanmedian(np.linalg.norm(_pixels(camera, f.keypoints) - own, axis=1)) < 1.5


def test_batches_and_people_are_independent():
    camera, truth, est, v_cam, t = _scene(truth_pose=(0.2, 0.0), size=0.95)
    target, _ = _target(camera, truth, est, v_cam, t)
    alone = fit(lambda rows: est, camera, [target], HybridSettings(uncertainty=False)).people[0]
    two = Toy(np.repeat(est.orient.numpy(), 2, 0), np.repeat(est.size.numpy(), 2), np.repeat(est.pose0.numpy(), 2, 0))
    both = fit(lambda rows: Toy(two.orient.numpy()[rows], two.size.numpy()[rows], two.pose0.numpy()[rows]),
               camera, [target, target], HybridSettings(uncertainty=False, batch_size=1))
    for f in both.people:
        np.testing.assert_allclose(f.keypoints, alone.keypoints, atol=0.02)


# --- one frame ----------------------------------------------------------------

class ToyEstimator:
    """Returns the scene's estimate for every request (``BodyEstimator``
    with ``posable``)."""

    def __init__(self, scenes):
        self.scenes = scenes
        self.faces = None

    def load(self):
        self.faces = np.array([[0, 1, 2], [70, 71, 74], [72, 73, 74], [1, 2, 74]])

    def info(self):
        return BodyModelInfo(name="toy", weights="none", licence="none", body_model="toy", device="cpu",
                             vertices=75, faces=4, uses_mask=False, max_clicks=0)

    def estimate(self, image, K, requests, settings, progress=None):
        out = []
        for (camera, truth, est, v_cam, t) in self.scenes[:len(requests)]:
            v = v_cam + t
            k2d = (K @ v[:70].T).T
            out.append(BodyEstimate(v, v[:70], k2d[:, :2] / k2d[:, 2:], float(est.size[0]) * STATURE, (),
                                    {"legs": [0.0, 0.0]}, translation=t))
        return out

    def posable(self, estimates):
        idx = [next(i for i, s in enumerate(self.scenes) if np.allclose(s[4], e.translation)) for e in estimates]
        ests = [self.scenes[i][2] for i in idx]
        return Toy(np.concatenate([e.orient.numpy() for e in ests]), np.concatenate([e.size.numpy() for e in ests]),
                   np.concatenate([e.pose0.numpy() for e in ests]))


def test_reconstruct_a_frame():
    scenes = [_scene(truth_pose=(0.3, 0.0), size=0.9, at=(50.0, 30.0)),
              _scene(tilt=10.0, size=1.1, at=(60.0, 20.0), yaw=-70.0)]
    camera = scenes[0][0]
    people, grounds = [], {}
    for k, (cam, truth, est, v_cam, t) in enumerate(scenes):
        pix = camera.project(truth[:70])[0]
        x0, y0 = pix.min(axis=0)
        x1, y1 = pix.max(axis=0)
        lm = to_canonical(pix)
        lm = np.column_stack([lm, np.where(np.isfinite(lm[:, 0]), 0.9, 0.0)])
        support = truth[list(SUPPORT)][:, [0, 2]].mean(axis=0)
        people.append(PersonInput(key=f"det_{k:03d}", class_name="player", box=(x0, y0, x1, y1), landmarks=lm,
                                  anchor=GroundAnchor(tuple(support)), anchor_method="feet"))
        grounds[f"det_{k:03d}"] = GroundEvidence(tuple(support), ((0.02, 0.0), (0.0, 0.02)), "feet")
    people.append(PersonInput(key="det_009", class_name="player", box=(10.0, 10.0, 15.0, 18.0)))
    image = np.zeros((H, W, 3), np.uint8)
    result = reconstruct(image, camera, people, ToyEstimator(scenes), grounds, HybridSettings(pose_sigma_rad=1.0))
    bodies = result.bodies
    assert bodies.approach == "hybrid" and [s.key for s in bodies.skipped] == ["det_009"]
    assert len(bodies.people) == 2 and bodies.evaluations > 0
    for p, (_, truth, *_rest) in zip(bodies.people, scenes):
        assert p.reprojection.median_px < 0.5
        assert p.start.reprojection_median_px > p.reprojection.median_px or p.start.reprojection_median_px < 0.5
        assert p.placement.lowest_m == pytest.approx(0.0, abs=0.02)
        assert p.placement.ground_offset_m < 0.05
        assert p.placement.stature_sigma_m is not None and p.placement.depth_sigma_m is not None
        assert p.energy <= p.start.energy + 1e-6
        assert len(p.keypoints_world) == len(LANDMARKS) and p.keypoints_world[INDEX["head_top"]] is None
        assert {"legs", "world_pivot", "world_scale", "world_rotation"} <= set(p.params)
    tilted = bodies.people[1]
    assert tilted.start.trunk_lean_deg > 8 and tilted.placement.trunk_lean_deg < 4
    assert tilted.correction.tilt_deg > 5 and abs(tilted.correction.facing_deg) < 5
    bent = bodies.people[0]
    assert bent.correction.pose_max_landmark in {n for n in LANDMARKS if n.startswith("left_")}
    assert bent.correction.pose_max_m > 0.1
    # Stored and served like the other approaches.
    FrameHybrid.model_validate_json(bodies.model_dump_json())
    _, meshes, faces = read_glb(write_glb(result.meshes, result.faces))
    assert set(meshes) == {"det_000", "det_001"} and faces.shape == (4, 3)


def test_the_fit_says_how_far_it_is_and_can_be_stopped():
    scenes = [_scene(truth_pose=(0.3, 0.0), size=0.9)]
    camera, truth, est, v_cam, t = scenes[0]
    target, _ = _target(camera, truth, est, v_cam, t)
    told = []
    plain = fit(lambda rows: est, camera, [target], HybridSettings()).people[0]
    watched = fit(lambda rows: est, camera, [target], HybridSettings(), progress=lambda done, total: told.append(done / total))
    assert told == sorted(told) and 0 < told[0] < 0.1 and told[-1] == 1.0
    np.testing.assert_allclose(watched.people[0].vertices, plain.vertices)

    class Stop(Exception):
        pass

    def stop(done, total):
        raise Stop

    with pytest.raises(Stop):
        fit(lambda rows: est, camera, [target], HybridSettings(), progress=stop)


def test_the_stored_similarity_rebuilds_the_mesh():
    scenes = [_scene(truth_pose=(0.3, 0.0), size=0.9)]
    camera, truth, est, v_cam, t = scenes[0]
    target, _ = _target(camera, truth, est, v_cam, t)
    f = fit(lambda rows: est, camera, [target], HybridSettings(uncertainty=False)).people[0]
    posed = est(torch.as_tensor(f.delta[None], dtype=torch.float32))[0].numpy()[0]
    rebuilt = f.pivot + f.world_scale * (posed - f.body_pivot) @ f.world_rotation.T
    np.testing.assert_allclose(rebuilt, f.vertices, atol=1e-3)


def test_definition_offsets_move_the_landmarks_vertically():
    from backend.vision.reconstruction.hybrid.offsets import apply, load, measure

    samples = {"left_hip": [-0.01] * 25, "neck": [0.02] * 5}
    measured = measure(samples)
    assert set(measured) == {"left_hip"} and measured["left_hip"] == {"dv": -0.01, "n": 25}
    offsets = np.zeros(len(LANDMARKS))
    offsets[INDEX["left_hip"]] = -0.01
    lm = np.full((len(LANDMARKS), 3), 100.0)
    moved = apply(lm, offsets, box_height=200.0)
    assert moved[INDEX["left_hip"], 1] == pytest.approx(102.0) and moved[INDEX["left_hip"], 0] == 100.0
    assert (moved[INDEX["neck"]] == 100.0).all()
    assert apply(lm, None, 200.0) is lm
    assert load(None) is None and load("no-such-model") is None


def test_offsets_change_the_targets_of_the_fit():
    camera, truth, est, v_cam, t = _scene(size=0.9)
    target, _ = _target(camera, truth, est, v_cam, t)
    offsets = np.zeros(len(LANDMARKS))
    offsets[[INDEX["left_hip"], INDEX["right_hip"]]] = 0.02
    plain = fit(lambda rows: est, camera, [target], HybridSettings(uncertainty=False)).people[0]
    moved = fit(lambda rows: est, camera, [target],
                HybridSettings(uncertainty=False, landmark_offsets=tuple(offsets))).people[0]
    # The 2D hips said to sit lower than the body's: taken off, the body's hips move up in the image.
    hip = INDEX["left_hip"]
    assert _pixels(camera, moved.keypoints)[hip, 1] < _pixels(camera, plain.keypoints)[hip, 1] - 0.05


def test_a_ground_position_far_from_the_image_does_not_tip_the_body_over():
    camera, truth, est, v_cam, t = _scene(size=0.9)
    target, _ = _target(camera, truth, est, v_cam, t)
    support = truth[list(SUPPORT)][:, [0, 2]].mean(axis=0)
    wrong = GroundEvidence((support[0] + 3.0, support[1] - 1.0), ((0.01, 0.0), (0.0, 0.01)), "mask")
    from dataclasses import replace as _replace

    f = fit(lambda rows: est, camera, [_replace(target, ground=wrong)], HybridSettings(uncertainty=False)).people[0]
    np.testing.assert_allclose(f.vertices, truth, atol=0.08)
    up = f.keypoints[MHR_INDEX["neck"]] - f.keypoints[list(SUPPORT)].mean(axis=0)
    assert math.degrees(math.acos(up[1] / np.linalg.norm(up))) < 5
