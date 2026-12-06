"""Reconstruction over consecutive frames (``reconstruction.temporal``),
without the real models: the smoother, the shared-size placement, the
metrics, and the temporal fit on the stand-in body of approach C's tests,
walking with noisy per-frame leg estimates."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from backend.vision.pose.landmarks import LANDMARKS
from backend.vision.reconstruction.geometric.problem import GroundEvidence
from backend.vision.reconstruction.hybrid import HybridSettings
from backend.vision.reconstruction.mhr import MHR_INDEX, SUPPORT, to_canonical
from backend.vision.reconstruction.temporal import (
    FrameInput,
    PersonSequence,
    PlacementSettings,
    place_sequence,
)
from backend.vision.reconstruction.temporal.fit import (
    SequenceStart,
    TemporalSettings,
    fit_sequences,
)
from backend.vision.reconstruction.temporal.metrics import image_errors, stability
from backend.vision.reconstruction.temporal.sequence import (
    BodySequence,
    acceleration,
    rts_smooth,
    second_differences,
    smooth_cutoff,
)
from backend.vision.reconstruction.temporal.smoothing import smooth_rotations
from tests.unit.test_hybrid_reconstruction import STATURE, Toy, _camera

FPS = 25.0


# --- pieces -------------------------------------------------------------------

def test_acceleration_is_exact_for_a_parabola_with_uneven_steps():
    t = np.array([0.0, 0.04, 0.12, 0.16, 0.20])
    x = 3.0 * t ** 2 + 2.0 * t + 1.0
    np.testing.assert_allclose(acceleration(x[:, None], t)[:, 0], 6.0, atol=1e-9)
    # A gap longer than a few frames breaks the series.
    assert [r[:3] for r in second_differences(np.array([0.0, 0.04, 0.5, 0.54, 0.58]))] == [(2, 3, 4)]


def test_rts_smoother_removes_noise_keeps_a_ramp_and_bridges_gaps():
    rng = np.random.default_rng(0)
    t = np.arange(60) / FPS
    truth = 2.0 + 1.5 * t
    noisy = truth + rng.normal(0, 0.05, len(t))
    noisy[20:24] = np.nan
    out = smooth_cutoff(t, noisy[:, None], 2.0)[:, 0]
    assert np.isfinite(out).all()
    # About sqrt(2 Hz / 12.5 Hz) of the noise is left.
    assert np.sqrt(np.mean((out - truth) ** 2)) < 0.55 * 0.05
    # A constant-velocity signal passes unchanged.
    clean = smooth_cutoff(t, truth[:, None], 2.0)[:, 0]
    np.testing.assert_allclose(clean, truth, atol=1e-4)
    assert np.isnan(rts_smooth(t, np.full((60, 1), np.nan), 1.0, 1.0)).all()


def test_rotation_smoothing_handles_quaternion_sign_flips():
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(1)
    t = np.arange(30) / FPS
    truth = Rotation.from_rotvec(np.column_stack([np.zeros(30), 2.5 + 0.5 * t, np.zeros(30)]))
    noisy = truth * Rotation.from_rotvec(rng.normal(0, 0.05, (30, 3)))
    R = noisy.as_matrix()
    out = Rotation.from_matrix(smooth_rotations(R, t, 3.0))
    before = (noisy.inv() * truth).magnitude().mean()
    after = (out.inv() * truth).magnitude().mean()
    assert after < 0.7 * before


def test_shared_placement_keeps_one_size_and_the_feet_on_the_pitch():
    camera = _camera()
    T = 10
    times = np.arange(T) / FPS
    pivot = np.array([[50.0 + 0.2 * i, 0.95, 30.0] for i in range(T)])
    d = pivot - camera.centre
    dist = np.linalg.norm(d, axis=1)
    rays = d / dist[:, None]
    # The model's depth is wrong by a different factor each frame (size 1 =
    # its own size): its pivot is at ``dist / k`` and the body ``1 / k`` big.
    k = np.linspace(0.9, 1.1, T)
    lowest = -0.95 / k
    placed = place_sequence(camera.centre, rays, dist / k, lowest, np.zeros(T), times, 1.8 / 1.0,
                            PlacementSettings(mode="frame"))
    np.testing.assert_allclose(placed.sizes, k, rtol=1e-6)  # each frame's own contact scale
    np.testing.assert_allclose(placed.pivots, pivot, atol=1e-6)
    shared = place_sequence(camera.centre, rays, dist / k, lowest, np.zeros(T), times, 1.8,
                            PlacementSettings(mode="shared", depth_cutoff_hz=None))
    assert np.ptp(shared.sizes) == 0
    low = shared.pivots[:, 1] + shared.sizes * lowest
    np.testing.assert_allclose(low, 0.0, atol=1e-6)  # contact in every frame at the shared size
    # The pivots stay on their rays.
    dirs = (shared.pivots - camera.centre) / np.linalg.norm(shared.pivots - camera.centre, axis=1, keepdims=True)
    np.testing.assert_allclose(dirs, rays, atol=1e-9)


# --- a walking stand-in body --------------------------------------------------

def _walk(T: int = 21, noise: float = 0.15, seed: int = 3, pixel_noise: float = 0.0):
    """Truth: the stand-in body walking along the pitch, legs swinging.
    Estimates: the right body and size, each frame's leg angles noisy; the
    2D landmarks with ``pixel_noise`` px of noise."""
    camera = _camera()
    rng = np.random.default_rng(seed)
    times = np.arange(T) / FPS
    angles = np.column_stack([0.4 * np.sin(2 * math.pi * 1.5 * times), -0.4 * np.sin(2 * math.pi * 1.5 * times)])
    est_angles = angles + rng.normal(0, noise, angles.shape)
    yaw = math.radians(20)
    Rb = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
    truth_body = Toy(np.repeat(np.eye(3)[None], T, 0), np.ones(T), angles)
    local = truth_body.local(torch.zeros((T, 2))).numpy()
    size = 0.9
    est = Toy(np.repeat((camera.rotation @ Rb)[None], T, 0), np.full(T, size), est_angles)
    v_cam = est(torch.zeros((T, 2)))[0].numpy()
    frames, truths, pivots, fallback = [], [], [], []
    for t in range(T):
        w = np.array([45.0 + 4.0 * times[t], 0.0, 30.0]) + local[t] @ Rb.T
        w[:, 1] -= w[:, 1].min()
        truths.append(w)
        hips = (w[MHR_INDEX["left_hip"]] + w[MHR_INDEX["right_hip"]]) / 2
        pivots.append(hips)
        pix = to_canonical(camera.project(w[:70])[0])
        lm = np.column_stack([pix + rng.normal(0, pixel_noise, pix.shape), np.where(np.isfinite(pix[:, 0]), 1.0, 0.0)])
        support = w[list(SUPPORT)][:, [0, 2]].mean(0)
        g = GroundEvidence(tuple(support), ((0.01, 0.0), (0.0, 0.01)), "feet")
        box = (np.nanmin(pix[:, 0]), np.nanmin(pix[:, 1]) - 2.0, np.nanmax(pix[:, 0]), np.nanmax(pix[:, 1]))
        frames.append(FrameInput(t, float(times[t]), camera, box, lm, g))
        hips_c = (v_cam[t, MHR_INDEX["left_hip"]] + v_cam[t, MHR_INDEX["right_hip"]]) / 2
        start_w = hips + (v_cam[t, :70] - hips_c) @ camera.rotation / size
        fallback.append(to_canonical(camera.project(start_w)[0]))
    seq = PersonSequence("p1", "player", tuple(frames), T // 2)
    start = SequenceStart(seq, [None] * T, np.array(pivots), np.zeros((T, 3)), np.array(fallback),
                          stature_m=STATURE, rest_height_m=size * STATURE)
    return camera, seq, start, est, np.array(truths)


def _legs(_) -> list[int]:
    return [MHR_INDEX[n] for n in ("left_knee", "right_knee", "left_ankle", "right_ankle")]


def test_temporal_fit_keeps_one_height_and_smooths_noisy_legs():
    # A 33 px player: 1 px of 2D noise is 3% of their height, as a 2D model's error.
    _, seq, start, est, truth = _walk(pixel_noise=1.0)
    settings = TemporalSettings(hybrid=HybridSettings(uncertainty=False, pose_sigma_rad=0.3), accel_sigma=100.0,
                                max_iterations=200)
    free = fit_sequences(lambda _: est, [start], TemporalSettings(hybrid=settings.hybrid, w_temporal=0.0,
                                                                  w_skate=0.0, max_iterations=200)).people[0]
    smooth = fit_sequences(lambda _: est, [start], settings).people[0]
    legs = _legs(truth[0])
    err_free = np.linalg.norm(free.keypoints[:, legs] - truth[:, legs], axis=-1).mean()
    err_smooth = np.linalg.norm(smooth.keypoints[:, legs] - truth[:, legs], axis=-1).mean()
    times = seq.times
    acc_free = np.linalg.norm(acceleration(free.keypoints[:, legs], times), axis=-1).mean()
    acc_smooth = np.linalg.norm(acceleration(smooth.keypoints[:, legs], times), axis=-1).mean()
    acc_truth = np.linalg.norm(acceleration(truth[:, legs], times), axis=-1).mean()
    assert free.stature_m == pytest.approx(STATURE, abs=0.03) and smooth.stature_m == pytest.approx(STATURE, abs=0.03)
    # Frame by frame the legs follow the noise; over the sequence they are
    # as steady as the truth's motion, and nearer it.
    assert acc_smooth < 0.5 * acc_free
    assert acc_smooth < 2.0 * acc_truth
    assert err_smooth < 0.8 * err_free
    assert sum(smooth.energies.values()) <= sum(smooth.start_energies.values())


def test_metrics_of_the_truth_are_rigid_and_on_the_ground():
    _, seq, _, _, truth = _walk(noise=0.0)
    kp = np.stack([to_canonical(k[:70]) for k in truth])
    body = BodySequence("truth", kp, truth[:, :, 1].min(1), np.full(len(truth), STATURE))
    m = stability(body, seq)
    assert np.median(m["lowest"]) == pytest.approx(0.0, abs=1e-9)
    assert np.median(m["stature_sd"]) < 1e-9
    # The trunk's bones are rigid; the legs' bones too (the stand-in swings them whole).
    assert np.max(m["bone_cv"]) < 1e-6
    errors = image_errors(body, seq, np.ones((len(truth), len(LANDMARKS)), bool), seq.landmarks())
    assert np.nanmax(errors) < 1e-4
