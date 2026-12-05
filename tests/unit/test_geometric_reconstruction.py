"""Approach B (geometry-first skeletons): the energy's derivatives, the fit
on exact synthetic views, the depth flips, the mannequin, the windows and
the stored record."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from backend.api.body_windows import (
    PersonEntry,
    TrackSources,
    build_windows,
    camera_disagreement,
    definition_offsets,
)
from backend.vision.calibration.camera_model.camera import look_at
from backend.vision.pose.landmarks import INDEX, LANDMARKS
from backend.vision.reconstruction.geometric import (
    FrameObservation,
    GeometricSettings,
    GroundEvidence,
    PersonWindow,
    Weights,
    reconstruct,
)
from backend.vision.reconstruction.geometric import mannequin
from backend.vision.reconstruction.geometric.initial import yaw_axes
from backend.vision.reconstruction.geometric.problem import Problem, _robust_slope, robust
from backend.vision.reconstruction.geometric.skeleton import BONES, TEMPLATE, template_at
from backend.vision.reconstruction.geometric.solve import FLIPS, fit, flip
from backend.vision.reconstruction.glb import read_glb, write_glb

J = len(LANDMARKS)
CAMERA = look_at(np.array([52.5, 18.0, -40.0]), np.array([40.0, 0.0, 30.0]), 4000, 1280, 720, lens_k=-0.02)


def _person(position=(40.0, 30.0), yaw_deg=60.0, stature=1.84, bend=True) -> np.ndarray:
    """The template at a place and turn, the right arm reaching forward."""
    axes = yaw_axes(np.radians(yaw_deg))
    X = template_at(stature, np.array([position[0], 0.0, position[1]]), axes)
    if bend:
        sh = X[INDEX["right_shoulder"]]
        X[INDEX["right_elbow"]] = sh + stature * 0.186 * (0.6 * axes[:, 2] - 0.8 * axes[:, 1])
        X[INDEX["right_wrist"]] = X[INDEX["right_elbow"]] + stature * 0.146 * axes[:, 2]
    return X


def _view(X: np.ndarray, camera=CAMERA, frame_index=0, time_s=0.0, drop=("head_top",), ground=True) -> FrameObservation:
    pix = camera.project(X)[0]
    lm = np.column_stack([pix, np.full(J, 0.9)])
    for n in drop:
        lm[INDEX[n]] = np.nan
    box = (pix[:, 0].min(), pix[:, 1].min(), pix[:, 0].max(), pix[:, 1].max())
    support = X[[INDEX[f"{s}_{p}"] for s in ("left", "right") for p in ("ankle", "heel", "big_toe", "small_toe")]]
    g = support[:, [0, 2]].mean(axis=0)
    evidence = GroundEvidence((float(g[0]), float(g[1])), ((0.09, 0.0), (0.0, 0.09))) if ground else None
    return FrameObservation(frame_index, time_s, camera, lm, box, evidence)


def test_robust_residual_and_slope() -> None:
    e = np.array([0.0, 1e-12, 1e-3, 0.5, 3.0, -7.0, 40.0])
    assert robust(e, 3.0)[:3] == pytest.approx(e[:3], abs=1e-9)
    assert robust(np.array([40.0]), 3.0)[0] < 40.0  # grows like sqrt(|r|) beyond the scale
    h = 1e-6
    numeric = (robust(e + h, 3.0) - robust(e - h, 3.0)) / (2 * h)
    assert _robust_slope(e, 3.0) == pytest.approx(numeric, rel=1e-5, abs=1e-6)
    assert np.isfinite(_robust_slope(e, 3.0)).all()


def test_jacobian_matches_finite_differences() -> None:
    """Every block's derivatives (analytic or numeric), over a window with
    a planted foot, an airborne frame and swapped labels."""
    frames = []
    for t in range(3):
        X = _person(position=(40.0 + 0.2 * t, 30.0))
        f = _view(X, frame_index=t, time_s=0.04 * t)
        ge = replace(f.ground, planted=(True, None), airborne_height_m=0.1 if t == 2 else None)
        frames.append(replace(f, ground=ge, loose=frozenset({INDEX["neck"]})))
    person = PersonWindow("p", "player", tuple(frames), 1)
    X0 = np.stack([_person(position=(40.0 + 0.2 * t, 30.0)) for t in range(3)])
    problem = Problem(person, X0, GeometricSettings(), swap=((INDEX["left_knee"], INDEX["right_knee"]),))
    rng = np.random.default_rng(0)
    v = rng.normal(0, 0.03, problem.layout.size)
    analytic = problem.jacobian(v).toarray()
    numeric = np.zeros_like(analytic)
    h = 1e-6
    for k in range(problem.layout.size):
        d = np.zeros_like(v)
        d[k] = h
        numeric[:, k] = (problem.residuals(v + d) - problem.residuals(v - d)) / (2 * h)
    assert analytic.shape == numeric.shape
    assert np.abs(analytic - numeric).max() < 1e-3 * max(1.0, np.abs(numeric).max())


def test_exact_view_is_recovered() -> None:
    truth = _person()
    person = PersonWindow("p", "player", (_view(truth),), 0)
    f = fit(person, GeometricSettings())
    err = np.linalg.norm(f.best.X[0] - truth, axis=1)
    keep = np.arange(J) != INDEX["head_top"]
    assert err[keep].mean() < 0.06
    assert f.best.stature_m == pytest.approx(1.84, abs=0.08)
    assert f.evidence[INDEX["head_top"]] == "prior" and f.evidence[INDEX["nose"]] == "seen"
    assert np.isfinite(f.covariance).all() and np.isfinite(f.pose_covariance).all()
    # The fitted landmarks project onto the 2D ones.
    proj = CAMERA.project(f.best.X[0])[0]
    seen = np.isfinite(person.frames[0].landmarks[:, 0])
    assert np.linalg.norm(proj[seen] - person.frames[0].landmarks[seen, :2], axis=1).max() < 2.0


def test_window_is_fitted_and_kept_per_frame() -> None:
    frames, truths = [], []
    for t in range(5):
        X = _person(position=(40.0 + 5 * 0.04 * (t - 2), 30.0), yaw_deg=90.0)
        frames.append(_view(X, frame_index=100 + t, time_s=0.04 * t))
        truths.append(X)
    person = PersonWindow("p", "player", tuple(frames), 2)
    f = fit(person, GeometricSettings(hypotheses=False))
    assert f.best.X.shape == (5, J, 3)
    keep = np.arange(J) != INDEX["head_top"]
    for t in range(5):
        assert np.linalg.norm(f.best.X[t] - truths[t], axis=1)[keep].mean() < 0.06
    assert f.best.energies["temporal"] >= 0.0


def test_flips_keep_the_image_and_the_bone() -> None:
    X = _person()[None]
    person = PersonWindow("p", "player", (_view(X[0]),), 0)
    knee = next(f for f in FLIPS if f.label == "right knee flipped in depth")
    Y = flip(person, X, knee)
    j, p = INDEX["right_knee"], INDEX["right_hip"]
    before, after = CAMERA.project(X[0, [j]])[0], CAMERA.project(Y[0, [j]])[0]
    assert after == pytest.approx(before, abs=1e-6)
    assert np.linalg.norm(Y[0, j] - Y[0, p]) == pytest.approx(np.linalg.norm(X[0, j] - X[0, p]), rel=1e-9)
    moved = np.linalg.norm(Y[0] - X[0], axis=1)
    assert moved[j] > 0.01 and np.count_nonzero(moved > 1e-12) == 1
    foot = next(f for f in FLIPS if f.label == "left foot mirrored in depth")
    Z = flip(person, X, foot)
    for n in ("left_heel", "left_big_toe"):
        k = INDEX[n]
        assert np.linalg.norm(Z[0, k] - Z[0, INDEX["left_ankle"]]) == pytest.approx(
            np.linalg.norm(X[0, k] - X[0, INDEX["left_ankle"]]))


def test_template_bones_have_their_ratio() -> None:
    for b in BONES:
        i, j = b.ij
        assert np.linalg.norm(TEMPLATE[j] - TEMPLATE[i]) == pytest.approx(b.ratio)
    # Left and right mirror each other.
    assert TEMPLATE[INDEX["left_knee"]][0] == -TEMPLATE[INDEX["right_knee"]][0]


def test_mannequin_shares_its_triangles_and_thins_the_unmeasured() -> None:
    X = _person()
    faces = mannequin.faces()
    v = mannequin.vertices(X, np.zeros(J, bool), 1.84)
    assert faces.max() == len(v) - 1
    thin = mannequin.uncertain(["prior" if n == "right_wrist" else "seen" for n in LANDMARKS], np.zeros(J), np.zeros(J))
    assert thin[INDEX["right_wrist"]] and thin.sum() == 1
    w = mannequin.vertices(X, thin, 1.84)
    assert w.shape == v.shape
    wrist = INDEX["right_wrist"]
    near = lambda verts: np.linalg.norm(verts - X[wrist], axis=1)  # noqa: E731
    # The wrist's ball is smaller once uncertain.
    assert np.sort(near(w))[20] < np.sort(near(v))[20]


def test_record_and_meshes() -> None:
    truth = _person()
    good = PersonWindow("det_000", "player", (_view(truth),), 0)
    tiny = PersonWindow("det_001", "player", (replace(_view(truth), box=(0, 0, 5, 10)),), 0)
    blind = PersonWindow("det_002", "player", (replace(_view(truth), landmarks=None),), 0)
    result = reconstruct([good, tiny, blind], 1280, 720, GeometricSettings(hypotheses=False), person_notes={"det_000": "a note"})
    bodies = result.bodies
    assert bodies.approach == "geometric" and [p.key for p in bodies.people] == ["det_000"]
    assert {s.key for s in bodies.skipped} == {"det_001", "det_002"}
    p = bodies.people[0]
    assert len(p.joints) == J and len(p.keypoints_world) == J and p.keypoints_image[INDEX["nose"]] is not None
    assert p.joints[INDEX["head_top"]].evidence == "prior"
    assert p.reprojection.median_px is not None and p.reprojection.median_px < 2.0
    assert p.notes[-1] == "a note" and set(p.energies) == {"reprojection", "bone", "ground", "pose", "temporal"}
    assert bodies.settings.weights["reprojection"] == 1.0 and not bodies.window.used
    _, meshes, faces = read_glb(write_glb(result.meshes, result.faces))
    assert set(meshes) == {"det_000"} and faces.shape == mannequin.faces().shape


def test_weights_change_the_energy() -> None:
    truth = _person()
    person = PersonWindow("p", "player", (_view(truth),), 0)
    X0 = truth[None] + 0.05
    a = Problem(person, X0, GeometricSettings()).energies(np.zeros(Problem(person, X0, GeometricSettings()).layout.size))
    w = GeometricSettings(weights=Weights(reprojection=2.0, pose=0.0))
    p = Problem(person, X0, w)
    b = p.energies(np.zeros(p.layout.size))
    assert b["reprojection"] == pytest.approx(2 * a["reprojection"]) and b["pose"] == 0.0
    assert b["bone"] == pytest.approx(a["bone"])


# ------------------------------------------------------------------ windows


def test_windows_without_tracks_say_why() -> None:
    entries = [PersonEntry("det_000", "player", (10, 10, 40, 110), np.zeros((J, 3)), None)]
    windows, info, notes = build_windows(entries, CAMERA, 3, TrackSources())
    assert len(windows) == 1 and len(windows[0].frames) == 1 and windows[0].centre == 0
    assert not info.used and "track the people" in info.reason
    _, info, _ = build_windows(entries, CAMERA, 0, TrackSources())
    assert info.reason == "No neighbouring frames asked for."


def test_windows_follow_the_track_and_align_the_2d_models() -> None:
    """Five tracked frames, keypoints of the tracking job's model and a
    camera per frame: the window takes the four neighbours, skips a
    repeated frame, and moves the neighbours' landmarks by the models'
    offset measured at the incident frame."""
    from backend.vision.ground_positions.skeleton import KEYPOINTS

    fi = 10
    box = SimpleNamespace(x_min=10.0, y_min=10.0, x_max=40.0, y_max=110.0, as_list=lambda: [10.0, 10.0, 40.0, 110.0])
    people = [f"det_{i:03d}" for i in range(5)]
    observations = [SimpleNamespace(track_id=i, frame_index=f, time_s=f * 0.04,
                                    detection=SimpleNamespace(id=k if f == fi else f"x{f}", box=box))
                    for i, k in enumerate(people) for f in range(fi - 2, fi + 3)]
    synth = np.zeros((len(KEYPOINTS), 3))
    synth[:, :2] = 50.0
    synth[:, 2] = 0.9
    poses = SimpleNamespace(tracks_created_at=1, pose_model=SimpleNamespace(architecture="SynthPose"),
                            poses=[SimpleNamespace(track_id=o.track_id, frame_index=o.frame_index, points=synth)
                                   for o in observations])
    tracks = SimpleNamespace(created_at=1, incident_frame_index=fi, result=SimpleNamespace(observations=observations))
    frame = SimpleNamespace(focal_px=CAMERA.focal_px, rotation_world_to_camera=CAMERA.rotation.tolist(),
                            lens_k=CAMERA.lens_k)
    track = SimpleNamespace(status="ok", position_m=CAMERA.centre.tolist(), image_width=1280, image_height=720,
                            repeated_frames=[fi + 2], frame=lambda i: frame)
    camera = SimpleNamespace(created_at=2, track=track)
    lm = np.full((J, 3), np.nan)
    lm[:, :2] = 51.0  # one pixel right of and below SynthPose's, everywhere
    lm[:, 2] = 0.9
    entries = [PersonEntry(k, "player", (10.0, 10.0, 40.0, 110.0), lm, None) for k in people]
    windows, info, notes = build_windows(entries, CAMERA, 2, TrackSources(tracks, poses, camera, None))
    assert info.used and info.reason is None and not notes
    w = windows[0]
    assert [f.frame_index for f in w.frames] == [fi - 2, fi - 1, fi, fi + 1] and w.frames[w.centre].frame_index == fi
    neighbour = w.frames[0].landmarks
    ok = np.isfinite(neighbour[:, 0])
    assert neighbour[ok, :2] == pytest.approx(51.0)
    assert w.frames[w.centre].landmarks is lm


def test_definition_offsets_need_enough_people() -> None:
    a = np.full((J, 3), 1.0)
    b = np.full((J, 3), 1.0)
    b[:, :2] = 0.0
    assert np.isnan(definition_offsets([(a, b, 100.0)] * 4)).all()
    out = definition_offsets([(a, b, 100.0)] * 5)
    assert out == pytest.approx(np.full((J, 2), 0.01))


def test_camera_disagreement() -> None:
    assert camera_disagreement(CAMERA, CAMERA) == pytest.approx(0.0, abs=1e-9)
    other = look_at(np.array([52.5, 18.0, -40.0]), np.array([41.0, 0.0, 30.0]), 4000, 1280, 720, lens_k=-0.02)
    assert camera_disagreement(CAMERA, other) > 20


# -------------------------------------------------------------- proportions


def test_proportions_change_the_bone_lengths(tmp_path) -> None:
    from backend.vision.reconstruction.geometric import proportions as Pr
    from backend.vision.reconstruction.geometric.problem import group_ratios
    from backend.vision.reconstruction.geometric.skeleton import GROUPS

    template = group_ratios(None)
    measured = group_ratios({"hip_half": 0.06, "nope": 9.0})
    k = GROUPS.index("hip_half")
    assert measured[k] == 0.06 and np.delete(measured, k) == pytest.approx(np.delete(template, k))
    truth = _person()
    person = PersonWindow("p", "player", (_view(truth),), 0)
    p = Problem(person, truth[None], GeometricSettings(proportions={"thigh": 0.2}))
    g = np.zeros(1 + len(GROUPS))
    assert p.lengths(g)[GROUPS.index("thigh")] == pytest.approx(p.stature(g) * 0.2)
    path = Pr.save("some-model", {"thigh": 0.2}, {"windows": 3}, folder=tmp_path)
    assert Pr.load("some-model", folder=tmp_path) == {"thigh": 0.2}
    assert Pr.load("other", folder=tmp_path) is None and Pr.load(None) is None and path.exists()


def test_proportion_shares_are_medians_over_tracks() -> None:
    from backend.vision.reconstruction.geometric import proportions as Pr
    from backend.vision.reconstruction.geometric.skeleton import GROUPS

    k = GROUPS.index("thigh")
    seen = np.zeros(len(GROUPS), bool)
    seen[k] = True
    windows = []
    for t in range(Pr.MIN_TRACKS):
        lengths = np.ones(len(GROUPS))
        # Two windows per track; the track with many windows counts once.
        for share in ([0.24, 0.26] if t else [0.5] * 9):
            lengths = lengths.copy()
            lengths[k] = share * 1.8
            windows.append(Pr.WindowLengths("clip", str(t), 1.8, lengths, seen))
    shares, counts = Pr.shares(windows)
    assert shares == {"thigh": pytest.approx(0.25)} and counts["thigh"] == Pr.MIN_TRACKS
    assert set(Pr.shares(windows[:-9])[0]) == set()  # too few tracks
    lm = np.full((J, 3), 0.9)
    lm[INDEX["left_knee"]] = np.nan
    counts = Pr.seen_groups([lm, lm, None], 0.5)
    assert counts[GROUPS.index("thigh")] == 2 and counts[GROUPS.index("torso")] == 2
