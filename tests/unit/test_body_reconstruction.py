"""Body reconstruction, approach A (appearance first), without the real
model: a synthetic body seen by a synthetic broadcast camera, returned by
a fake estimator at the wrong depth (as a monocular model would), must be
put back where it stands; the MHR keypoint mapping, prompt choice, mask
refinement, lens handling, scoring and the glTF file are checked on their
own."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.calibration.camera_model.camera import look_at
from backend.vision.pose.landmarks import INDEX, LANDMARKS
from backend.vision.reconstruction.appearance import AppearanceSettings, PersonInput, reconstruct
from backend.vision.reconstruction.glb import read_glb, vertex_normals, write_glb
from backend.vision.reconstruction.inputs import pinhole_frame, refine_masks
from backend.vision.reconstruction.mhr import CANONICAL_TO_MHR, MHR70, MHR_INDEX, to_canonical
from backend.vision.reconstruction.models import BodyModelInfo
from backend.vision.reconstruction.placement import CameraFrameBody, GroundAnchor, contact_scale, place
from backend.vision.reconstruction.prompts import PromptSettings, candidates, next_click
from backend.vision.reconstruction.sam3d import BodyEstimate
from backend.vision.reconstruction.scoring import landmark_errors, project, silhouette, silhouette_iou

W, H = 1280, 720


def _camera(lens_k: float = 0.0):
    # A main broadcast camera: 20 m up, 35 m back from the near touchline.
    return look_at([52.5, 20.0, 103.0], [52.5, 0.0, 34.0], 1400.0, W, H, lens_k=lens_k)


def _box_mesh(centre=(50.0, 30.0), height=1.8, width=0.5):
    """A standing person as a box: 8 vertices, 12 triangles, feet on the pitch."""
    x, z = centre
    hw = width / 2
    v = np.array([[x + dx, y, z + dz] for y in (0.0, height) for dx in (-hw, hw) for dz in (-hw, hw)])
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def _keypoints(centre=(50.0, 30.0), height=1.8):
    """MHR70 keypoints of a standing person: feet at the bottom, neck near the top."""
    x, z = centre
    kp = np.tile([x, height / 2, z], (70, 1)).astype(np.float64)
    for name, (dx, y) in {"left_ankle": (0.12, 0.08), "right_ankle": (-0.12, 0.08), "left_heel": (0.12, 0.02),
                          "right_heel": (-0.12, 0.02), "left_big_toe": (0.12, 0.02), "right_big_toe": (-0.12, 0.02),
                          "left_small_toe": (0.15, 0.02), "right_small_toe": (-0.15, 0.02),
                          "left_knee": (0.12, 0.5), "right_knee": (-0.12, 0.5), "left_hip": (0.1, 0.9),
                          "right_hip": (-0.1, 0.9), "left_shoulder": (0.2, 1.45), "right_shoulder": (-0.2, 1.45),
                          "neck": (0.0, 1.5), "nose": (0.0, 1.65)}.items():
        kp[MHR_INDEX[name]] = [x + dx, y, z]
    return kp


def _to_camera_frame(camera, world, scale):
    """What a monocular model returns: the right rays, the wrong depth."""
    return camera.to_camera(world) * scale


# --- the MHR keypoint set -------------------------------------------------

def test_mhr70_matches_canonical_landmarks_by_name():
    assert MHR70[MHR_INDEX["left_heel"]] == "left_heel"
    assert CANONICAL_TO_MHR["right_wrist"] == 41 and CANONICAL_TO_MHR["neck"] == 69
    pts = np.arange(70 * 2, dtype=float).reshape(70, 2)
    out = to_canonical(pts)
    assert np.isnan(out[INDEX["head_top"]]).all()
    np.testing.assert_allclose(out[INDEX["pelvis"]], (pts[9] + pts[10]) / 2)
    np.testing.assert_allclose(out[INDEX["left_big_toe"]], pts[15])


# --- placement ------------------------------------------------------------

@pytest.mark.parametrize("depth_scale", [0.7, 1.0, 1.4])
def test_contact_recovers_the_body_whatever_depth_the_model_guessed(depth_scale):
    camera = _camera()
    verts, _ = _box_mesh()
    kp = _keypoints()
    body = CameraFrameBody(_to_camera_frame(camera, verts, depth_scale), _to_camera_frame(camera, kp, depth_scale),
                           rest_height_m=1.8 * depth_scale)
    assert contact_scale(camera, body) == pytest.approx(1 / depth_scale)
    placed = place(camera, body, "contact")
    np.testing.assert_allclose(placed.vertices, verts, atol=1e-9)
    assert placed.stature_m == pytest.approx(1.8)
    assert placed.lowest_m == pytest.approx(0.0, abs=1e-9)
    assert placed.support_pitch_m == pytest.approx((50.0, 30.0))
    assert placed.lean_deg == pytest.approx(0.0, abs=1e-6)
    # Image-consistent: it projects where the original did.
    np.testing.assert_allclose(project(camera, placed.vertices), project(camera, verts), atol=1e-6)


def test_contact_puts_an_airborne_body_at_its_height():
    camera = _camera()
    verts, _ = _box_mesh()
    lifted = verts + [0, 0.4, 0]
    body = CameraFrameBody(_to_camera_frame(camera, lifted, 0.9), _to_camera_frame(camera, _keypoints() + [0, 0.4, 0], 0.9), 1.62)
    placed = place(camera, body, "contact", GroundAnchor((50.0, 30.0), airborne_height_m=0.4))
    np.testing.assert_allclose(placed.vertices, lifted, atol=1e-9)
    assert placed.ground_offset_m == pytest.approx(0.0, abs=1e-6)


def test_anchored_keeps_the_model_size_and_stands_on_the_ground_position():
    camera = _camera()
    verts, _ = _box_mesh()
    body = CameraFrameBody(_to_camera_frame(camera, verts, 0.8), _to_camera_frame(camera, _keypoints(), 0.8), 1.44)
    placed = place(camera, body, "anchored", GroundAnchor((51.0, 31.0)))
    assert placed.mode == "anchored" and placed.scale == 1.0
    assert placed.support_pitch_m == pytest.approx((51.0, 31.0))
    assert placed.lowest_m == pytest.approx(0.0, abs=1e-9)
    height = placed.vertices[:, 1].max() - placed.vertices[:, 1].min()
    assert height == pytest.approx(1.8 * 0.8)  # the model's size, not the image's
    assert placed.contact_scale == pytest.approx(1 / 0.8)


def test_implausible_contact_stature_falls_back_to_the_anchor():
    camera = _camera()
    verts, _ = _box_mesh()
    # The model's rest height says 1.8 m, but its depth is half: contact
    # would make the person 3.6 m tall.
    body = CameraFrameBody(_to_camera_frame(camera, verts, 0.5), _to_camera_frame(camera, _keypoints(), 0.5), 1.8)
    placed = place(camera, body, "contact", GroundAnchor((50.0, 30.0)))
    assert placed.mode == "anchored" and any("stature" in n for n in placed.notes)
    no_anchor = place(camera, body, "anchored")
    assert no_anchor.mode == "contact" and any("ground position" in n for n in no_anchor.notes)


# --- prompts --------------------------------------------------------------

def _landmarks(conf=0.9):
    lm = np.full((26, 3), np.nan)
    for i, name in enumerate(LANDMARKS):
        lm[i] = (100 + i, 200 + 2 * i, conf)
    return lm


def test_candidates_need_confidence_the_mask_and_a_trusted_person():
    s = PromptSettings()
    lm = _landmarks()
    lm[INDEX["left_knee"], 2] = 0.2
    c = candidates(lm, s)
    assert "left_knee" not in c.names and "left_hip" in c.names and "head_top" not in c.names
    assert candidates(lm, s, status="doubtful").empty
    assert candidates(lm, PromptSettings(mode="none")).empty
    mask = np.zeros((400, 400), bool)
    hip = lm[INDEX["left_hip"]]
    mask[int(hip[1]), int(hip[0])] = True
    on_mask = candidates(lm, s, mask=mask)
    assert "left_hip" in on_mask.names and len(on_mask.names) < len(c.names)


def test_next_click_takes_the_worst_landmark_and_stops_when_close():
    s = PromptSettings(stop_fraction=0.03)
    c = candidates(_landmarks(), s)
    predicted = np.zeros((70, 2))
    for k, m in enumerate(c.mhr):
        predicted[m] = c.points[k]
    worst = c.names.index("right_ankle")
    predicted[c.mhr[worst]] += [0, 12]
    predicted[c.mhr[c.names.index("left_elbow")]] += [5, 0]
    assert next_click(c, predicted, set(), 100.0, s) == worst
    assert c.names[next_click(c, predicted, {worst}, 100.0, s)] == "left_elbow"
    assert next_click(c, predicted, {worst}, 200.0, s) is None  # 5 px < 3% of 200 px


# --- inputs ---------------------------------------------------------------

def test_refined_masks_lose_the_pixels_of_nearer_people():
    a = np.zeros((100, 100), bool)
    a[10:60, 10:30] = True
    b = np.zeros((100, 100), bool)
    b[40:80, 20:40] = True
    boxes = np.array([[10, 10, 30, 60], [20, 40, 40, 80]])  # b's feet are lower: nearer
    ra, rb = refine_masks(boxes, [a, b])
    assert not (ra & b).any() and ra.sum() == a.sum() - (a & b).sum()
    assert rb.sum() == b.sum()
    assert refine_masks(boxes, [None, b])[0] is None


def test_pinhole_frame_moves_points_like_the_lens_inverse():
    camera = _camera(lens_k=-0.08)
    image = np.zeros((H, W, 3), np.uint8)
    image[300:310, 100:110] = 255
    frame = pinhole_frame(image, camera)
    world = np.array([[30.0, 0.0, 20.0], [60.0, 1.0, 50.0]])
    distorted = camera.project(world)[0]
    np.testing.assert_allclose(frame.points(distorted), camera.project_undistorted(world)[0], atol=1e-6)
    # The bright square moved to where the pinhole puts it.
    centre = frame.points(np.array([[104.5, 304.5]]))[0]
    ys, xs = np.nonzero(frame.image[..., 0] > 128)
    assert abs(xs.mean() - centre[0]) < 1.5 and abs(ys.mean() - centre[1]) < 1.5


# --- scoring --------------------------------------------------------------

def test_landmark_errors_split_clicked_from_unclicked():
    projected = np.zeros((26, 2))
    lm = np.zeros((26, 3))
    lm[:, 2] = 0.9
    lm[INDEX["left_knee"], :2] = (3, 4)
    lm[INDEX["nose"], 2] = 0.1  # not confident: not compared
    e = landmark_errors(projected, lm, 100.0, 0.5, {"left_knee"})
    assert e.summary() == (25, 0.0)
    assert e.summary("clicked") == (1, 5.0)
    assert np.isnan(e.error_px[INDEX["nose"]])


def test_silhouette_of_the_true_body_matches_its_mask():
    camera = _camera()
    verts, faces = _box_mesh()
    box_px = project(camera, verts)
    box = (box_px[:, 0].min(), box_px[:, 1].min(), box_px[:, 0].max(), box_px[:, 1].max())
    drawn, origin = silhouette(camera, verts, faces, box, (H, W))
    mask = np.zeros((H, W), bool)
    x, y = origin
    mask[y:y + drawn.shape[0], x:x + drawn.shape[1]] = drawn
    assert silhouette_iou(drawn, origin, mask, None) == pytest.approx(1.0)
    shifted = np.roll(mask, 6, axis=1)
    assert silhouette_iou(drawn, origin, shifted, None) < 0.8
    # Occluded pixels count for neither.
    assert silhouette_iou(drawn, origin, mask & ~shifted, shifted) == pytest.approx(1.0)


# --- glTF -----------------------------------------------------------------

def test_glb_round_trip_and_normals():
    verts, faces = _box_mesh()
    data = write_glb([("det_000", verts), ("det_001", verts + [1, 0, 0])], faces)
    assert len(data) % 4 == 0
    doc, meshes, f = read_glb(data)
    assert doc["asset"]["version"] == "2.0" and [n["name"] for n in doc["nodes"]] == ["det_000", "det_001"]
    np.testing.assert_allclose(meshes["det_001"], verts + [1, 0, 0], atol=1e-6)
    np.testing.assert_array_equal(f, faces)
    n = vertex_normals(verts, faces)
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0)
    # Counter-clockwise seen from +z faces +z (glTF's front face).
    tri = vertex_normals(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]]))
    np.testing.assert_allclose(tri, [[0, 0, 1]] * 3)


# --- the whole approach with a fake model -----------------------------------

class FakeEstimator:
    """Returns the synthetic body at 0.75 of its depth, as its estimate."""

    def __init__(self, camera, verts, faces, kp):
        self.camera, self.verts, self.faces_, self.kp = camera, verts, faces, kp
        self.faces = None
        self.requests = None

    def load(self):
        self.faces = self.faces_

    def info(self):
        return BodyModelInfo(name="fake", weights="none", licence="none", body_model="box", device="cpu",
                             vertices=8, faces=12, uses_mask=True, max_clicks=4)

    def estimate(self, image_rgb, intrinsics, requests, settings, progress=None):
        self.requests = requests
        np.testing.assert_allclose(intrinsics, self.camera.intrinsic_matrix)
        cam_v = _to_camera_frame(self.camera, self.verts, 0.75)
        cam_k = _to_camera_frame(self.camera, self.kp, 0.75)
        k2d = self.camera.project_undistorted(self.kp)[0]
        return [BodyEstimate(cam_v, cam_k, k2d, 1.35, ("left_hip",), {"shape": [0.0]}) for _ in requests]


def test_reconstruct_places_scores_and_skips():
    camera = _camera()
    verts, faces = _box_mesh()
    kp = _keypoints()
    proj = project(camera, verts)
    box = (float(proj[:, 0].min()), float(proj[:, 1].min()), float(proj[:, 0].max()), float(proj[:, 1].max()))
    drawn, (x, y) = silhouette(camera, verts, faces, box, (H, W))
    mask = np.zeros((H, W), bool)
    mask[y:y + drawn.shape[0], x:x + drawn.shape[1]] = drawn
    lm = np.full((26, 3), np.nan)
    lm[:, :2] = to_canonical(project(camera, kp))
    lm[:, 2] = 0.9
    people = [PersonInput("det_000", "player", box, mask, lm, "clear", GroundAnchor((50.0, 30.0))),
              PersonInput("det_001", "player", (10, 10, 15, 20))]
    est = FakeEstimator(camera, verts, faces, kp)
    out = reconstruct(np.zeros((H, W, 3), np.uint8), camera, people, est, AppearanceSettings(), "rtmpose-l-halpe26")
    assert [s.key for s in out.bodies.skipped] == ["det_001"]
    (person,) = out.bodies.people
    assert person.placement.mode == "contact" and person.placement.stature_m == pytest.approx(1.8, abs=1e-3)
    assert person.placement.ground_offset_m == pytest.approx(0.0, abs=1e-3)
    assert person.placement.contact_scale == pytest.approx(1 / 0.75, abs=1e-3)
    assert person.reprojection.median_px == pytest.approx(0.0, abs=0.01)
    assert person.silhouette_iou == pytest.approx(1.0, abs=0.02)
    assert person.keypoints_world[INDEX["head_top"]] is None
    assert person.keypoints_world[INDEX["left_heel"]] == pytest.approx((50.12, 0.02, 30.0), abs=1e-3)
    assert out.bodies.prompts.landmark_model == "rtmpose-l-halpe26" and out.bodies.prompts.max_clicks == 4
    assert est.requests[0].mask is not None and not est.requests[0].candidates.empty
    (name, mesh), = out.meshes
    assert name == "det_000"
    np.testing.assert_allclose(mesh, verts, atol=1e-4)


def test_every_backends_out_of_memory_error_is_recognised():
    from backend.vision.reconstruction.sam3d import _is_oom

    assert _is_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB."))
    # What Intel's Arc says; it was once taken for another error, and the other models kept the GPU.
    assert _is_oom(RuntimeError("level_zero backend failed with error: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)"))
    assert not _is_oom(RuntimeError("mat1 and mat2 shapes cannot be multiplied"))
