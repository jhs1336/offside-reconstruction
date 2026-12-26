"""3D body API: reconstructs the incident frame's people with a stand-in
body model (a box of the right shape at the wrong depth, where the real
model would put a mesh), saves the record and the glTF meshes, reports
staleness, and says why it cannot run. Over the selection test's synthetic
frame and calibration."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.bodies import BodyService
from backend.vision.reconstruction.glb import read_glb
from backend.vision.reconstruction.mhr import MHR_INDEX
from backend.vision.reconstruction.models import BodyModelInfo
from backend.vision.reconstruction.sam3d import BodyEstimate, BodyModelUnavailable
from tests.integration.test_ground_positions_api import _points, poses  # noqa: F401  (fixture)
from tests.integration.test_selection_api import _ready
from tests.integration.test_teams_api import FFMPEG, client  # noqa: F401  (fixture)

_CUBE = np.array([[x, y, z] for y in (-1.0, 0.0) for x in (-0.25, 0.25) for z in (-0.25, 0.25)])
_FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                   [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


class BoxModel:
    """A 1.8 m box hanging from the top of each person's box, 25 m away
    (whatever the real distance): the camera frame's y is down."""

    def __init__(self, name: str) -> None:
        self.faces = None
        self.calls = 0

    def load(self) -> None:
        self.faces = _FACES

    def info(self) -> BodyModelInfo:
        return BodyModelInfo(name="box", weights="none", licence="none", body_model="box", device="cpu",
                             vertices=8, faces=12, uses_mask=True, max_clicks=3)

    def estimate(self, image_rgb, intrinsics, requests, settings, progress=None):
        self.calls += 1
        if progress is not None:
            progress(len(requests), len(requests))
        k_inv = np.linalg.inv(intrinsics)
        out = []
        for r in requests:
            x0, y0, x1, y1 = r.box
            top = k_inv @ [(x0 + x1) / 2, y0, 1.0]
            bottom = k_inv @ [(x0 + x1) / 2, y1, 1.0]
            depth = 25.0
            head, feet = top * depth, bottom * depth
            height = float(np.linalg.norm(feet - head))
            verts = feet + _CUBE * [1, height, 1]
            kp = np.tile((head + feet) / 2, (70, 1))
            for name in ("left_ankle", "right_ankle", "left_heel", "right_heel", "left_big_toe", "right_big_toe"):
                kp[MHR_INDEX[name]] = feet
            kp[MHR_INDEX["neck"]] = head
            k2d = (intrinsics @ kp.T).T
            out.append(BodyEstimate(verts, kp, k2d[:, :2] / k2d[:, 2:], height, (), {"shape": [0.0]}))
        return out


def _check_summaries(result: dict, glb: bytes, approach: str) -> None:
    """Every person carries the shared summary, and every mesh vertex its
    part's confidence."""
    assert result["confidence"]["vertex_confidence"] is True
    _, positions, _ = read_glb(glb)
    _, confidence, _ = read_glb(glb, "_CONFIDENCE")
    assert set(confidence) == set(positions)
    for person in result["people"]:
        s = person["summary"]
        assert s["method"]["approach"] == approach
        assert s["ground"]["support_pitch_m"] == person["placement"]["support_pitch_m"]
        assert s["scale"]["stature_m"] == person["placement"]["stature_m"]
        assert 0 <= s["quality"]["score"] <= 1 and s["quality"]["grade"] in ("good", "fair", "poor")
        assert set(s["quality"]["components"]) <= {"landmarks", "fit", "silhouette", "ground", "plausibility",
                                                   "placement"}
        for lm in s["landmarks"]:
            assert 0 <= lm["confidence"] <= 1
            assert lm["level"] in ("high", "medium", "low")
            assert (lm["reason"] is None) == (lm["level"] == "high")
        values = confidence[person["mesh"]]
        assert len(values) == len(positions[person["mesh"]])
        assert np.all((values[np.isfinite(values)] >= 0) & (values[np.isfinite(values)] <= 1))


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_reconstruct_save_and_serve(client: TestClient) -> None:  # noqa: F811
    from backend.api.main import app

    base, selection = _ready(client)
    assert client.get(f"{base}/bodies").json() == {"state": "none", "approach": "appearance", "record": None,
                                                  "reason": None}
    app.state.bodies = BodyService(factory=BoxModel)
    response = client.post(f"{base}/bodies?placement=contact")
    assert response.status_code == 200, response.text
    record = response.json()
    result = record["result"]
    assert result["approach"] == "appearance" and record["people"] == "all"
    scene = {p["key"] for p in selection["selection"]["people"]}
    keys = {p["key"] for p in result["people"]} | {s["key"] for s in result["skipped"]}
    assert keys == scene
    person = result["people"][0]
    # On the pitch, wherever the model's 25 m put it.
    assert person["placement"]["mode"] in ("contact", "anchored")
    assert person["placement"]["lowest_m"] == pytest.approx(0.0, abs=1e-6)
    assert person["placement"]["ground_method"] == "box"
    assert len(person["keypoints_world"]) == 26 and person["keypoints_world"][0] is None
    assert result["prompts"]["landmark_model"] is None  # no landmarks estimated

    status = client.get(f"{base}/bodies").json()
    assert status["state"] == "current" and status["record"]["created_at"] == record["created_at"]
    glb = client.get(f"{base}/bodies/appearance.glb")
    assert glb.status_code == 200 and glb.headers["content-type"] == "model/gltf-binary"
    _, meshes, faces = read_glb(glb.content)
    assert set(meshes) == {p["key"] for p in result["people"]} and faces.shape == (12, 3)
    _check_summaries(result, glb.content, "appearance")

    # Roles only: the selection's passer, attackers and defenders.
    roles = {m["key"] for m in selection["selection"]["members"] if m["role"]}
    body = client.post(f"{base}/bodies?people=roles").json()
    assert {p["key"] for p in body["result"]["people"]} | {s["key"] for s in body["result"]["skipped"]} == roles

    # Detecting again and finding the same leaves everything made from it as it is.
    assert client.post(f"{base}/detection").status_code == 200
    assert client.get(f"{base}/bodies").json()["state"] == "current"
    client.detector.shift = 1.0  # type: ignore[attr-defined]
    assert client.post(f"{base}/detection").status_code == 200
    status = client.get(f"{base}/bodies").json()
    assert status["state"] == "stale" and "detections" in status["reason"]


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_unavailable_model_and_bad_requests(client: TestClient) -> None:  # noqa: F811
    from backend.api.main import app

    class Gated(BoxModel):
        def load(self) -> None:
            raise BodyModelUnavailable("facebook/sam-3d-body-dinov3 is gated: request access.")

    base, _ = _ready(client)
    app.state.bodies = BodyService(factory=Gated)
    response = client.post(f"{base}/bodies")
    assert response.status_code == 503 and "gated" in response.json()["detail"]
    assert client.post(f"{base}/bodies?model=nope").status_code == 422
    assert client.post(f"{base}/bodies?prompts=some").status_code == 422
    assert client.get(f"{base}/bodies/appearance.glb").status_code == 404
    models = client.get("/api/body/models").json()
    assert models[0]["default"] and models[0]["name"] == "sam-3d-body-dinov3" and models[0]["licence"] == "SAM License"


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_out_of_gpu_memory_releases_the_other_models_and_retries(client: TestClient) -> None:  # noqa: F811
    from backend.api.main import app
    from backend.vision.reconstruction.sam3d import GpuMemoryError

    class Tight(BoxModel):
        """Fits only once the other services have let their models go."""

        def load(self) -> None:
            if not released:
                raise GpuMemoryError("Not enough GPU memory to load SAM 3D Body.")
            super().load()

    class Holder:
        def __init__(self, name: str) -> None:
            self.name = name

        def release_models(self) -> list[str]:
            released.append(self.name)
            return [self.name]

    released: list[str] = []
    base, _ = _ready(client)
    app.state.bodies = BodyService(factory=Tight)
    real = app.state.detection
    app.state.detection = Holder("people detector")
    try:
        response = client.post(f"{base}/bodies")
        assert response.status_code == 200, response.text
        assert released == ["people detector"]

        class Small(BoxModel):
            """On a small GPU, not on it yet: room is made before it is tried."""

            def needs_room(self) -> bool:
                return self.faces is None

            def crowds_gpu(self) -> bool:
                return self.faces is not None

            def load(self) -> None:
                assert released == ["people detector"]
                super().load()

        released.clear()
        app.state.bodies = BodyService(factory=Small)
        for _ in range(2):  # the second time it is there already: nothing more is let go
            assert client.post(f"{base}/bodies").status_code == 200
        assert released == ["people detector"]
        # Something else needs the GPU: the body model goes, and is loaded again for the next bodies.
        app.state.detection = real
        assert client.post("/api/detection/warm-up").status_code == 200
        assert app.state.bodies._models == {}
        app.state.detection = Holder("people detector")
        released.clear()
        assert client.post(f"{base}/bodies").status_code == 200 and released == ["people detector"]

        class Never(Tight):
            def load(self) -> None:
                raise GpuMemoryError("Not enough GPU memory to load SAM 3D Body.")

        app.state.bodies = BodyService(factory=Never)
        response = client.post(f"{base}/bodies")
        assert response.status_code == 503
        assert "released first (people detector)" in response.json()["detail"]
    finally:
        app.state.detection = real


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_geometric_skeletons(client: TestClient, poses) -> None:  # noqa: F811
    """Approach B over the ground positions' own keypoints (no 2D landmarks,
    no tracks): fitted on the incident frame alone, saved apart from
    approach A, with a mannequin per person."""
    base, selection = _ready(client, ground=True)
    response = client.post(f"{base}/bodies?approach=geometric&window=3&w_temporal=0.5&hypotheses=false")
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["approach"] == "geometric"
    assert not result["window"]["used"] and "track the people" in result["window"]["reason"]
    assert result["settings"]["weights"]["temporal"] == 0.5 and not result["settings"]["hypotheses"]
    assert result["landmark_model"] is not None  # the ground positions' pose model
    scene = {p["key"] for p in selection["selection"]["people"]}
    assert {p["key"] for p in result["people"]} | {s["key"] for s in result["skipped"]} == scene
    assert result["people"], result["skipped"]
    person = result["people"][0]
    assert len(person["joints"]) == 26 and person["frames"] == [person["frames"][person["incident"]]]
    assert person["placement"]["ground_method"] is not None
    assert client.get(f"{base}/bodies?approach=geometric").json()["state"] == "current"
    assert client.get(f"{base}/bodies").json()["state"] == "none"  # approach A is kept apart
    glb = client.get(f"{base}/bodies/geometric.glb")
    _, meshes, _ = read_glb(glb.content)
    assert set(meshes) == {p["key"] for p in result["people"]}
    _check_summaries(result, glb.content, "geometric")
    # All 26 joints have a place, and B says what saw each.
    assert len(person["summary"]["landmarks"]) == 26
    assert all(lm["evidence"] in ("seen", "neighbours", "prior") for lm in person["summary"]["landmarks"])
    assert client.post(f"{base}/bodies?approach=geometric&window=11").status_code == 422
    assert client.post(f"{base}/bodies?approach=geometric&w_pose=-1").status_code == 422
    assert client.post(f"{base}/bodies?approach=geometric&proportions=other").status_code == 422
    template = client.post(f"{base}/bodies?approach=geometric&window=0&hypotheses=false&proportions=template")
    assert template.status_code == 200 and template.json()["result"]["settings"]["proportions"] is None


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_geometric_without_any_2d(client: TestClient) -> None:  # noqa: F811
    base, _ = _ready(client)
    result = client.post(f"{base}/bodies?approach=geometric").json()["result"]
    assert result["people"] == [] and all("no 2D landmarks" in s["reason"] for s in result["skipped"])


class _Rigid:
    """The box bodies as ``PosableBodies`` with one pose parameter that changes nothing."""

    def __init__(self, estimates) -> None:
        import torch

        self.device = torch.device("cpu")
        self.count, self.dofs = len(estimates), 1
        self.verts = torch.as_tensor(np.array([e.vertices for e in estimates]), dtype=torch.float32)
        self.kp = torch.as_tensor(np.array([e.keypoints for e in estimates]), dtype=torch.float32)

    def __call__(self, delta):
        nothing = 0.0 * delta.sum(-1)[:, None, None]
        return self.verts + nothing, self.kp + nothing

    def params(self, delta):
        return [{"shape": [0.0]} for _ in delta]


class PosableBox(BoxModel):
    def posable(self, estimates):
        return _Rigid(estimates)


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_hybrid_bodies(client: TestClient, poses) -> None:  # noqa: F811
    """Approach C: approach A's (stand-in) bodies, fitted to the ground
    positions and the priors; saved apart from A and B."""
    from backend.api.main import app

    base, selection = _ready(client, ground=True)
    app.state.bodies = BodyService(factory=PosableBox)
    response = client.post(f"{base}/bodies?approach=hybrid&w_upright=0.5&w_stature=2&prompts=none")
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["approach"] == "hybrid" and result["model"]["name"] == "box"
    assert result["settings"]["weights"] == {"reprojection": 1.0, "ground": 1.0, "stature": 2.0, "upright": 0.5,
                                             "pose": 1.0}
    scene = {p["key"] for p in selection["selection"]["people"]}
    assert {p["key"] for p in result["people"]} | {s["key"] for s in result["skipped"]} == scene
    person = result["people"][0]
    assert person["start"]["mode"] in ("contact", "anchored") and person["energy"] <= person["start"]["energy"] + 1e-6
    assert person["placement"]["ground_method"] is not None and person["placement"]["lowest_m"] > -0.05
    # No 2D landmarks of these detections: held to the start's own projection.
    assert any("No usable 2D landmarks" in n for n in person["notes"])
    assert client.get(f"{base}/bodies?approach=hybrid").json()["state"] == "current"
    assert client.get(f"{base}/bodies").json()["state"] == "none"
    glb = client.get(f"{base}/bodies/hybrid.glb").content
    _, meshes, faces = read_glb(glb)
    assert set(meshes) == {p["key"] for p in result["people"]} and faces.shape == (12, 3)
    _check_summaries(result, glb, "hybrid")
    assert client.post(f"{base}/bodies?approach=hybrid&w_upright=-1").status_code == 422
    assert client.post(f"{base}/bodies?approach=hybrid&model=nope").status_code == 422
    assert result["sequence"] is None
    # Neighbouring frames asked for, but the incident has no player tracks:
    # the incident frame alone, and the record says why.
    response = client.post(f"{base}/bodies?approach=hybrid&prompts=none&frames=3")
    assert response.status_code == 200, response.text
    sequence = response.json()["result"]["sequence"]
    assert sequence["used"] is False and sequence["frames"] == 3 and "player tracks" in sequence["reason"]
    assert all(p["sequence"] is None for p in response.json()["result"]["people"])
    assert client.post(f"{base}/bodies?approach=hybrid&frames=9").status_code == 422


def test_a_track_that_follows_the_pitch_but_not_the_calibrations_camera_says_so() -> None:
    from backend.api.body_windows import camera_disagreement, mapping_disagreement, track_mismatch
    from backend.vision.calibration.camera_model import look_at

    track = look_at([40.0, 18.0, 105.0], [30.0, 0.0, 34.0], 1500.0, 1920, 1080)
    assert camera_disagreement(track, track) == pytest.approx(0.0, abs=1e-6)
    h = track.ground_homography()
    assert mapping_disagreement(h, 0.0, track) == pytest.approx(0.0, abs=1e-6)
    tilted = look_at([40.0, 18.0, 105.0], [30.0, 0.0, 30.0], 1500.0, 1920, 1080)
    assert camera_disagreement(tilted, track) > 6.0
    note = track_mismatch(12.0, mapping_disagreement(h, 0.0, track), "track the camera again.")
    assert note.startswith("The calibration's camera is 12 px") and "Save the calibration again" in note
    assert track_mismatch(12.0, 30.0, "track the camera again.").endswith(": track the camera again.")
