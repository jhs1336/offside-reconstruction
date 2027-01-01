"""What each change asks of the models again, through the API: stand-in models
behind the real cache count what they are given. Over the teams test's
synthetic video (four red and four blue players, a referee)."""

from __future__ import annotations

import dataclasses
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api import bodies, cached_models, detection_service, pose_landmarks
from backend.api.main import app
from backend.vision.detection.detector import pretrained_settings
from backend.vision.ground_positions import networks
from backend.vision.reconstruction.parts import VertexParts
from tests.integration.test_bodies_api import PosableBox
from tests.integration.test_ground_positions_api import FeetAtBottom, _points
from tests.integration.test_pose_landmarks_api import UprightSkeleton
from tests.integration.test_teams_api import FFMPEG, KitDetector, _incident

pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")


class Models:
    """The stand-ins, and how many pictures or people each was asked about."""

    def __init__(self) -> None:
        self.asked: Counter[str] = Counter()
        self.shift = 0.0

    def since(self) -> dict[str, int]:
        """What was asked since the last time this was."""
        out, self.asked = {k: n for k, n in self.asked.items() if n}, Counter()
        return out


@pytest.fixture
def models(monkeypatch: pytest.MonkeyPatch) -> Models:
    seen = Models()

    class People(KitDetector):
        def detect(self, image_rgb, pitch=None):
            seen.asked["people"] += 1
            self.shift = seen.shift
            return super().detect(image_rgb, pitch)

    class Feet(FeetAtBottom):
        def estimate(self, image_rgb, boxes):
            seen.asked["keypoints"] += 1
            return super().estimate(image_rgb, boxes)

    class Landmarks(UprightSkeleton):
        def estimate(self, image_rgb, boxes):
            seen.asked["landmarks"] += 1
            return super().estimate(image_rgb, boxes)

    class Bodies(PosableBox):
        def load(self):
            seen.asked["body model loaded"] += self.faces is None
            super().load()

        def estimate(self, image_rgb, intrinsics, requests, settings, progress=None):
            seen.asked["bodies"] += len(requests)
            return super().estimate(image_rgb, intrinsics, requests, settings, progress)

        def posable(self, estimates):
            seen.asked["fits"] += len(estimates)
            return super().posable(estimates)

        def vertex_parts(self, like):
            seen.asked["parts"] += 1
            return VertexParts(np.zeros(8, np.int64), np.ones(8, np.int64), np.zeros(8))

    # Whichever models are on this computer, or none: these have weights of their own, which never change.
    monkeypatch.setattr(cached_models, "weights_version", lambda path: ("stand-in", 1, 1))
    monkeypatch.setattr(bodies, "body_model_key", lambda variant: f"stand-in {variant}")
    monkeypatch.setattr(detection_service, "people_detector_key", lambda settings: "stand-in people")
    settings = dataclasses.replace(pretrained_settings(), kit_check=None)
    monkeypatch.setattr(detection_service, "default_settings", lambda: settings)
    # In the place of the app's own models, so that the services put the cache before them.
    monkeypatch.setattr(detection_service, "_default_factory", People)
    monkeypatch.setattr(pose_landmarks, "load_model", Landmarks)
    monkeypatch.setattr(bodies, "SamBodyEstimator", Bodies)
    network = networks.NETWORKS[networks.RTMPOSE]
    monkeypatch.setitem(networks.NETWORKS, networks.RTMPOSE, dataclasses.replace(network, factory=Feet))
    monkeypatch.delenv(networks.SWITCH, raising=False)
    return seen


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    media = tmp_path / "media"
    media.mkdir()
    monkeypatch.setenv("OFFSIDE_MEDIA_ROOTS", str(media))
    monkeypatch.setenv("OFFSIDE_INCIDENTS_DIR", str(tmp_path / "incidents"))
    return media


class Backend:
    """One life of the backend, over the same folders."""

    def __init__(self, media: Path) -> None:
        self.client = TestClient(app)
        self.client.media_root = media  # type: ignore[attr-defined]

    def __enter__(self) -> Backend:
        self.client.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        self.client.__exit__(*exc)

    def ask(self, method: str, path: str, body=None) -> dict:
        response = self.client.request(method, f"{self.base}{path}", json=body)
        assert response.status_code == 200, response.text
        return response.json()

    def states(self) -> dict[str, str]:
        return {s["id"]: s["state"] for s in self.ask("GET", "/pipeline")["stages"]}

    def make(self) -> dict:
        """Everything of the frame that is missing or out of date, as the app does."""
        for stage, path in (("people", "/detection"), ("teams", "/teams"), ("feet", "/ground-positions"),
                            ("landmarks", "/pose-landmarks"), ("bodies", "/bodies?approach=hybrid")):
            if self.states()[stage] in ("missing", "outdated"):
                self.ask("POST", path)
        return self.ask("GET", "/bodies?approach=hybrid")["record"]


@pytest.fixture
def backend(models: Models, folders: Path):
    """A finished incident."""
    with Backend(folders) as made:
        made.base = f"/api/incidents/{_incident(made.client)[0]['id']}"
        made.ask("PUT", "/calibration", {"points": _points()})
        made.make()
        made.ask("PUT", "/selection/attack/team", {"team": 0})
        made.ask("PUT", "/selection/attack/direction", {"direction": "right"})
        people = len(made.ask("GET", "/selection")["selection"]["people"])
        assert models.since() == {"people": 1, "keypoints": 1, "landmarks": 1, "body model loaded": 1, "bodies": people,
                                  "fits": people, "parts": 1} and people == 9
        yield made


def _same_people(a: dict, b: dict) -> None:
    assert a["result"]["people"] == b["result"]["people"] and a["result"]["skipped"] == b["result"]["skipped"]


def test_opened_again_nothing_is_worked_out_again(backend: Backend, models: Models, folders: Path) -> None:
    before = {path: backend.ask("GET", path) for path in ("/bodies?approach=hybrid", "/scene", "/offside")}
    base = backend.base
    backend.client.__exit__(None, None, None)
    with Backend(folders) as again:
        again.base = base
        video = again.client.post("/api/videos", json={"source": {"kind": "local_path", "path": str(folders / "clip.mkv")}})
        assert video.json()["status"] == "ready"  # its frames were timed before
        assert {path: again.ask("GET", path) for path in before} == before
        used = {s["stage"]: (s["hits"], s["misses"]) for s in again.client.get("/api/cache").json()["stages"]}
        assert used["scene"] == (1, 0)
        assert again.states()["bodies"] == "done" and models.since() == {}
        # Even asked for by name, the models have said it all before.
        for path in ("/detection", "/ground-positions", "/pose-landmarks", "/bodies?approach=hybrid"):
            again.ask("POST", path)
        assert models.since() == {}
        _same_people(again.ask("GET", "/bodies?approach=hybrid")["record"], before["/bodies?approach=hybrid"]["record"])
    backend.client.__enter__()


def test_what_the_user_decides_asks_nothing_of_a_model(backend: Backend, models: Models) -> None:
    key = backend.ask("GET", "/selection")["selection"]["people"][0]["key"]
    for method, path, body in (
            ("PUT", "/offside/boundary", {"x_m": 60.0}), ("PUT", "/offside/boundary", {"x_m": 61.5}),
            ("DELETE", "/offside/boundary", None), ("PUT", f"/teams/members/{key}", {"team": 1}),
            ("PUT", "/selection/attack/team", {"team": 1}), ("PUT", "/selection/ball", {"image": [240, 139]}),
            ("PUT", f"/selection/members/{key}/role", {"role": "attacker"})):
        before = backend.ask("GET", "/scene")
        backend.ask(method, path, body)
        after = backend.ask("GET", "/scene")
        assert after["scene"] != before["scene"], path  # it shows
        states = backend.states()
        assert {states[s] for s in ("people", "teams", "feet", "landmarks", "bodies")} == {"done"}, (path, states)
        assert models.since() == {}, path


def test_a_corrected_role_fits_one_person_and_undone_none(backend: Backend, models: Models) -> None:
    first = backend.make()
    role = "/detection/detections/det_002/role"
    backend.ask("PUT", role, {"class_name": "goalkeeper"})
    states = backend.states()
    assert states["bodies"] == states["teams"] == "outdated" and states["feet"] == states["landmarks"] == "done"
    changed = backend.make()
    # How tall they probably are changed; what the picture shows of them did not.
    assert models.since() == {"fits": 1}
    others = [[p for p in r["result"]["people"] if p["key"] != "det_002"] for r in (first, changed)]
    assert others[0] == others[1] and len(others[0]) == len(first["result"]["people"]) - 1
    backend.ask("DELETE", role)
    _same_people(backend.make(), first)
    assert models.since() == {}


def test_a_corrected_pitch_finds_no_one_again(backend: Backend, models: Models) -> None:
    first = backend.make()
    backend.ask("PUT", "/calibration", {"points": _points()[1:]})
    states = backend.states()
    assert states["feet"] == states["bodies"] == "outdated"
    assert states["people"] == states["teams"] == states["landmarks"] == "done"
    backend.make()
    asked = models.since()
    # Seen through another lens the bodies differ; who is where in the picture does not.
    assert set(asked) <= {"bodies", "fits"} and asked["fits"] > 0
    backend.ask("PUT", "/calibration", {"points": _points()})
    _same_people(backend.make(), first)
    assert models.since() == {}


def test_other_people_are_looked_at_and_the_same_again_are_not(backend: Backend, models: Models) -> None:
    models.shift = 1.0
    backend.client.delete("/api/cache?stage=people")  # as a new detector would
    backend.ask("POST", "/detection")
    states = backend.states()
    assert states["feet"] == states["landmarks"] == states["bodies"] == "outdated"
    backend.make()
    asked = models.since()
    assert asked == {"people": 1, "keypoints": 1, "landmarks": 1, "bodies": 9, "fits": 9}
    made = backend.make()["created_at"]
    backend.ask("POST", "/detection")
    assert backend.states()["bodies"] == "done" and backend.make()["created_at"] == made and models.since() == {}


def test_without_the_cache_everything_still_works(models: Models, folders: Path, monkeypatch: pytest.MonkeyPatch,
                                                  _own_data: Path) -> None:
    monkeypatch.setenv("OFFSIDE_CACHE_GB", "0")
    with Backend(folders) as plain:
        plain.base = f"/api/incidents/{_incident(plain.client)[0]['id']}"
        plain.ask("PUT", "/calibration", {"points": _points()})
        first = plain.make()
        assert models.since()["bodies"] == 9
        plain.ask("POST", "/bodies?approach=hybrid")
        assert models.since() == {"bodies": 9, "fits": 9, "parts": 1}
        _same_people(plain.ask("GET", "/bodies?approach=hybrid")["record"], first)
        assert plain.client.get("/api/cache").json() == {"on": False, "size_bytes": 0, "limit_bytes": 0, "stages": []}
    assert not (_own_data / "cache").exists()


def test_the_cache_says_what_it_keeps_and_can_be_emptied(backend: Backend, models: Models) -> None:
    use = backend.client.get("/api/cache").json()
    kept = {s["stage"]: s["entries"] for s in use["stages"]}
    assert use["on"] and kept["people"] == 1 and kept["fit"] == 9 and use["size_bytes"] == sum(
        s["size_bytes"] for s in use["stages"])
    scene = backend.ask("GET", "/scene")
    assert {s["stage"]: s["entries"] for s in backend.client.delete("/api/cache?stage=fit").json()["stages"]}["fit"] == 0
    assert backend.client.delete("/api/cache").json()["size_bytes"] == 0
    # What is saved with the incident is still there.
    assert backend.ask("GET", "/scene") == scene and backend.states()["bodies"] == "done" and models.since() == {}
