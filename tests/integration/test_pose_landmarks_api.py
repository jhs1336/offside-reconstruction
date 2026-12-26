"""Pose-landmarks API: every detected person's body landmarks in the
incident frame, keyed by detection ID, each checked against its detection,
and staleness when the detections change. A fake pose model draws an
upright Halpe-26 skeleton down the middle of each box, over the teams
test's synthetic video."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.pose_landmarks import LandmarkService
from backend.vision.pose.estimators import MODELS, PoseModel
from backend.vision.pose.landmarks import INDEX, LANDMARKS

from tests.integration.test_teams_api import FFMPEG, PEOPLE, _incident, client  # noqa: F401  (fixture)


class UprightSkeleton(PoseModel):
    """A Halpe-26 skeleton from the top of each box to its bottom."""

    def __init__(self, name: str) -> None:
        super().__init__(MODELS[name])

    def load(self) -> None:
        self._device_name = "cpu"

    def estimate(self, image_rgb, boxes) -> np.ndarray:
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        out = np.zeros((len(boxes), 26, 3))
        for k, (x0, y0, x1, y1) in enumerate(boxes):
            out[k, :, 0] = (x0 + x1) / 2
            out[k, :, 1] = np.linspace(y0 + 1, y1 - 1, 26)
            out[k, :, 2] = 0.9
        return out


@pytest.fixture
def landmarks(client: TestClient):  # noqa: F811
    service = LandmarkService(factory=UprightSkeleton)
    client.app.state.pose_landmarks = service
    return service


def test_models_are_listed_default_first() -> None:
    from backend.api.main import app

    with TestClient(app) as c:
        models = c.get("/api/pose/models").json()
    assert models[0]["default"] and models[0]["name"] == "rtmpose-l-halpe26" and models[0]["missing"] == []
    coco = next(m for m in models if m["name"] == "vitpose++-h")
    assert "left_heel" in coco["missing"] and "head_top" in coco["missing"] and "neck" not in coco["missing"]


def test_unknown_incident_and_model(client: TestClient, landmarks) -> None:  # noqa: F811
    assert client.post("/api/incidents/inc_" + "0" * 32 + "/pose-landmarks").status_code == 404


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_landmarks_need_detections_are_keyed_by_detection_and_go_stale(client: TestClient, landmarks) -> None:  # noqa: F811
    incident, _ = _incident(client)
    base = f"/api/incidents/{incident['id']}"
    url = f"{base}/pose-landmarks"
    assert client.get(url).json() == {"state": "none", "record": None}
    assert client.post(url).status_code == 409  # no detections
    assert client.post(f"{url}?model=nope").status_code == 422
    detections = client.post(f"{base}/detection").json()["result"]["detections"]
    response = client.post(url)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["model"]["name"] == "rtmpose-l-halpe26" and result["model"]["landmarks"] == list(LANDMARKS)
    people = {d["id"] for d in detections if d["class_name"] != "ball"}
    assert {p["id"] for p in result["people"]} == people and len(people) == len(PEOPLE)
    first = result["people"][0]
    assert len(first["points"]) == len(LANDMARKS) and first["seen"] == len(LANDMARKS)
    assert first["association"]["on_person"] == 1.0 and first["association"]["status"] in ("clear", "crowded")
    box = next(d["box"] for d in detections if d["id"] == first["id"])
    assert first["points"][INDEX["nose"]][1] == pytest.approx(box["y_min"] + 1, abs=0.05)  # Halpe 0
    assert client.get(url).json()["state"] == "current"
    # Someone's role moves nobody.
    assert client.put(f"{base}/detection/detections/det_000/role", json={"class_name": "referee"}).status_code == 200
    assert client.get(url).json()["state"] == "current"
    # Detecting again and finding the same leaves everything made from it as it is.
    assert client.post(f"{base}/detection").status_code == 200
    assert client.get(url).json()["state"] == "current"
    client.detector.shift = 1.0  # type: ignore[attr-defined]
    assert client.post(f"{base}/detection").status_code == 200
    assert client.get(url).json()["state"] == "stale"
