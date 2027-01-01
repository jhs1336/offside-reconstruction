"""A newer version of the app opens what an older one made.

``tests/kept/`` has one file for each version that was released: the app's
folder with a finished project in it, the same project exported, and what the
app said of it then. Every version since has to open both, with everything the
user did still there. To add the one that is about to be released:

    $env:OFFSIDE_KEEP_VERSION = "1.0"
    uv run --no-sync pytest tests/integration/test_older_projects.py --basetemp C:/Users/Public/offside-kept

The basetemp keeps the name of whoever does it out of the file, as saved
projects have full paths in them. The picture is a drawn one.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.bodies import BodyService
from backend.api.detection_service import DetectionService
from backend.api.ground_positions import PoseService
from backend.api.main import app
from backend.api.own_folder import PARTS
from backend.api.player_tracking import PlayerTrackingService
from backend.api.pose_landmarks import LandmarkService
from tests.integration.test_bodies_api import PosableBox
from tests.integration.test_ground_positions_api import FeetAtBottom
from tests.integration.test_pose_landmarks_api import UprightSkeleton
from tests.integration.test_project_storage_api import _reconstructed
from tests.integration.test_teams_api import FFMPEG, KitDetector, _incident

pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
KEPT = Path(__file__).resolve().parents[1] / "kept"
KEEP = os.environ.get("OFFSIDE_KEEP_VERSION")
VERSIONS = sorted(p.stem for p in KEPT.glob("*.zip"))
#: What was asked of it then and is asked of it now.
PARTS_OF_IT = ("calibration", "detection", "selection", "workspace", "offside", "bodies?approach=hybrid", "scene", "pipeline",
               "quality", "verdict", "offside/history", "thumbnail?size=320", "frame")


@contextmanager
def _at(home: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """The app with its things in this folder, as the desktop app has them."""
    for part in PARTS:
        monkeypatch.setenv("OFFSIDE_MEDIA_ROOTS" if part == "media" else f"OFFSIDE_{part.upper()}_DIR", str(home / part))
    (home / "media").mkdir(parents=True, exist_ok=True)
    with TestClient(app) as client:
        client.media_root = home / "media"
        client.detector = detector = KitDetector()
        client.app.state.detection = DetectionService(lambda: detector, roles=lambda: True)
        client.app.state.poses = feet = PoseService(factory=FeetAtBottom)
        client.app.state.player_tracking = PlayerTrackingService(detector=lambda: detector, poses=feet)
        client.app.state.bodies = BodyService(factory=PosableBox)
        client.app.state.pose_landmarks = LandmarkService(factory=UprightSkeleton)
        yield client


def _said(client: TestClient, incident: str) -> dict:
    """What the user made, and what the app told them."""
    base = f"/api/incidents/{incident}"
    for part in PARTS_OF_IT:
        assert client.get(f"{base}/{part}").status_code == 200, part
    history = client.get(f"{base}/offside/history").json()
    scene = client.get(f"{base}/scene").json()["scene"]
    assert client.get(scene["bodies"]["mesh_url"]).content[:4] == b"glTF"
    assert all(s["state"] != "failed" for s in client.get(f"{base}/pipeline").json()["stages"])
    return {
        "names": client.get(f"{base}/workspace").json()["names"],
        "decision": client.get(f"{base}/verdict").json()["verdict"]["decision"],
        "people": sorted(p["key"] for p in client.get(f"{base}/selection").json()["selection"]["people"]),
        "changes": [a["changes"] for a in history],
        "earlier answers": [
            {"line": result["line"]["goal_distance_m"], "margins": {a["key"]: a["margin_m"] for a in result["attackers"]}}
            for earlier in history[1:]
            for result in [client.get(f"{base}/offside/history/{earlier['number']}").json()["result"]]],
    }


@pytest.mark.skipif(KEEP is None, reason="only to keep a version: OFFSIDE_KEEP_VERSION")
def test_keep_this_version(tmp_path: Path, monkeypatch) -> None:
    home, out = tmp_path / "offside", io.BytesIO()
    with _at(home, monkeypatch) as client:
        incident, _ = _incident(client)
        for picture in client.media_root.glob("*.png"):
            picture.unlink()
        url, base = _reconstructed(client, incident), f"/api/incidents/{incident['id']}"
        assert client.post(f"{base}/teams").status_code == 200
        client.patch(f"{base}/workspace", json={"names": {"det_001": "Müller", "team0": "Bayern"}, "confirmed": 5})
        client.patch(url, json={"name": "Final, second half"})
        client.get(f"{base}/scene")
        answer = client.get(f"{base}/offside").json()["result"]
        line, about = answer["line"], answer["attackers"][0]["key"]
        assert client.put(f"{base}/offside/boundary", json={"x_m": round(line["world_x_m"] + 1, 2)}).status_code == 200
        client.get(f"{base}/scene")
        assert client.put(f"{base}/verdict", json={"decision": "onside", "about": about,
                                                            "note": "Level with the last defender"}).status_code == 200
        said = {"incident": incident["id"], "project": url.rsplit("/", 1)[1], **_said(client, incident["id"])}
        exported = client.get(f"{url}/export?video=true").content
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("said.json", json.dumps(said, indent=1, ensure_ascii=False))
        archive.writestr("project.offside.zip", exported)
        for part in PARTS[:-1]:  # the cache belongs to no project
            for path in sorted((home / part).rglob("*")):
                if path.is_file():
                    archive.write(path, f"home/{part}/{path.relative_to(home / part).as_posix()}")
    with zipfile.ZipFile(out) as archive:
        mine = Path.home().name.encode()
        assert not [n for n in archive.namelist() if mine in archive.read(n)], "Use --basetemp: see the top of this file."
    KEPT.mkdir(exist_ok=True)
    (KEPT / f"{KEEP}.zip").write_bytes(out.getvalue())


@pytest.fixture
def kept(request, tmp_path: Path) -> tuple[Path, dict, bytes]:
    with zipfile.ZipFile(KEPT / f"{request.param}.zip") as archive:
        archive.extractall(tmp_path)
    return tmp_path / "home", json.loads((tmp_path / "said.json").read_text(encoding="utf-8")), (tmp_path / "project.offside.zip").read_bytes()


@pytest.mark.parametrize("kept", VERSIONS, indirect=True)
def test_an_older_folder_opens_with_everything_in_it(kept, monkeypatch) -> None:
    home, said, _ = kept
    incident, project = said.pop("incident"), said.pop("project")
    for _ in range(2):  # also once it has been brought up to date
        with _at(home, monkeypatch) as client:
            assert [p["name"] for p in client.get("/api/projects").json()] == ["Final, second half"]
            assert _said(client, incident) == said
            assert client.get(f"/api/projects/{project}").status_code == 200
            # Its video is found by what is in it: the folder is not where it was.
            assert client.post(f"/api/incidents/{incident}/open").status_code == 200


@pytest.mark.parametrize("kept", VERSIONS, indirect=True)
def test_an_older_export_comes_in_whole(kept, tmp_path: Path, monkeypatch) -> None:
    _, said, exported = kept
    incident, _ = said.pop("incident"), said.pop("project")
    with _at(tmp_path / "new", monkeypatch) as client:
        made = client.post("/api/projects/import", files={"file": ("x.offside.zip", exported)}).json()
        assert made["left_out"] == [] and made["video_found"] and made["incident_id"] == incident
        assert _said(client, incident) == said


def test_what_is_worked_on_can_still_be_changed_afterwards(tmp_path: Path, monkeypatch) -> None:
    """The newest kept version, and the same changes a user would make next."""
    if not VERSIONS:
        pytest.skip("No version has been kept yet.")
    with zipfile.ZipFile(KEPT / f"{VERSIONS[-1]}.zip") as archive:
        archive.extractall(tmp_path)
    incident = json.loads((tmp_path / "said.json").read_text(encoding="utf-8"))["incident"]
    with _at(tmp_path / "home", monkeypatch) as client:
        base = f"/api/incidents/{incident}"
        before = client.get(f"{base}/offside/history").json()
        line = client.get(f"{base}/offside").json()["result"]["line"]
        assert client.put(f"{base}/offside/boundary", json={"x_m": round(line["world_x_m"] + 1, 2)}).status_code == 200
        client.get(f"{base}/scene")
        now, *earlier = client.get(f"{base}/offside/history").json()
        assert now["current"] and abs(now["line_goal_distance_m"] - before[0]["line_goal_distance_m"]) == pytest.approx(1, abs=0.02)
        assert earlier[-1] == before[-1]
        assert client.patch(f"{base}/workspace", json={"names": {"det_002": "Kane"}}).json()["names"]["det_001"] == "Müller"
    shutil.rmtree(tmp_path / "home")
