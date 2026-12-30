"""Starting the desktop app: one address for the backend and the interface,
and folders of its own."""

from __future__ import annotations

import importlib.util
import os
import socket
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

LAUNCH = Path(__file__).resolve().parents[2] / "deploy" / "desktop" / "launch.py"


@pytest.fixture
def launch():
    spec = importlib.util.spec_from_file_location("desktop_launch", LAUNCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_interface_and_the_backend_are_at_one_address(launch, tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<title>Offside</title>", encoding="utf-8")
    (tmp_path / "script.js").write_text("1", encoding="utf-8")
    with TestClient(launch.build_app(tmp_path)) as client:
        assert "<title>Offside</title>" in client.get("/").text
        assert client.get("/script.js").text == "1"
        assert client.get("/api/features").json()["edition"] == "desktop"
        assert client.get("/api/projects").json() == []
        assert client.get("/api/nowhere").status_code == 404


def test_it_keeps_things_in_its_own_folder_unless_told_otherwise(launch, tmp_path: Path, monkeypatch) -> None:
    given = {k: v for k, v in os.environ.items() if not k.startswith("OFFSIDE_")}
    monkeypatch.setattr(os, "environ", {**given, "OFFSIDE_CACHE_DIR": "elsewhere"})
    launch.set_folders(tmp_path)
    assert os.environ["OFFSIDE_PROJECTS_DIR"] == str(tmp_path / "projects")
    assert os.environ["OFFSIDE_INCIDENTS_DIR"] == str(tmp_path / "incidents")
    assert os.environ["OFFSIDE_MEDIA_ROOTS"].split(os.pathsep)[0] == str(tmp_path / "media")
    assert os.environ["OFFSIDE_CACHE_DIR"] == "elsewhere"


def test_a_port_in_use_is_noticed(launch) -> None:
    with socket.socket() as other:
        other.bind((launch.HOST, 0))
        other.listen()
        port = other.getsockname()[1]
        assert not launch.is_free(port)
    assert launch.is_free(port) and not launch.already_running(port)
