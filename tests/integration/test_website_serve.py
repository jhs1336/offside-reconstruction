"""The website's backend answers one visitor, and none after them."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.features import EDITIONS
from backend.api.main import create_app

SERVE = Path(__file__).resolve().parents[2] / "deploy" / "website" / "serve.py"


@pytest.fixture
def serve(monkeypatch):
    spec = importlib.util.spec_from_file_location("website_serve", SERVE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "LEAVE_AFTER_S", 0)
    return module


def _of(session: str) -> dict[str, str]:
    return {"x-modal-server-session-id": session}


def test_another_visitor_sees_nothing_of_the_first(serve) -> None:
    left = []
    with TestClient(serve.OneVisitor(create_app(EDITIONS["website"]), lambda: left.append(True))) as client:
        assert client.post("/api/projects", json={"name": "Mine"}, headers=_of("first")).status_code == 201
        assert [p["name"] for p in client.get("/api/projects", headers=_of("first")).json()] == ["Mine"]
        assert not left

        other = client.get("/api/projects", headers=_of("second"))
        assert other.status_code == 503 and "Mine" not in other.text
        # On its way out it answers nobody, and it leaves once.
        assert client.get("/api/projects", headers=_of("first")).status_code == 503
        assert client.get("/api/projects", headers=_of("second")).status_code == 503
        assert left == [True]


def test_without_a_session_there_is_no_answer(serve) -> None:
    left = []
    with TestClient(serve.OneVisitor(create_app(EDITIONS["website"]), lambda: left.append(True))) as client:
        assert client.get("/api/projects").status_code == 403
        assert client.get("/api/projects", headers=_of("first")).json() == []
    assert not left
