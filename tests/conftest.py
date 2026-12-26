"""Every test keeps its own projects, videos and cache: none reads or writes
those in ``data/``."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _own_data(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path_factory.mktemp("data")
    for name in ("PROJECTS", "VIDEOS", "CACHE"):
        monkeypatch.setenv(f"OFFSIDE_{name}_DIR", str(root / name.lower()))
    return root
