from __future__ import annotations

import os
from pathlib import Path

import pytest

from backend.api import files


def test_waits_for_whoever_has_it_open_but_not_for_ever(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real, refused = os.replace, []

    def busy(source, target):
        if len(refused) < 3:
            refused.append(1)
            raise PermissionError(5, "Access is denied")
        real(source, target)

    monkeypatch.setattr(files.os, "replace", busy)
    source, target = tmp_path / "new", tmp_path / "kept"
    source.write_text("new")
    target.write_text("old")
    files.move_into_place(source, target)
    assert target.read_text() == "new" and not source.exists() and len(refused) == 3

    refused.clear()
    source.write_text("newer")
    with pytest.raises(PermissionError):
        files.move_into_place(source, target, patience_s=0)
    assert target.read_text() == "new" and source.exists()
