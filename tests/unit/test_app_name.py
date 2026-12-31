"""The app's name is in one file, and nowhere else in the app."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from backend import app_name
from backend.api.features import EDITIONS

ROOT = Path(__file__).resolve().parents[2]
#: The name until there is a real one: what was written before the file was there.
PLACEHOLDER = "Offside Reconstruction"
FOLDERS = ("backend", "deploy", "apps/web")
KINDS = {".py", ".ts", ".tsx", ".jsonc", ".html"}
#: Made by tools, or by others.
NOT_OURS = {"node_modules", "dist", "demos", ".wrangler", ".vite", "__pycache__", "media"}


def _code():
    for start in FOLDERS:
        for folder, folders, files in os.walk(ROOT / start):
            folders[:] = [f for f in folders if f not in NOT_OURS]
            yield from (Path(folder, name) for name in files if Path(name).suffix in KINDS)


def test_the_id_can_be_a_folder_a_file_and_an_address() -> None:
    assert re.fullmatch(r"[a-z][a-z0-9-]{1,30}", app_name.ID)
    assert app_name.NAME.strip() == app_name.NAME != ""


def test_it_is_written_nowhere_else() -> None:
    names = {app_name.NAME, PLACEHOLDER}
    code = list(_code())
    assert len(code) > 300  # it did look
    found = [str(path.relative_to(ROOT)) for path in code
             if any(name in path.read_text(encoding="utf-8", errors="ignore") for name in names)]
    assert found == []


def test_the_readme_goes_by_it() -> None:
    assert (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0] == f"# {app_name.NAME}"


def test_the_interface_knows_what_the_website_offers_before_any_backend_runs() -> None:
    told = json.loads((ROOT / "apps/web/src/site/offers.json").read_text(encoding="utf-8"))
    assert told == EDITIONS["website"].model_dump()
