"""What the website's parts each have to know is the same in all of them: they
run in three places, and none can read the others' files."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

from backend import app_name
from backend.api import uploads

ROOT = Path(__file__).resolve().parents[2]
WEBSITE = ROOT / "deploy" / "website"


def _worker() -> dict:
    text = (WEBSITE / "worker" / "wrangler.jsonc").read_text(encoding="utf-8")
    return json.loads(re.sub(r"^\s*//.*$", "", text, flags=re.MULTILINE))


def test_the_worker_goes_by_the_apps_id() -> None:
    assert _worker()["name"] == app_name.ID


def test_there_are_as_many_places_as_containers() -> None:
    there = re.search(r"^MOST_VISITORS = (\d+)$", (WEBSITE / "modal_app.py").read_text(encoding="utf-8"), re.MULTILINE)
    assert _worker()["vars"]["MOST_VISITORS"] == int(there[1])


def test_a_second_costs_what_it_was_measured_with() -> None:
    spec = importlib.util.spec_from_file_location("website_measure", WEBSITE / "measure.py")
    measure = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(measure)
    # Whichever GPU it is, never less than it costs.
    assert _worker()["vars"]["DOLLARS_A_SECOND"] == pytest.approx(max(measure.PRICES.values()), abs=1e-6)


def test_the_backends_answers_reach_the_worker_first() -> None:
    """A path that is not in this list would be looked for among the files."""
    assert {"/api/*", "/door", "/door/*"} <= set(_worker()["assets"]["run_worker_first"])


def test_the_parts_the_interface_sends_are_taken() -> None:
    sent = re.search(r"const PART = (\d+) << 20;", (ROOT / "apps/web/src/site/upload.ts").read_text(encoding="utf-8"))
    assert int(sent[1]) << 20 <= uploads.LARGEST_PART


def test_demos_are_filed_the_way_the_interface_asks() -> None:
    spec = importlib.util.spec_from_file_location("website_demos", WEBSITE / "demos.py")
    demos = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demos)
    # The same cases as in apps/web/src/site/demos.test.ts.
    assert demos.same_question("/api/x?b=2&a=1&t=9") == "/api/x?a=1&b=2"
    assert demos.same_question("/api/x?v=1") == "/api/x"
    assert demos.same_question("/api/x") == "/api/x"
