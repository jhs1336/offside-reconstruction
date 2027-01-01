"""Starting the desktop app: one address for the backend and the interface,
folders of its own, and ending it."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api import file_dialog
from backend.api.own_folder import OwnFolder
from backend.api.this_app import ThisApp, is_busy

LAUNCH = Path(__file__).resolve().parents[2] / "deploy" / "desktop" / "launch.py"
sys.path.insert(0, str(LAUNCH.parent))

import launch  # noqa: E402

AT = "http://127.0.0.1:8765"


@pytest.fixture
def interface(tmp_path: Path) -> Path:
    folder = tmp_path / "interface"
    folder.mkdir()
    (folder / "index.html").write_text("<title>Offside</title>", encoding="utf-8")
    (folder / "script.js").write_text("1", encoding="utf-8")
    return folder


@pytest.fixture
def this(tmp_path: Path) -> ThisApp:
    (tmp_path / "home").mkdir()
    return ThisApp(OwnFolder(tmp_path / "home", "offside"), "1.0", tmp_path / "program", "xpu")


def test_the_interface_and_the_backend_are_at_one_address(interface: Path) -> None:
    with TestClient(launch.build_app(interface=interface), base_url=AT) as client:
        page = client.get("/")
        assert "<title>Offside</title>" in page.text and page.headers["x-frame-options"] == "DENY"
        assert client.get("/script.js").text == "1"
        assert client.get("/api/features").json()["edition"] == "desktop"
        assert client.get("/api/projects").json() == []
        assert client.get("/api/nowhere").status_code == 404
        assert client.get("/api/app").status_code == 404  # without the launcher nobody knows


def test_other_pages_get_nothing(interface: Path) -> None:
    with TestClient(launch.build_app(interface=interface), base_url=AT) as client:
        made = client.post("/api/projects", json={"name": "Mine"}).json()
        for headers in ({"Origin": "https://example.com"}, {"Sec-Fetch-Site": "cross-site"}, {"Host": "evil.example:8765"}):
            for method, path in (("GET", "/api/projects"), ("DELETE", f"/api/projects/{made['id']}"), ("GET", "/script.js")):
                answer = client.request(method, path, headers=headers)
                assert answer.status_code == 403 and "Mine" not in answer.text, (headers, path)
        assert [p["name"] for p in client.get("/api/projects", headers={"Sec-Fetch-Site": "same-origin"}).json()] == ["Mine"]


def test_it_keeps_things_in_its_own_folder_unless_told_otherwise(tmp_path: Path, monkeypatch) -> None:
    given = {k: v for k, v in os.environ.items() if not k.startswith("OFFSIDE_")}
    monkeypatch.setattr(os, "environ", {**given, "OFFSIDE_CACHE_DIR": "elsewhere"})
    launch.set_folders(tmp_path)
    assert os.environ["OFFSIDE_PROJECTS_DIR"] == str(tmp_path / "projects")
    assert os.environ["OFFSIDE_INCIDENTS_DIR"] == str(tmp_path / "incidents")
    assert os.environ["OFFSIDE_MEDIA_ROOTS"].split(os.pathsep)[0] == str(tmp_path / "media")
    assert os.environ["OFFSIDE_CACHE_DIR"] == "elsewhere"


def test_a_port_in_use_is_noticed() -> None:
    with socket.socket() as other:
        other.bind((launch.HOST, 0))
        other.listen()
        port = other.getsockname()[1]
        assert launch.listen(port) is None and launch.answers(port)
    ours = launch.listen(port)
    assert ours is not None
    with ours:
        assert launch.listen(port) is None  # nobody else gets it beside us


# --- what the page can ask of the app itself ------------------------------------------


def test_it_says_where_things_are_and_how_much_room_they_take(interface: Path, this: ThisApp) -> None:
    for part, size in (("projects", 300), ("media", 200), ("cache", 70)):
        (this.folder.usual / part).mkdir()
        (this.folder.usual / part / "file").write_bytes(bytes(size))
    with TestClient(launch.build_app(interface=interface, this=this), base_url=AT) as client:
        said = client.get("/api/app").json()
        assert said == {"version": "1.0", "runs_on": "xpu", "folder": str(this.folder.usual), "is_usual": True,
                        "projects_bytes": 500, "cache_bytes": 70, "free_bytes": said["free_bytes"], "busy": False}


def test_another_folder_is_chosen_first_and_gone_to_then(interface: Path, this: ThisApp, tmp_path: Path, monkeypatch) -> None:
    there = tmp_path / "there"
    there.mkdir()
    picked = [there]
    monkeypatch.setattr(file_dialog, "ask", lambda *args: picked[0])
    with TestClient(launch.build_app(interface=interface, this=this), base_url=AT) as client:
        # A folder nobody chose is not gone to, whoever asks.
        assert client.post("/api/app/folder", json={"folder": str(there / "offside")}).status_code == 409
        found = client.post("/api/app/folder/choose").json()
        assert found == {"folder": str(there / "offside"), "how": "move", "bytes": 0}
        assert this.folder.moving_to is None and this.then == "end"
        picked[0] = this.folder.usual
        assert "already" in client.post("/api/app/folder/choose").json()["detail"]
        picked[0] = None
        assert client.post("/api/app/folder/choose").json() is None
        monkeypatch.setattr("backend.api.this_app.is_busy", lambda state: True)
        assert client.post("/api/app/folder", json={"folder": str(there / "offside")}).status_code == 409
        monkeypatch.setattr("backend.api.this_app.is_busy", lambda state: False)
        assert client.post("/api/app/folder", json={"folder": str(there / "offside")}).status_code == 202
    assert this.folder.moving_to == there / "offside" and this.then == "again" and this.stopping.is_set()


def test_it_knows_when_something_runs(interface: Path, this: ThisApp) -> None:
    with TestClient(launch.build_app(interface=interface, this=this), base_url=AT) as client:
        state, go_on = client.app.state, threading.Event()
        assert not is_busy(state)
        for kind, busy in (("reconstruction", True), ("preparation", False)):  # the second is only made ahead of time
            go_on.clear()
            state.jobs.start(kind, "prj", "inc", lambda control: [("Waiting", go_on.wait)], "/")
            assert is_busy(state) == busy
            go_on.set()
            until = time.monotonic() + 5
            while any(j.active for j in state.jobs.list()) and time.monotonic() < until:
                time.sleep(0.01)
        assert not is_busy(state)


# --- all of it ------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows has programs without a console")
def test_it_starts_again_without_a_console_as_it_was(tmp_path: Path) -> None:
    """The installed app has none. The new process must see that as well, or it prints into nothing and ends. And it must
    not go by the folders of this one: they may have been moved in between."""
    probe, said = tmp_path / "probe.py", tmp_path / "said.txt"
    probe.write_text(f"import os, sys, pathlib\nprint('x') if sys.__stdout__ else None\n"
                     f"pathlib.Path({str(said)!r}).write_text(f'{{sys.__stdout__ is None}} {{sys.argv[1:]}} {{sorted(k for k in os.environ if k.startswith(\"OFFSIDE_\"))}}')",
                     encoding="utf-8")
    code = f"import sys; sys.path.insert(0, {str(LAUNCH.parent)!r}); import launch; launch.__file__ = {str(probe)!r}; launch.set_folders(launch.Path('old')); launch.start_again(8770, True)"
    env = {k: v for k, v in os.environ.items() if not k.startswith("OFFSIDE_")}
    subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")), "-c", code], env={**env, "OFFSIDE_CACHE_DIR": "mine"}).wait(timeout=30)
    until = time.monotonic() + 20
    while not said.is_file() and time.monotonic() < until:
        time.sleep(0.1)
    time.sleep(0.1)
    assert said.read_text(encoding="utf-8") == "True ['--no-browser', '--port', '8770', '--set-up'] ['OFFSIDE_CACHE_DIR']"


def _run(tmp_path: Path, *args: str) -> subprocess.Popen:
    env = {k: v for k, v in os.environ.items() if not k.startswith("OFFSIDE_")}
    return subprocess.Popen([sys.executable, str(LAUNCH), "--no-browser", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, env={**env, "LOCALAPPDATA": str(tmp_path), "XDG_DATA_HOME": str(tmp_path)})


def _get(port: int, path: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as answer:
            return answer.status, answer.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


@pytest.mark.skipif(not (launch.INTERFACE / "index.html").is_file(), reason="pnpm build --mode desktop has not been run")
def test_it_starts_once_and_ends_when_it_is_asked(tmp_path: Path) -> None:
    with socket.socket() as s:
        s.bind((launch.HOST, 0))
        port = s.getsockname()[1]
    first = _run(tmp_path, "--port", str(port))
    try:
        until = time.monotonic() + 60
        seen = set()
        while time.monotonic() < until and first.poll() is None:
            if launch.answers(port):
                status, text = _get(port, "/api/features")
                seen.add(status)
                if status == 200:
                    break
            time.sleep(0.05)
        assert json.loads(text)["edition"] == "desktop"
        assert seen == {200, 503}  # the page that says it starts was there first
        second = _run(tmp_path, "--port", str(port + 1))
        assert f"running already: http://127.0.0.1:{port}/" in second.communicate(timeout=30)[0] and second.returncode == 0
        # A page that stays open does not keep it from ending.
        line = urllib.request.urlopen(f"http://127.0.0.1:{port}/api/app/open", timeout=10)
        assert line.readline().startswith(b": here")
        ending = _run(tmp_path, "--stop")
        assert ending.wait(timeout=30) == 0
        line.close()
        assert first.wait(timeout=10) == 0
        assert not launch.answers(port)
    finally:
        first.kill()
        first.communicate()
