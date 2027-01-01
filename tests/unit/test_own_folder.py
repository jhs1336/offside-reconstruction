"""The desktop app's folder: where it is, moving it without ever losing any of it, and what goes when the app does."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from backend.api import own_folder
from backend.api.own_folder import PARTS, CannotMove, OwnFolder

ROOT = Path(__file__).resolve().parents[2]


def _filled(folder: Path) -> dict[str, bytes]:
    for part in PARTS:
        (folder / part / "deeper").mkdir(parents=True)
        (folder / part / "deeper" / "file.bin").write_bytes(part.encode() * 500)
    (folder / "projects" / "projects.db").write_bytes(b"the database")
    return _files(folder)


def _files(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for part in PARTS for p in (folder / part).rglob("*") if p.is_file()}


@pytest.fixture
def own(tmp_path: Path) -> OwnFolder:
    return OwnFolder(tmp_path / "usual", "offside")


@pytest.fixture(params=[True, False], ids=["same drive", "another drive"])
def same_drive(request, monkeypatch) -> bool:
    monkeypatch.setattr(OwnFolder, "_same_drive", lambda self, to: request.param)
    return request.param


def test_it_is_moved_whole(own: OwnFolder, tmp_path: Path, same_drive: bool) -> None:
    before, heard = _filled(own.usual), []
    (own.usual / "settings.json").write_text("{}", encoding="utf-8")
    picked = tmp_path / "big drive"
    picked.mkdir()
    place = own.place_in(picked)
    assert (place.folder, place.how) == (picked / "offside", "move")
    assert list(picked.iterdir()) == []  # looking leaves nothing behind
    own.go_to(place)
    assert own.folder == own.usual  # not before it has been done
    own.move(lambda done, total: heard.append((done, total)))
    assert own.folder == picked / "offside" and own.moving_to is None
    assert _files(own.folder) == before and _files(own.usual) == {}
    assert not (own.folder / own_folder.UNFINISHED).exists()
    if not same_drive:
        assert heard[0][0] == 0 and heard[-1][0] == heard[-1][1] == sum(map(len, before.values()))
    # And back: the usual folder itself is not picked apart from what else is in it.
    own.go_to(own.place_in(own.usual.parent / "usual" if own.usual.name == "offside" else own.usual))
    own.move()
    assert _files(own.folder) == before


def test_a_move_that_fails_changes_nothing(own: OwnFolder, tmp_path: Path, same_drive: bool, monkeypatch) -> None:
    before = _filled(own.usual)
    picked = tmp_path / "elsewhere"
    picked.mkdir()
    own.go_to(own.place_in(picked))
    done = []

    def fails(usual, at):
        def act(*args, **kwargs):
            done.append(args)
            if len(done) == at:
                raise OSError(28, "No space left on device")
            return usual(*args, **kwargs)
        return act

    monkeypatch.setattr(own_folder.os, "rename", fails(os.rename, 3)) if same_drive else \
        monkeypatch.setattr(own_folder.shutil, "copy2", fails(shutil.copy2, 3))
    with pytest.raises(CannotMove, match="No space left on device"):
        own.move()
    assert own.folder == own.usual and own.moving_to is None
    assert _files(own.usual) == before and _files(picked / "offside") == {}


def test_a_move_that_was_cut_off_goes_on(own: OwnFolder, tmp_path: Path, same_drive: bool) -> None:
    before = _filled(own.usual)
    picked = tmp_path / "elsewhere"
    picked.mkdir()
    own.go_to(own.place_in(picked))
    to = picked / "offside"
    # As it is when the power fails in the middle.
    to.mkdir()
    if same_drive:
        os.rename(own.usual / "incidents", to / "incidents")
    else:
        (to / ".moving" / "incidents").mkdir(parents=True)
        (to / ".moving" / "incidents" / "half").write_bytes(b"ha")
        shutil.copytree(own.usual / "videos", to / "videos")
    OwnFolder(own.usual, "offside").move()
    assert own.folder == to and _files(to) == before and _files(own.usual) == {}


def test_old_copies_go_at_the_next_start_if_they_could_not_at_once(own: OwnFolder, tmp_path: Path, monkeypatch) -> None:
    before = _filled(own.usual)
    (tmp_path / "there").mkdir()
    monkeypatch.setattr(OwnFolder, "_same_drive", lambda self, to: False)
    own.go_to(own.place_in(tmp_path / "there"))
    usual, held = shutil.rmtree, [True]
    monkeypatch.setattr(own_folder.shutil, "rmtree", lambda p, **k: None if held and Path(p).is_relative_to(own.usual) else usual(p, **k))
    own.move()
    assert _files(own.folder) == before == _files(own.usual)
    held.clear()
    own.move()
    assert _files(own.usual) == {} and _files(own.folder) == before


def test_projects_that_are_there_already_are_used_and_nothing_is_moved(own: OwnFolder, tmp_path: Path) -> None:
    here, there = _filled(own.usual), _filled(tmp_path / "old drive" / "offside")
    for picked in (tmp_path / "old drive" / "offside",):
        place = own.place_in(picked)
        assert (place.folder, place.how) == (tmp_path / "old drive" / "offside", "use")
    assert own.place_in(tmp_path / "old drive").how == "use"
    own.go_to(place)
    own.move()
    assert own.folder == place.folder
    assert _files(own.usual) == here and _files(place.folder) == there


def test_folders_that_will_not_do(own: OwnFolder, tmp_path: Path, monkeypatch) -> None:
    _filled(own.usual)
    app = tmp_path / "Programs" / "offside"
    app.mkdir(parents=True)
    for picked, why in ((own.usual, "already"), (app, "The app itself"), (app.parent, "The app itself"),
                        (own.usual / "incidents", "inside the one"), (tmp_path / "gone", "cannot be opened")):
        with pytest.raises(CannotMove, match=why):
            own.place_in(picked, app)
    # Somebody's own folder with a name of ours: it must not be mixed up with them, or ever be deleted.
    theirs = tmp_path / "offside"
    (theirs / "videos").mkdir(parents=True)
    with pytest.raises(CannotMove, match="other files"):
        own.place_in(tmp_path, app)
    full = tmp_path / "full"
    full.mkdir()
    monkeypatch.setattr(OwnFolder, "_same_drive", lambda self, to: False)
    monkeypatch.setattr(own_folder.shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10, 9, 1))
    with pytest.raises(CannotMove, match="not enough room"):
        own.place_in(full, app)


def test_a_folder_that_is_not_there_is_noticed(own: OwnFolder, tmp_path: Path) -> None:
    assert own.is_there()  # the usual one is made when it is needed
    there = tmp_path / "stick" / "offside"
    _filled(there)
    own.go_to(own.place_in(there))
    assert own.is_there()
    shutil.rmtree(tmp_path / "stick")
    assert not own.is_there()
    own.back_to_usual()
    assert own.folder == own.usual and own.is_there()


@pytest.mark.parametrize("projects", [False, True])
def test_removing_the_app_takes_only_what_is_the_apps(own: OwnFolder, tmp_path: Path, projects: bool) -> None:
    _filled(own.usual)
    (own.usual / "settings.json").write_text(json.dumps({"something": 1}), encoding="utf-8")
    (own.usual / "my notes.txt").write_text("mine", encoding="utf-8")
    own.forget(projects)
    left = {p.name for p in own.usual.iterdir()}
    assert left == ({"my notes.txt"} if projects else {"my notes.txt", "settings.json", *PARTS} - {"cache"})


def test_nothing_is_left_when_there_was_nothing_else(own: OwnFolder) -> None:
    _filled(own.usual)
    own.forget(projects=True)
    assert not own.usual.exists()


def test_only_one_copy_runs_at_a_time(own: OwnFolder) -> None:
    with own.held() as first:
        own.note_running(8765)
        other = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1])\n"
                                "from pathlib import Path\nfrom backend.api.own_folder import OwnFolder\n"
                                "own = OwnFolder(Path(sys.argv[2]), 'offside')\n"
                                "with own.held() as alone: print(alone, own.running()[0])", str(ROOT), str(own.usual)],
                               capture_output=True, text=True, check=True)
        assert first and other.stdout.split() == ["False", "8765"]
        assert own.running() == (8765, os.getpid())
    assert own.running() is None
    with own.held() as again:
        assert again


@pytest.mark.parametrize("module", ["backend.api.own_folder", "backend.api.own_page", "backend.app_name"])
def test_what_the_launcher_needs_first_needs_no_package(module: str) -> None:
    """It runs before any is installed."""
    subprocess.run([sys.executable, "-I", "-S", "-c", f"import sys; sys.path.insert(0, {str(ROOT)!r}); import {module}"], check=True)
