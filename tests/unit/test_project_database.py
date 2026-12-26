"""The project database: projects, the older files it takes over, and what was
found in videos opened before."""

from __future__ import annotations

import os
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path

import pytest

from backend.api import database, video_registry
from backend.api.database import DATABASE_NAME, DatabaseTooNewError, ProjectDatabase
from backend.api.project_models import ProjectRecord, ProjectVideo
from backend.api.project_store import ProjectNotFoundError, ProjectStore, new_project_id
from backend.api.video_index import VideoIndex
from backend.api.video_registry import VideoRegistry
from backend.vision.video import VideoProbe
from backend.vision.video.models import ContainerInfo, ProbeTool, Rational, SourceFile, VideoStreamInfo
from backend.vision.video.timing import summarize_frame_timing

NOW = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)
VIDEO = ProjectVideo(video_id="vid_1", path="C:\\Spiele\\Köln.mkv", file_name="Köln.mkv", origin="upload", added_at=NOW)


def _project(minutes: int = 0, **fields) -> ProjectRecord:
    at = NOW + timedelta(minutes=minutes)
    return ProjectRecord(**{"id": new_project_id(), "name": "Köln 1:0", "created_at": at, "updated_at": at, **fields})


@pytest.fixture
def store(tmp_path: Path):
    made = ProjectStore(tmp_path / "projects")
    yield made
    made.close()


def test_a_project_comes_back_as_it_was_also_after_a_restart(store: ProjectStore) -> None:
    empty, full = _project(), _project(1, video=VIDEO, incident_id="inc_1")
    assert store.list() == []
    for p in (empty, full):
        assert store.save(p) == p
    store.close()
    again = ProjectStore(store.root)
    assert again.get(empty.id) == empty and again.get(full.id) == full
    assert again.list() == [full, empty]  # the newest first
    changed = again.update(full.id, name="Köln 1:1", incident_id=None)
    assert again.get(full.id) == changed and changed.updated_at > full.updated_at and changed.video == VIDEO
    again.delete(empty.id)
    for act in (again.get, again.delete):
        for gone in (empty.id, "..", "' OR 1=1 --"):
            with pytest.raises(ProjectNotFoundError):
                act(gone)
    assert again.list() == [changed]
    again.close()


def test_an_incident_has_one_project(store: ProjectStore) -> None:
    first, new = store.for_incident("inc_1", lambda: _project(incident_id="inc_1"))
    assert new and store.for_incident("inc_1", lambda: pytest.fail("there is one")) == (first, False)
    with pytest.raises(RuntimeError):
        store.for_incident("inc_2", lambda: (_ for _ in ()).throw(RuntimeError("no")))
    assert store.list() == [first]  # and it still works after one that failed


def test_projects_saved_as_files_are_brought_in_once_and_left_alone(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    old = [_project(i, video=VIDEO, incident_id=f"inc_{i}") for i in range(3)]
    for p in old:
        (root / p.id).mkdir(parents=True)
        (root / p.id / "project.json").write_text(p.model_dump_json(indent=2), encoding="utf-8")
    (root / "prj_broken").mkdir()
    (root / "prj_broken" / "project.json").write_text("{", encoding="utf-8")
    store = ProjectStore(root)
    assert store.list() == old[::-1]
    # Deleted here, it does not come back from its file.
    store.delete(old[0].id)
    store.close()
    store = ProjectStore(root)
    assert store.list() == old[:0:-1] and (root / old[0].id / "project.json").is_file()
    store.close()


def test_what_fails_changes_nothing(store: ProjectStore) -> None:
    kept = store.save(_project())
    with pytest.raises(RuntimeError), store.database.changing() as db:
        db.execute("DELETE FROM projects")
        raise RuntimeError
    assert store.list() == [kept]


def test_a_half_made_database_is_not_left_behind(tmp_path: Path) -> None:
    def broken(db: sqlite3.Connection, root: Path) -> None:
        raise OSError("the disk went away")

    with pytest.raises(OSError):
        ProjectDatabase(tmp_path, first=broken).rows("SELECT 1")
    store = ProjectStore(tmp_path)  # the next one starts from the beginning
    assert store.list() == [] and store.save(_project())
    store.close()


def test_a_later_versions_database_is_left_alone(store: ProjectStore, monkeypatch: pytest.MonkeyPatch) -> None:
    kept = store.save(_project())
    store.close()
    monkeypatch.setattr(database, "STEPS", (*database.STEPS, "CREATE TABLE later (x)"))
    newer = ProjectStore(store.root)
    assert newer.list() == [kept]  # brought up to date with what is in it
    newer.close()
    monkeypatch.undo()
    with pytest.raises(DatabaseTooNewError):
        ProjectStore(store.root).list()


# --- videos opened before ---------------------------------------------------------------


def _probe(path: Path, pts: list[int | None]) -> VideoProbe:
    tb = Rational(numerator=1, denominator=1000)
    return VideoProbe(
        source=SourceFile(path=str(path), size_bytes=path.stat().st_size),
        tool=ProbeTool(pyav_version="1", libavformat_version="1", libavcodec_version="1"),
        container=ContainerInfo(format_name="matroska", format_long_name=None, duration_s=1.0, start_time_s=0.0,
                                bit_rate=None),
        video=VideoStreamInfo(
            index=0, codec_name="h264", codec_long_name=None, profile=None, pixel_format="yuv420p", width=64, height=48,
            sample_aspect_ratio=None, display_aspect_ratio=None, rotation_degrees=0, time_base=tb, start_pts=0,
            start_time_s=0.0, duration_pts=None, duration_s=None, declared_frame_count=None, average_frame_rate=None,
            base_frame_rate=None, guessed_frame_rate=None, bit_rate=None),
        audio=[], frame_timing=summarize_frame_timing(pts, Fraction(1, 1000), 40), warnings=["Variable frame rate."])


def test_a_video_opened_before_is_not_decoded_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip = tmp_path / "clip.mkv"
    clip.write_bytes(b"a video" * 1000)
    pts = [0, 40, 81, 120, 10**12]
    calls = []

    def probe(path: Path) -> VideoProbe:
        calls.append(path)
        return _probe(path, pts)

    monkeypatch.setattr(video_registry, "probe_video", probe)

    def opened(path: Path):
        """The video as a backend that has just started sees it."""
        db = ProjectDatabase(tmp_path / "projects")
        registry = VideoRegistry(known=VideoIndex(db))
        entry = registry.register(path, "local_path")
        at_once = entry.status
        registry._executor.shutdown(wait=True)
        registry.close()
        db.close()
        assert entry.status == "ready", entry.error
        return at_once, entry

    assert opened(clip)[0] in ("probing", "ready") and len(calls) == 1
    at_once, entry = opened(clip)
    assert at_once == "ready" and len(calls) == 1
    assert entry.probe == _probe(clip, pts) and list(entry.reader.index.pts) == pts
    # Moved, it is the same video in another place.
    moved = tmp_path / "elsewhere.mkv"
    shutil.move(clip, moved)
    at_once, entry = opened(moved)
    assert at_once == "ready" and len(calls) == 1 and entry.probe.source.path == str(moved.resolve())
    # Changed since, however little shows: it is read again.
    os.utime(moved, ns=(0, moved.stat().st_mtime_ns + 10**9))
    assert opened(moved)[1].status == "ready" and len(calls) == 2
    # Read by other code or another decoder: again.
    monkeypatch.setattr("backend.api.video_index.reader_version", lambda: "pyav 99")
    assert opened(moved)[1].status == "ready" and len(calls) == 3


def test_frames_without_a_time_stay_without_one(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mkv"
    clip.write_bytes(b"x")
    db = ProjectDatabase(tmp_path)
    index, probe = VideoIndex(db), _probe(clip, [0, None, 80])
    index.save("vid_1", clip, clip.stat().st_mtime_ns, probe)
    assert index.get("vid_1", clip).frame_timing.pts == [0, None, 80]
    assert index.get("vid_2", clip) is None
    db.close()


def test_a_damaged_database_does_not_keep_a_video_from_opening(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mkv"
    clip.write_bytes(b"x")
    (tmp_path / DATABASE_NAME).write_bytes(b"not a database, " * 100)
    index = VideoIndex(ProjectDatabase(tmp_path))
    assert index.get("vid_1", clip) is None
    index.save("vid_1", clip, 0, _probe(clip, [0]))  # said in the log
