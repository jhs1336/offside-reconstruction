"""The cache: what makes a key, what comes back, and that it never gets in the
way of the work."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel

from backend.api import stage_cache
from backend.api.stage_cache import CACHE_NAME, NO_CACHE, StageCache, digest, file_version, pack, pixels, unpack

MB = 2**20


@pytest.fixture
def cache(tmp_path: Path):
    made = StageCache(tmp_path / "cache", limit_bytes=MB)
    yield made
    made.close()


@dataclass(frozen=True)
class Settings:
    size: int = 1
    weights: tuple[float, ...] = (0.5,)


@dataclass(frozen=True)
class OtherSettings:
    size: int = 1
    weights: tuple[float, ...] = (0.5,)


class Record(BaseModel):
    name: str
    at: float


def test_what_differs_has_another_key() -> None:
    zeros = np.zeros((2, 3))
    different = [
        1, 1.0, "1", True, None, b"1", [1], [[1]], [1, 1], ["ab", "c"], ["a", "bc"], {"a": 1}, {"a": 2}, {1: "a"}, {1, 2},
        zeros, zeros.astype(np.float32), zeros.reshape(3, 2), np.zeros(0), Settings(), Settings(2), Settings(weights=(0.25,)),
        OtherSettings(), Record(name="a", at=1), Record(name="a", at=2), Path("1"), -0.0, 0.0, float("nan")]
    keys = [digest(d) for d in different]
    assert len(set(keys)) == len(keys)
    assert digest(1, 2) != digest(12) != digest([1, 2])


def test_the_same_has_the_same_key() -> None:
    assert digest({"a": 1, "b": 2}) == digest({"b": 2, "a": 1}) and digest({3, 1}) == digest({1, 3})
    assert digest(np.float64(0.5)) == digest(0.5) and digest((1, 2)) == digest([1, 2])
    image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    assert digest(image[:, ::-1]) == digest(image[:, ::-1].copy())  # however it lies in memory
    assert digest(Settings()) == digest(Settings())


def test_what_cannot_be_told_apart_is_refused() -> None:
    for unknown in (lambda: 1, object(), np.array([object()]), {"deep": [threading.Lock()]}):
        with pytest.raises(TypeError):
            digest(unknown)


def test_a_picture_that_can_change_is_looked_at_every_time() -> None:
    image = np.zeros((4, 4, 3), np.uint8)
    before = pixels(image)
    image[0, 0] = 9
    assert pixels(image) != before
    fixed = image.copy()
    fixed.setflags(write=False)
    assert pixels(fixed) == pixels(image) == pixels(fixed)
    view = image[:]  # cannot be written through, but what it shows can change
    view.setflags(write=False)
    seen = pixels(view)
    image[1, 1] = 7
    assert pixels(view) != seen


def test_arrays_come_back_exactly() -> None:
    rng = np.random.default_rng(0)
    arrays = {
        "doubles": rng.normal(size=(5, 3)), "from a network": rng.normal(size=9).astype(np.float32).astype(np.float64),
        "gaps": np.array([np.nan, 1.5, np.inf, -0.0]), "huge": np.array([1e300, 1.0]), "bits": np.array([[True, False]]),
        "ints": np.arange(5), "single": rng.normal(size=4).astype(np.float32), "empty": np.zeros((0, 4))}
    meta = {"name": "é", "n": None, "x": 0.1 + 0.2, "numpy": np.float32(0.5), "yes": np.bool_(True)}
    back, out = unpack(pack(meta, arrays))
    assert back == {**meta, "numpy": 0.5, "yes": True}
    assert set(out) == set(arrays)
    for name, a in arrays.items():
        assert out[name].dtype == a.dtype and out[name].shape == a.shape, name
        assert out[name].tobytes() == a.tobytes(), name


def _count(cache: StageCache, key: str, value=3.0):
    calls = []

    def make():
        calls.append(1)
        return value

    return calls, lambda: cache.through("people", key, make, lambda v: pack(v), lambda d: unpack(d)[0])


def test_work_is_done_once_also_after_a_restart(cache: StageCache, tmp_path: Path) -> None:
    calls, ask = _count(cache, "k")
    assert ask() == ask() == 3.0 and len(calls) == 1
    cache.close()
    other = StageCache(tmp_path / "cache", limit_bytes=MB)
    calls, ask = _count(other, "k")
    assert ask() == 3.0 and calls == []
    use = other.use()[0]
    assert (use.stage, use.entries, use.hits, use.misses) == ("people", 1, 1, 0)
    # Nothing is kept of work without a key.
    calls, ask = _count(other, None)
    assert ask() == ask() and len(calls) == 2
    other.close()


def test_what_fails_is_not_kept(cache: StageCache) -> None:
    def broken():
        raise RuntimeError("no weights")

    for _ in range(2):
        with pytest.raises(RuntimeError, match="no weights"):
            cache.through("people", "k", broken, pack, unpack)
    assert cache.get("people", "k") is None


def test_it_keeps_to_its_limit_and_what_was_used_last(cache: StageCache, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(stage_cache.time, "time", lambda: now[0])
    block = b"x" * (MB // 8)
    for i in range(7):
        now[0] += 10
        cache.put("people", str(i), block)
    now[0] += stage_cache.NOTE_USE_S + 1
    assert cache.get("people", "0") == block  # the oldest, used again
    for i in range(7, 10):
        now[0] += 10
        cache.put("people", str(i), block)
    kept = {str(i) for i in range(10) if cache.get("people", str(i)) is not None}
    assert "0" in kept and "9" in kept and "1" not in kept
    assert sum(s.size_bytes for s in cache.use()) <= MB
    cache.put("people", "too large", b"x" * (MB + 1))
    assert cache.get("people", "too large") is None and cache.get("people", "9") == block
    # The file gives the room back too.
    cache.clear()
    cache.close()
    assert cache.path.stat().st_size < MB // 4


def test_stages_are_kept_apart_and_can_be_emptied(cache: StageCache) -> None:
    cache.put("people", "k", b"1")
    cache.put("ball", "k", b"22")
    assert cache.get("people", "k") == b"1" and cache.get("ball", "k") == b"22"
    assert cache.clear("people") == 1
    assert cache.get("people", "k") is None and cache.get("ball", "k") == b"22"
    assert cache.clear() == 2 and cache.get("ball", "k") is None


def test_an_entry_that_cannot_be_read_is_made_again(cache: StageCache) -> None:
    cache.put("people", "k", b"not an entry")
    calls, ask = _count(cache, "k")
    assert ask() == 3.0 and calls == [1] and ask() == 3.0 and calls == [1]


def test_a_damaged_file_is_started_afresh(tmp_path: Path) -> None:
    folder = tmp_path / "cache"
    folder.mkdir()
    (folder / CACHE_NAME).write_bytes(b"this is not a database, " * 100)
    cache = StageCache(folder, limit_bytes=MB)
    calls, ask = _count(cache, "k")
    assert ask() == ask() == 3.0 and len(calls) == 1
    cache.close()


def test_a_cache_that_cannot_be_used_does_not_stop_the_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "file").write_text("in the way")
    cache = StageCache(tmp_path / "file" / "cache", limit_bytes=MB)  # a folder cannot be made there
    calls, ask = _count(cache, "k")
    assert ask() == ask() == 3.0 and len(calls) == 2 and not cache.on
    assert cache.use()[0].entries == 0 and cache.clear() == 0
    # The disk fills up while it is in use.
    cache = StageCache(tmp_path / "cache", limit_bytes=MB)

    class Full:
        def execute(self, *_):
            raise sqlite3.OperationalError("database or disk is full")

        def close(self):
            pass

    monkeypatch.setattr(cache, "_open", Full)
    calls, ask = _count(cache, "k")
    assert ask() == 3.0 and not cache.on


def test_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls, ask = _count(NO_CACHE, "k")
    assert ask() == ask() and len(calls) == 2
    monkeypatch.setenv("OFFSIDE_CACHE_GB", "0")
    assert not StageCache(tmp_path).on
    for text, size in (("0.5", 2**29), ("", 5 * 2**30), ("lots", 5 * 2**30)):
        monkeypatch.setenv("OFFSIDE_CACHE_GB", text)
        assert StageCache(tmp_path).limit_bytes == size
    assert not list(tmp_path.iterdir())  # nothing is made before it is used


def test_many_threads_at_once(cache: StageCache) -> None:
    wrong = []

    def work(n: int) -> None:
        for i in range(40):
            key = str(i % 10)
            got = cache.through("people", key, lambda k=key: k, lambda v: pack(v), lambda d: unpack(d)[0])
            if got != key:
                wrong.append((n, i, got))

    threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert wrong == [] and cache.use()[0].entries == 10


def test_other_weights_are_another_file(tmp_path: Path) -> None:
    path = tmp_path / "weights.pt"
    assert file_version(path) is None
    path.write_bytes(b"one")
    first = file_version(path)
    path.write_bytes(b"other")
    assert first is not None and file_version(path) != first
