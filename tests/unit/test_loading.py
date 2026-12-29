"""Loading a checkpoint without the random start, or a connection."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from backend.vision.reconstruction.loading import downloaded, without_random_start

torch = pytest.importorskip("torch")
hub = pytest.importorskip("huggingface_hub")


def test_only_the_loading_thread_goes_without_random_numbers() -> None:
    usual = torch.nn.init.normal_
    mine, other = torch.zeros(50), torch.zeros(50)
    with without_random_start():
        torch.nn.init.normal_(mine)
        thread = threading.Thread(target=lambda: torch.nn.init.normal_(other))
        thread.start()
        thread.join()
    assert not mine.any() and other.any()
    assert torch.nn.init.normal_ is usual
    with pytest.raises(RuntimeError), without_random_start():
        raise RuntimeError
    assert torch.nn.init.normal_ is usual


def test_a_download_is_only_made_when_something_is_not_there(tmp_path: Path, monkeypatch) -> None:
    asked = []

    def snapshot(repo_id, local_files_only=False):
        asked.append(local_files_only)
        if not local_files_only:
            (tmp_path / "b").write_text("")
        return str(tmp_path)

    monkeypatch.setattr(hub, "snapshot_download", snapshot)
    (tmp_path / "a").write_text("")
    # An earlier download was cut off: the rest is fetched.
    assert downloaded("x/y", ("a", "b")) == str(tmp_path) and asked == [True, False]
    asked.clear()
    assert downloaded("x/y", ("a", "b")) == str(tmp_path) and asked == [True]
