"""Loading a large checkpoint without the work it makes useless.

Building a network first fills it with random numbers, which its checkpoint
then replaces: for SAM 3D Body that took longer than reading the checkpoint.
And asking Hugging Face whether a downloaded file has changed takes seconds,
and needs a connection.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path

_RANDOM = ("trunc_normal_", "normal_", "uniform_", "kaiming_uniform_", "kaiming_normal_", "xavier_uniform_",
           "xavier_normal_")
_patching = threading.Lock()


@contextlib.contextmanager
def without_random_start() -> Iterator[None]:
    """Networks built inside it, by this thread, do not get random numbers to
    start from: what they hold instead is undefined. Only for one whose
    checkpoint has every one of those weights. Other threads, which may be
    building another network meanwhile, notice nothing."""
    import torch

    init, mine = torch.nn.init, threading.get_ident()

    def quiet(usual):
        def fill(tensor, *args, **kwargs):
            return tensor if threading.get_ident() == mine else usual(tensor, *args, **kwargs)
        return fill

    with _patching:
        usual = {name: getattr(init, name) for name in _RANDOM}
        try:
            for name, fill in usual.items():
                setattr(init, name, quiet(fill))
            yield
        finally:
            for name, fill in usual.items():
                setattr(init, name, fill)


def downloaded(repo: str, files: Sequence[str]) -> str:
    """The folder of a Hugging Face repository with ``files`` in it: as it was
    downloaded before, without asking for a newer one, else downloaded now.
    Raises what ``snapshot_download`` raises."""
    from huggingface_hub import snapshot_download

    try:
        folder = snapshot_download(repo_id=repo, local_files_only=True)
        if all((Path(folder) / name).is_file() for name in files):
            return folder
    except Exception:  # noqa: BLE001 - not there yet: the download says what is wrong
        pass
    return snapshot_download(repo_id=repo)
