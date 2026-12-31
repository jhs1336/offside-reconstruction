"""Sharing one GPU between the app's models.

Each service loads its models on first use and keeps them, so that the next
use is quick. A large GPU holds them all. A small one (``sam3d.SMALL_GPU_GB``)
does not: SAM 3D Body takes 2.5 GB and more, and what follows the people, the
ball and the camera takes as much together. An integrated GPU takes its
memory from the computer's own as well, so moving a model off it frees
nothing. So on a small GPU the two take turns: the others are dropped before
the body model loads (:func:`release_others`), and the body model before
something else that needs the GPU for long starts (:func:`bodies_aside`, a
dependency of those routes), and bodies that are only prepared ahead of time
stop for it. Only following the ball goes on beside them (:func:`drop_bodies`):
its models are small. Loading again takes seconds; running short of
memory made everything many times slower, or fail.
"""

from __future__ import annotations

import contextlib
import gc
import sys
from collections.abc import Iterator

from fastapi import Request

#: ``app.state`` services whose models share the GPU and can let them go
#: (each ``release_models()``; reloaded on their next use).
SERVICES = ("detection", "poses", "contact_poses", "pose_landmarks", "player_tracking", "ball_tracking",
            "automatic_calibration", "pass_scans")


def give_back() -> None:
    """Return the memory nothing uses any more to the system: what dropped
    models held, and what a job needed while it ran. PyTorch keeps both."""
    gc.collect()
    torch = sys.modules.get("torch")  # not imported yet: nothing was held
    for name in ("cuda", "xpu"):
        backend = getattr(torch, name, None)
        if backend is not None and backend.is_available():
            backend.empty_cache()


@contextlib.contextmanager
def exact_products() -> Iterator[None]:
    """Full precision for matrix products on an NVIDIA card while it lasts.

    Importing ``rfdetr`` lets all of PyTorch round them
    (``set_float32_matmul_precision("high")``), which only NVIDIA cards do.
    That does not matter for finding people. But it moved the margins measured
    on the bodies by up to 22 cm from those made on the processor, or on an
    Intel card; in full precision 9 of 10 are within about 1 cm of them, and
    it takes no longer (docs/release-plan.md)."""
    import torch

    if not torch.cuda.is_available():
        yield
        return
    with contextlib.suppress(ImportError):
        import rfdetr  # noqa: F401 - now, so that no one imports it, and with that changes this, before the end
    usual = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(usual)


def release_others(app) -> list[str]:
    """Ask the app's other services to drop their idle models, so the body
    model fits on a small GPU. Returns what was dropped."""
    released: list[str] = []
    for name in SERVICES:
        release = getattr(getattr(app.state, name, None), "release_models", None)
        if release is not None:
            released += release()
    if released:
        give_back()
    return released


def bodies_aside(request: Request) -> None:
    """Route dependency: drop the idle body model from a small GPU."""
    from .jobs import MAKE_WAY_S  # it uses this module

    if (jobs := getattr(request.app.state, "jobs", None)) is not None:
        jobs.make_way(seconds=MAKE_WAY_S)
    drop_bodies(request)


def drop_bodies(request: Request) -> None:
    """Drop the body model from a small GPU, unless it is at work."""
    release = getattr(getattr(request.app.state, "bodies", None), "release_models", None)
    if release is not None and release():
        give_back()
