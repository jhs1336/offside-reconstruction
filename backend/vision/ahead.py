"""Work done a little ahead of whoever needs it.

Reading and preparing frames keeps the processor busy, and the networks the
graphics card. One after the other, each waits for the other; with the frames
made a few ahead in a thread of their own, both work at once.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterable, Iterator
from typing import TypeVar

T = TypeVar("T")

_END = object()


def ahead(items: Iterable[T], size: int = 4) -> Iterator[T]:
    """``items``, in order, up to ``size`` of them made in another thread before
    they are asked for. What making one raises is raised where it would have
    been used. Left early, the thread stops at the next item."""
    ready: queue.Queue = queue.Queue(maxsize=size)
    left = threading.Event()

    def hand(thing) -> bool:
        while not left.is_set():
            try:
                ready.put(thing, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def work() -> None:
        try:
            for item in items:
                if not hand((item, None)):
                    return
        except BaseException as exc:  # raised to whoever is waiting for it
            hand((None, exc))
        else:
            hand((_END, None))

    worker = threading.Thread(target=work, name="ahead", daemon=True)
    worker.start()
    try:
        while True:
            item, exc = ready.get()
            if exc is not None:
                raise exc
            if item is _END:
                return
            yield item
    finally:
        left.set()
        worker.join()
