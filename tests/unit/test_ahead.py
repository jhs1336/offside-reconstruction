"""Work done a few items ahead, in a thread of its own."""

from __future__ import annotations

import threading
import time
from contextlib import closing

import pytest

from backend.vision.ahead import ahead


def test_everything_comes_in_order_made_in_another_thread() -> None:
    made = []

    def items():
        for i in range(20):
            made.append(threading.current_thread().name)
            yield i

    assert list(ahead(items(), 3)) == list(range(20)) and set(made) == {"ahead"}


def test_what_making_one_raises_is_raised_where_it_is_used() -> None:
    def items():
        yield 1
        raise ValueError("no more")

    got = []
    with pytest.raises(ValueError, match="no more"):
        for item in ahead(items()):
            got.append(item)
    assert got == [1]


def test_left_early_the_thread_ends_and_no_more_are_made() -> None:
    made = []

    def items():
        for i in range(1000):
            made.append(i)
            yield i

    with closing(ahead(items(), 2)) as coming:
        assert next(coming) == 0
        time.sleep(0.05)
    assert len(made) <= 5 and not any(t.name == "ahead" and t.is_alive() for t in threading.enumerate())
