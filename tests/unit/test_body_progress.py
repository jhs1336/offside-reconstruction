"""How the body model tells its progress: batches, passes, and less memory."""

from __future__ import annotations

import numpy as np
import pytest

from backend.api.bodies import _progress
from backend.vision.reconstruction.prompts import PromptSettings
from backend.vision.reconstruction.sam3d import SamBodyEstimator


class Batches(SamBodyEstimator):
    """The batching alone: each batch runs ``passes`` of the model's four."""

    max_clicks = 3

    def __init__(self, passes: int, fits: int = 99) -> None:
        self.batch_size, self.device, self.passes, self.fits = 2, "cpu", passes, fits

    def load(self) -> None:
        pass

    def _estimate_batch(self, image, intrinsics, requests, settings, told):
        if len(requests) > self.fits:
            raise RuntimeError("out of memory")
        for n in range(1, self.passes + 1):
            told(n)
        return list(requests)


def _told(estimator: Batches, people: int = 3) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    made = estimator.estimate(np.zeros(1), np.eye(3), list(range(people)), PromptSettings(max_clicks=3),
                              lambda done, total: out.append((done, total)))
    assert made == list(range(people))
    return out


def test_every_pass_counts_and_it_ends_at_all_of_it() -> None:
    assert _told(Batches(4)) == [(n, 12) for n in (2, 4, 6, 8, 8, 9, 10, 11, 12, 12)]
    # Nobody needed the last passes: they are done all the same.
    assert _told(Batches(1)) == [(2, 12), (8, 12), (9, 12), (12, 12)]


def test_fewer_at_a_time_still_ends_at_all_of_it() -> None:
    assert _told(Batches(1, fits=1))[-1] == (12, 12)


@pytest.mark.parametrize(("approach", "told", "share"), [
    ("hybrid", ("loading", 0, 1), 0.0), ("hybrid", ("bodies", 7, 14), 0.175), ("hybrid", ("fitting", 1, 2), 0.675),
    ("appearance", ("bodies", 7, 14), 0.5), ("geometric", ("fitting", 3, 4), 0.75),
])
def test_the_parts_make_one_share(approach, told, share) -> None:
    seen = []
    _progress(lambda *a: seen.append(a), approach)(*told)
    assert seen == [(*told, pytest.approx(share))]
    assert _progress(None, approach) is None
