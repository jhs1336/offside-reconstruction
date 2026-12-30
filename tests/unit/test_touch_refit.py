"""The search's decisions made again from what it saw, and what the touch model
is fitted on."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.evaluation import touch_refit
from backend.vision.evaluation.pass_reliability_benchmark import Window, load_evidence, save_evidence
from backend.vision.evaluation.pcbas import Action, Match
from backend.vision.passes.pipeline import ScanSettings, scan_chunk
from tests.unit.test_pass_scan import KICK, N, Ball, Feet, Players, frame


@pytest.fixture(scope="module")
def searched(tmp_path_factory):
    from backend.vision.calibration.camera_tracking.source import ArrayFrames

    folder = tmp_path_factory.mktemp("evidence")
    chunk = scan_chunk(ArrayFrames([frame(f) for f in range(N)]), 0, N - 1, (0, N - 1), Ball(), Players(), Feet(),
                       ScanSettings(), model=touch_refit.default_model(True, with_spotter=True),
                       keep=lambda e: save_evidence(folder, e))
    return chunk, load_evidence(folder)


def test_the_same_model_decides_the_same_again(searched) -> None:
    chunk, evidence = searched
    again = touch_refit.decide_again(evidence, 0, N - 1)
    assert [t.model_dump(exclude={"pts"}) for t in again.touches] == [t.model_dump(exclude={"pts"}) for t in chunk.touches]
    assert [(p.frame_index, p.confidence, p.outcome, p.passer) for p in again.passes] == [
        (p.frame_index, p.confidence, p.outcome, p.passer) for p in chunk.passes]


def test_another_model_decides_otherwise(searched) -> None:
    _, evidence = searched
    names = touch_refit.FEATURES
    never = touch_refit.TouchModel(names, np.zeros(len(names)), np.ones(len(names)), np.zeros(len(names)), -9.0)
    assert not any(t.shown for t in touch_refit.decide_again(evidence, 0, N - 1, never).touches)


def test_a_break_is_a_touch_where_an_action_is_labelled(searched) -> None:
    _, evidence = searched
    w = Window("game_1", KICK, KICK, 0, N - 1)

    def match(actions: list[int], seen: int = 8) -> Match:
        rows = np.repeat(np.arange(N), seen)
        return Match("game_1", "train", None, [Action(f, 100, 7, "pass", None) for f in actions], rows,
                     np.tile(np.arange(seen), N), np.zeros((N * seen, 4), np.float32), [(0, N - 1)])

    s = touch_refit.samples_of(evidence, w, match([KICK + 2]))
    assert s.x.shape == (len(s.y), len(touch_refit.FEATURES)) and s.y.sum() == 1 and len(s.alone_y) == 0
    none = touch_refit.samples_of(evidence, w, match([])).y
    assert len(none) == len(s.y) and none.sum() == 0
    # In a replay hardly anyone is labelled: what is not labelled there says nothing.
    assert len(touch_refit.samples_of(evidence, w, match([KICK + 2], seen=2)).y) == 1


def test_what_the_spotter_sees_alone_has_a_model_of_its_own_that_is_kept_with_the_other(tmp_path) -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(80) < 0.5).astype(float)
    alone = np.column_stack([0.5 + 0.4 * y + rng.normal(0, 0.05, 80), rng.random(80)])
    s = touch_refit.Samples(rng.normal(size=(80, len(touch_refit.FEATURES))), y, alone, y)
    model = touch_refit.fitted([s], 1.0)
    path = tmp_path / "model.json"
    path.write_text("{}", encoding="utf-8")
    touch_refit.save(model, path)
    from backend.vision.passes.scoring import SPOTTER_ALONE_WEIGHT, default_model, spotter_touch
    from backend.vision.passes.spotter import SpotterEvidence

    kept = default_model(True, path, with_spotter=True)
    sees = lambda action: SpotterEvidence(action, 0, True, 0.5, "PASS", action)  # noqa: E731
    sure, unsure = (spotter_touch(9, sees(a), None, None, kept.alone).confidence for a in (0.95, 0.5))
    assert sure > 0.8 and unsure < 0.2
    assert spotter_touch(9, sees(0.8), None, None).confidence == pytest.approx(0.8 * SPOTTER_ALONE_WEIGHT)
    assert touch_refit.loss_of(kept, s)[1] == 160
