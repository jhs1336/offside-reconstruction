"""Lining up passes to be marked by hand: which are taken, in what order, and
their pictures; and the places and stretches of SoccerTrack v2."""

from __future__ import annotations

from collections import Counter

import numpy as np
from PIL import Image

from backend.vision.evaluation import contact_marks as marks, soccertrack


def moment(source: str, match: str, frame: int) -> marks.Moment:
    return marks.Moment(source, match, frame, frame - 2, (300.0, 200.0), match, f"t{frame}")


def test_any_first_part_is_random_but_even_over_cameras_and_matches() -> None:
    broadcast = [moment("broadcast", f"game_{g}", 100 * k) for g in range(10) for k in range(18)]
    # One match has few: the others make up for it.
    fixed = [moment("fixed", f"m{g}", 100 * k) for g in range(6) for k in range(5 if g == 0 else 40)]
    order = marks.in_order(broadcast, fixed)
    assert len(order) == 300 and len(set(order)) == 300 and order == marks.in_order(broadcast, fixed)
    first = order[:100]
    assert Counter(m.source for m in first) == {"broadcast": 50, "fixed": 50}
    counts = Counter(m.match for m in first)
    assert all(counts[f"game_{g}"] == 5 for g in range(10)) and counts["m0"] == 5 and all(8 <= counts[f"m{g}"] <= 10 for g in range(1, 6))
    assert len({order[i].source for i in range(0, 40, 2)}) == 2  # not one and the other in turn
    assert [m.ours for m in first if m.match == "game_1"] != sorted(m.ours for m in first if m.match == "game_1")


def test_with_too_few_of_one_camera_the_rest_come_after_the_even_part() -> None:
    order = marks.in_order([moment("broadcast", "game_1", k) for k in range(30)], [moment("fixed", "m", k) for k in range(8)], each=10)
    assert len(order) == 20 and Counter(m.source for m in order[:16]) == {"broadcast": 8, "fixed": 8}
    assert Counter(m.source for m in order) == {"broadcast": 12, "fixed": 8}


def touch(frame: int, metres: float = 1.0, confidence: float = 0.8) -> dict:
    return {"id": f"t{frame}", "frame": frame, "at": [1, 2], "confidence": confidence, "metres": metres}


def test_a_touch_is_the_pass_labelled_near_it_and_only_one() -> None:
    passes = [{"label": 100, "touches": [touch(103), touch(97, metres=40.0), touch(99, confidence=0.1)]},
              {"label": 107, "touches": [touch(104), touch(120)]},
              {"label": 300, "touches": [touch(309)]}]
    # The touch at 103 and the one at 104 are the same, seen twice: it is the label's that is nearer.
    assert [(p["label"], t["frame"]) for p, t in marks.matched(passes)] == [(100, 103), ]
    passes[1]["touches"].append(touch(110))
    passes[1]["touches"].pop(0)
    assert [(p["label"], t["frame"]) for p, t in marks.matched(passes)] == [(100, 103), (107, 110)]


def test_the_fixed_camera_is_shown_larger_with_the_ball_where_it_says(tmp_path) -> None:
    image = np.zeros((1080, 4096, 3), np.uint8)
    image[398:403, 1998:2003] = 255
    m = marks.Moment("fixed", "m", 50, 48, (2000.0, 400.0), "clip", "t50")
    item = marks._write(marks.Cut("t001", m, 40, (50, -30)), 41, image, tmp_path)
    shown = np.asarray(Image.open(tmp_path / "t001" / "41.jpg"))
    assert shown.shape == (540, 960, 3) and (item.first, item.last, item.width) == (40, 64, 960)
    ys, xs = np.nonzero(shown[..., 0] > 128)
    assert abs(xs.mean() - item.at[0]) <= 1.5 and abs(ys.mean() - item.at[1]) <= 1.5
    assert (item.about["source"], item.about["ours"], item.about["theirs"], item.about["kind"]) == ("fixed", 50, 48, "found")
    # At the picture's edge the view stops there.
    assert marks.corner((5, 5), (480, 270), (4096, 1080)) == (0, 0) and marks.corner((4090, 1075), (480, 270), (4096, 1080)) == (3616, 810)


def test_places_on_the_pitch_and_how_far_off_one_is() -> None:
    grid = np.array([[x, y] for x in np.linspace(-52.5, 52.5, 8) for y in np.linspace(-34, 34, 6)])
    bent = np.column_stack([2000 + 35 * grid[:, 0], 500 + 8 * grid[:, 1] + 0.02 * grid[:, 0] ** 2])
    picture = soccertrack.PitchInPicture(grid, bent)
    x, y = picture.pixels((10.0, 5.0))
    assert abs(x - 2350) < 3 and abs(y - 542) < 3
    # Three metres along and four across; a pixel across is worth more metres than one along.
    assert abs(picture.metres((10.0, 5.0), picture.pixels((13.0, 9.0))) - 5.0) < 0.3


def test_stretches_are_apart_and_where_passes_are() -> None:
    passes = [p for p in range(0, 60000, 60) if p < 20000 or p > 45000]
    starts = soccertrack.stretches(passes, 60000, 3, np.random.default_rng(1))
    assert len(starts) == 3 and all(b - a >= 2000 for a, b in zip(starts, starts[1:]))
    assert all(sum(s <= p < s + 2000 for p in passes) >= 30 for s in starts)
    assert starts == soccertrack.stretches(passes, 60000, 3, np.random.default_rng(1))
