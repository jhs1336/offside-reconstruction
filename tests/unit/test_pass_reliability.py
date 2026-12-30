"""The pass search measured on whole matches: which windows are searched, what
counts as missed, made up and picked right, and the moments to mark by hand."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from backend.vision.evaluation import pass_reliability_benchmark as bench
from backend.vision.evaluation.pcbas import Action, Match
from backend.vision.passes.models import ScanChunk

BOX = (900.0, 400.0, 940.0, 500.0)


def match(actions: list[tuple[int, str]], name: str = "game_1", frames: int = 4000, seen: int = 10) -> Match:
    """``seen`` players in view in every frame, the first of them the one who plays."""
    rows = np.repeat(np.arange(frames), seen)
    players = np.tile(np.arange(100, 100 + seen), frames)
    boxes = np.tile(np.array([BOX] + [(50.0 * i, 700.0, 50.0 * i + 30, 780.0) for i in range(1, seen)], np.float32), (frames, 1))
    return Match(name, "val", None, [Action(f, 100, 7, k, BOX) for f, k in actions], rows, players, boxes, [(0, frames - 1)])


def chunk(first: int, last: int, passes: list[int], touches: list[int] = (), box=BOX) -> ScanChunk:
    def touch(f: int, shown: bool) -> dict:
        return {"id": f"t{f}", "frame_index": f, "contact_time": f, "frame_source": "refined", "point": (910, 495),
                "confidence": 0.9 if shown else 0.1, "shown": shown, "kind": "pass", "toucher_box": box,
                "pass_confidence": 0.9 if shown else 0.1, "likely_pass": shown}

    person = {"box": BOX, "last_box": BOX, "last_frame_index": first}
    return ScanChunk.model_validate({
        "first_frame_index": first, "last_frame_index": last,
        "touches": [touch(f, True) for f in passes] + [touch(f, False) for f in touches],
        "passes": [{"id": f"p{f}", "touch_id": f"t{f}", "frame_index": f, "end_frame_index": f + 9, "outcome": "received",
                    "confidence": 0.9, "shown": True, "passer": person} for f in passes]})


def test_windows_are_round_a_pass_the_same_each_time_and_apart() -> None:
    matches = [match([(f, "pass" if f % 3 else "drive") for f in range(200, 3800, 40)], n) for n in ("game_1", "game_2")]
    windows = bench.windows_of(matches, 7)
    assert windows == bench.windows_of(matches, 7) and [w.match for w in windows[:4]] == ["game_1", "game_2"] * 2
    # The first ones stay when more are asked for.
    assert [w for w in bench.windows_of(matches, 11)][:6] == windows[:6]
    passes = {a.frame for a in matches[0].actions if a.is_pass}
    for w in windows:
        assert w.target in passes and abs(w.stop - w.target) <= bench.STOP_REACH and w.last - w.first == 250
        assert all(w.last < o.first or w.first > o.last for o in windows if o is not w and o.match == w.match)


def test_what_is_missed_made_up_and_picked_right() -> None:
    m = match([(520, "pass"), (560, "drive"), (600, "cross"), (680, "pass")])
    w = bench.Window("game_1", 600, 610, 485, 735)
    got = bench.score_window(w, chunk(485, 735, [518, 562, 640], [681]), m)["counts"]
    assert (got["labelled"], got["found"], got["unlikely"], got["nothing there"]) == (3, 1, 1, 1)
    assert got["right player"] == got["player checked"] == 1
    assert (got["shown"], got["shown: a pass"], got["shown: a drive"], got["shown: nothing labelled"]) == (3, 1, 1, 1)
    assert got["meant"] == 1 and not got.get("picked right") and got["among the three nearest"] == 0
    again = bench.score_window(w, chunk(485, 735, [518, 603, 640]), m)["counts"]
    assert again["picked right"] == again["among the three nearest"] == 1
    # Where hardly anyone is labelled in view, it is a replay: not made up.
    assert bench.score_window(w, chunk(485, 735, [640]), match([(600, "pass")], seen=3))["counts"]["shown: outside the live view"] == 1


def test_a_sure_pass_farther_off_is_picked_before_a_doubtful_one_nearer() -> None:
    of = lambda frame, confidence: bench.Found(frame, confidence, None, True)  # noqa: E731
    assert bench.picked_of([of(100, 0.35), of(112, 0.98)], 101, 1.0).frame == 112
    assert bench.picked_of([of(100, 0.35), of(112, 0.98)], 101, 0.01).frame == 100
    assert bench.picked_of([of(100, 0.9), of(200, 0.98)], 101, 1.0).frame == 100


def test_two_quick_passes_are_told_apart() -> None:
    assert bench.pair([100, 107], [98, 106]) == {0: 0, 1: 1} and bench.pair([104], [100, 107]) == {0: 1}
    assert bench.pair([100], [120]) == {} and bench.pair([], [1]) == {}


def test_the_moments_to_mark_do_not_give_the_frame_away() -> None:
    m = match([(f, "pass") for f in range(200, 3900, 30)])
    windows = [bench.Window("game_1", s, s, s - 125, s + 125) for s in range(400, 3600, 260)]
    chunks = {w.id: chunk(w.first, w.last, [f for f in range(200, 3900, 30) if w.first <= f <= w.last and (f - 200) % 90], [])
              for w in windows}
    scored = [{"window": w.id, **bench.score_window(w, chunks[w.id], m)} for w in windows]
    items = bench.queue_items(scored, chunks, {"game_1": m})
    fresh = [i for i in items if i["repeats"] is None]
    again = [i for i in items if i["repeats"] is not None]
    kinds = [i["about"]["kind"] for i in fresh]
    assert len(again) == bench.REPEATS and set(kinds) == {"found", "missed"} and kinds.count("missed") == bench.QUEUE["missed"]
    before = [i["frame"] - i["first"] for i in items]
    assert min(before) >= bench.BEFORE[0] and max(before) <= bench.BEFORE[1] and len(set(before)) > 5
    for i in again:
        at = next(n for n, o in enumerate(items) if o["repeats"] is None and o["frame"] == i["frame"])
        assert items.index(i) - at >= len(fresh) // 4 or items.index(i) >= len(items) - bench.REPEATS


def test_our_frames_against_the_marked_ones(tmp_path, monkeypatch) -> None:
    from backend.vision.passes.exact import ExactAnswer, ExactItem, ExactLabels

    c = chunk(485, 735, [603])
    ranked = {"first_frame_index": 599, "last_frame_index": 607, "candidates": [603, 604],
              "frames": [{"frame_index": f, "probability": p} for f, p in ((602, 0.1), (603, 0.6), (604, 0.2))]}
    c = ScanChunk.model_validate(c.model_dump() | {"touches": [c.touches[0].model_dump() | {"refinement": ranked}]})
    w = bench.Window("game_1", 600, 610, 485, 735)
    path = bench._paths(tmp_path, w)[0]
    path.parent.mkdir(parents=True)
    path.write_text('{"chunk": ' + c.model_dump_json() + "}", encoding="utf-8")
    item = lambda n, **more: ExactItem(id=n, match="game_1", first=595, last=615, width=9, height=9, at=(1, 1), **more)  # noqa: E731
    about = {"window": w.id, "touch": "t603", "ours": 603, "theirs": 600, "kind": "found"}
    labels = ExactLabels(tmp_path / "exact")
    labels.save_queue([item("x001", about=about), item("x002", about={"kind": "missed", "window": w.id}), item("x003", about=about, repeats="x001")])
    labels.answer("x001", ExactAnswer(verdict="frame", frame=604))
    labels.answer("x002", ExactAnswer(verdict="nobody"))
    labels.answer("x003", ExactAnswer(verdict="frame", frame=605))
    out = bench.score_frames([w], tmp_path, labels.root)
    assert out["twice"] == [1] and out["said"] == {"found": {"frame": 1}, "made up": {}, "missed": {"nobody": 1}}
    row, = out["rows"]
    assert (row["off"], row["chance"], row["chance_within_one"], row["listed"]) == (-1, 0.6, 0.9, True)
    assert SimpleNamespace(**row).theirs == 600
