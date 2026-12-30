"""Passes whose exact frame is to be marked by hand, to fit the frame model on
(``evaluation contact-marks``).

The frame model (``passes.refine``) picks the contact frame out of the nine
round a pass the search found. It was fitted on 31 of them. No dataset gives the
exact frame (``docs/experiments/contact-frame-data.md``), but two say about
where the passes are, and a person then marks the frame:

- **broadcast**: training matches of SN-PCBAS-2026 (``pcbas``), in the windows
  ``pass-reliability run --split train`` searched;
- **fixed camera**: clips of the training matches of SoccerTrack v2
  (``soccertrack``), which look like what a club films.

Steps::

    uv run --no-sync python -m backend.vision.evaluation contact-marks fetch
    uv run --no-sync python -m backend.vision.evaluation contact-marks find
    uv run --no-sync python -m backend.vision.evaluation contact-marks queue

``fetch`` gets the SoccerTrack clips, ``find`` looks for the ball round each of
their labelled passes, and ``queue`` lines up the moments for the developer
tools (Labels, "Exact frame of a pass").

**Only passes the search finds too** are lined up: the frame model is never
asked about others, so a mark on one could not be used. In the SoccerTrack
clips the touch must also be where the pass is labelled (``REACH_M``), as at
night the ball detector takes floodlights for balls.

**The order** is random, and any first part of it is half broadcast and half
fixed camera, spread evenly over the matches (``in_order``). ``GOAL`` marks are
enough; the rest are there for whoever wants to go on.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..passes.exact import DEFAULT_TRAIN, ExactItem, ExactLabels
from .pass_reliability_benchmark import BEFORE, CUT, SHOWN, Window, _paths, ball_at, load_evidence, score_window, source_of, windows_of
from .pcbas import DEFAULT_PCBAS_CACHE, match_names, read_match
from .soccertrack import DEFAULT_SOCCERTRACK, Clip, clips, fetch, labelled_passes

SEED = 11
#: Moments of each kind of camera, and how many marks are enough.
EACH, GOAL = 150, 100
#: The windows of the training matches that were searched.
WINDOWS = 60

#: The SoccerTrack picture round a pass that the ball is looked for in (pixels),
#: enlarged this many times: a ball is then as large as in a broadcast.
VIEW, ENLARGED = (640, 360), 2
#: Frames looked at either side of the label.
SIDE = 22
#: A touch this near the label in time (frames) and place (metres) is the
#: labelled pass, when at least this sure. Low, as the label vouches for it: the
#: ball alone, small and far, makes few sure ones.
NEAR, REACH_M, SURE = 8, 8.0, 0.15
#: Two touches this near (frames) are the same one, seen round two labels.
SAME = 3


@dataclass(frozen=True)
class Moment:
    source: str
    match: str
    #: The frame ours picked, the labelled one, and where the ball is (pixels).
    ours: int
    theirs: int
    at: tuple[float, float]
    #: What is needed to look at it again: the window, or the clip.
    where: str
    touch: str

    @property
    def about(self) -> dict:
        return {"kind": "found", **{k: v for k, v in asdict(self).items() if k not in ("match", "at")}}


# --- broadcast -----------------------------------------------------------------------


def _broadcast(w: Window) -> list[Moment]:
    """The passes of a window that both have, decided with the models now in use."""
    from .touch_refit import decide_again

    match = read_match("train", w.match)
    chunk = decide_again(load_evidence(_paths(DEFAULT_PCBAS_CACHE, w)[1]), w.first, w.last)
    touches = {t.frame_index: t for t in chunk.touches}
    out = []
    for row in score_window(w, chunk, match)["rows"]:
        if row.get("how") == "found" and (ball := ball_at(touches[row["ours"]])) is not None:
            out.append(Moment("broadcast", w.match, row["ours"], row["frame"], ball, w.id, touches[row["ours"]].id))
    return out


def broadcast_moments(workers: int = 6) -> list[Moment]:
    windows = windows_of([read_match("train", n) for n in match_names("train")], WINDOWS)
    windows = [w for w in windows if _paths(DEFAULT_PCBAS_CACHE, w)[1].is_dir()]
    with ProcessPoolExecutor(workers) as pool:
        return [m for found in pool.map(_broadcast, windows) for m in found]


# --- fixed camera --------------------------------------------------------------------


def corner(at: tuple[float, float], view: tuple[int, int], size: tuple[int, int], move=(0, 0)) -> tuple[int, int]:
    """The top left corner of a ``view`` round ``at``, inside a picture of ``size``."""
    return tuple(int(np.clip(at[i] - view[i] / 2 + move[i], 0, size[i] - view[i])) for i in (0, 1))


def _found_file(clip: Clip) -> Path:
    return clip.path.with_suffix(".found.json")


def find_in(clip: Clip, detector, threshold: float | None, model) -> list[dict]:
    """Every labelled pass of the clip: the touches found round it (their frame,
    place and how sure), by the ball's path alone."""
    import cv2

    from ..calibration.camera_tracking.source import ArrayFrames
    from ..passes.pipeline import ScanSettings, scan_chunk

    labelled = [p for p in labelled_passes(clip) if clip.frames[0] <= p.frame - SIDE and p.frame + SIDE <= clip.frames[-1]]
    if not labelled:
        return []
    round_each: list[list[np.ndarray]] = [[] for _ in labelled]
    corners: list[tuple[int, int]] = []
    out = []

    def look(i: int) -> None:
        p, (x, y) = labelled[i], corners[i]
        chunk = scan_chunk(ArrayFrames(round_each[i], fps=25.0), 0, 2 * SIDE, (0, 2 * SIDE), detector, None, None,
                           settings=ScanSettings(), fps=25.0, ball_threshold=threshold, model=model)
        round_each[i] = []
        touches = []
        for t in chunk.touches:
            ball = ball_at(t)
            if ball is not None:
                place = (ball[0] / ENLARGED + x, ball[1] / ENLARGED + y)
                touches.append({"id": t.id, "frame": p.frame - SIDE + t.frame_index, "at": place,
                                "confidence": round(t.confidence, 3), "metres": round(clip.picture.metres(p.on_pitch, place), 1)})
        out.append({"label": p.frame, "kind": p.kind, "player": p.player, "touches": touches})

    wanted = {f for p in labelled for f in range(p.frame - SIDE, p.frame + SIDE + 1)}
    for frame, image in clip.read(wanted):
        if not corners:
            size = (image.shape[1], image.shape[0])
            corners = [corner(p.at, VIEW, size) for p in labelled]
        for i, p in enumerate(labelled):
            if abs(frame - p.frame) <= SIDE:
                x, y = corners[i]
                round_each[i].append(cv2.resize(image[y:y + VIEW[1], x:x + VIEW[0]], None, fx=ENLARGED, fy=ENLARGED,
                                                interpolation=cv2.INTER_CUBIC))
                if frame == p.frame + SIDE:
                    look(i)
    return out


def find(root: Path = DEFAULT_SOCCERTRACK) -> int:
    """Look for the ball in every clip not looked at yet."""
    from backend.api.ball_tracking import default_ball_detector

    from ..passes.scoring import default_model

    todo = [c for c in clips(root) if not _found_file(c).is_file()]
    if not todo:
        print("Every clip was looked at before.")
        return 0
    detector, threshold, warning = default_ball_detector()
    if warning:
        raise RuntimeError(warning)
    model = default_model(False)
    for clip in todo:
        found = find_in(clip, detector, threshold, model)
        _found_file(clip).write_text(json.dumps(found, indent=1), encoding="utf-8")
        print(f"{clip.name}: {len(matched(found))} of {len(found)} passes found", flush=True)
    return 0


def matched(found: list[dict]) -> list[tuple[dict, dict]]:
    """Each labelled pass with the touch that is it. One touch is only one pass:
    the one labelled nearest to it."""
    pairs = []
    for p in found:
        near = [t for t in p["touches"] if abs(t["frame"] - p["label"]) <= NEAR and t["confidence"] >= SURE and t["metres"] <= REACH_M]
        if near:
            pairs.append((p, min(near, key=lambda t: abs(t["frame"] - p["label"]))))
    out: list[tuple[dict, dict]] = []
    for p, t in sorted(pairs, key=lambda two: abs(two[1]["frame"] - two[0]["label"])):
        if all(abs(t["frame"] - other["frame"]) > SAME for _, other in out):
            out.append((p, t))
    return sorted(out, key=lambda two: two[1]["frame"])


def fixed_moments(root: Path = DEFAULT_SOCCERTRACK) -> list[Moment]:
    out = []
    for clip in clips(root):
        if _found_file(clip).is_file():
            for p, t in matched(json.loads(_found_file(clip).read_text(encoding="utf-8"))):
                out.append(Moment("fixed", clip.match, t["frame"], p["label"], tuple(t["at"]), clip.name, t["id"]))
    return out


# --- the queue -----------------------------------------------------------------------


def evenly(moments: list[Moment], count: int, rng: np.random.Generator) -> list[Moment]:
    """``count`` of them, as even over the matches as there are enough, in an
    order whose every first part is even too: one of each match in turn, the
    matches in another order each turn."""
    left = {}
    for m in moments:
        left.setdefault(m.match, []).append(m)
    left = {k: [v[i] for i in rng.permutation(len(v))] for k, v in sorted(left.items())}
    out: list[Moment] = []
    while len(out) < count and any(left.values()):
        names = [n for n, v in left.items() if v]
        out += [left[names[i]].pop() for i in rng.permutation(len(names))]
    return out[:count]


def in_order(broadcast: list[Moment], fixed: list[Moment], each: int = EACH, seed: int = SEED) -> list[Moment]:
    """The order to mark them in: two by two, one of each camera, either first.
    When one camera has fewer than ``each``, more of the other come at the end."""
    rng = np.random.default_rng(seed)
    some, others = evenly(broadcast, 2 * each, rng), evenly(fixed, 2 * each, rng)
    both = min(each, len(some), len(others))
    out = []
    for two in zip(some[:both], others[:both]):
        out += [two[i] for i in rng.permutation(2)]
    return (out + some[both:] + others[both:])[:2 * each]


@dataclass(frozen=True)
class Cut:
    """A moment's pictures: their name, first frame, and how far the ball is
    from their middle."""

    name: str
    moment: Moment
    first: int
    move: tuple[int, int]

    @property
    def last(self) -> int:
        return self.first + SHOWN - 1


def _write(cut: Cut, frame: int, image: np.ndarray, folder: Path) -> ExactItem:
    """Write one picture, the part of ``image`` round the ball. The fixed
    camera's are enlarged as they were for the search."""
    from PIL import Image

    m = cut.moment
    larger = ENLARGED if m.source == "fixed" else 1
    view = (CUT[0] // larger, CUT[1] // larger)
    x, y = corner(m.at, view, (image.shape[1], image.shape[0]), (cut.move[0] / larger, cut.move[1] / larger))
    picture = Image.fromarray(image[y:y + view[1], x:x + view[0]])
    if larger > 1:
        picture = picture.resize(CUT, Image.Resampling.LANCZOS)
    path = folder / cut.name / f"{frame}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    picture.save(path, quality=92)
    return ExactItem(id=cut.name, match=m.match, first=cut.first, last=cut.last, width=CUT[0], height=CUT[1],
                     at=(round((m.at[0] - x) * larger, 1), round((m.at[1] - y) * larger, 1)), about=m.about)


def _write_all(job: tuple[str, str, list[Cut], Path]) -> list[ExactItem]:
    """All the moments of one broadcast match, or of one clip, a frame at a time."""
    source, where, cuts, folder = job
    wanted = sorted({f for c in cuts for f in range(c.first, c.last + 1)})
    if source == "broadcast":
        video = source_of(read_match("train", where))
        images = ((f, video.image(f)) for f in wanted)
    else:
        images = next(c for c in clips() if c.name == where).read(set(wanted))
    items = {}
    for frame, image in images:
        for c in cuts:
            if c.first <= frame <= c.last:
                items[c.name] = _write(c, frame, image, folder)
    return list(items.values())


def make_queue(root: Path = DEFAULT_TRAIN, workers: int = 4) -> int:
    labels = ExactLabels(root)
    if labels.answers():
        print(f"{root} has answers already: they belong to the queue that is there.", file=sys.stderr)
        return 1
    broadcast, fixed = broadcast_moments(), fixed_moments()
    moments = in_order(broadcast, fixed)
    print(f"{len(broadcast)} broadcast and {len(fixed)} fixed camera passes to choose from; {len(moments)} lined up.", flush=True)
    rng = np.random.default_rng([SEED, 1])
    jobs: dict[tuple[str, str], list[Cut]] = {}
    for n, m in enumerate(moments):
        # The contact is not at the same place in each, nor the ball in the middle.
        first = int(m.ours - rng.integers(BEFORE[0], BEFORE[1] + 1))
        move = tuple(int(v) for v in rng.integers(-60, 61, 2))
        key = (m.source, m.match if m.source == "broadcast" else m.where)
        jobs.setdefault(key, []).append(Cut(f"t{n + 1:03d}", m, first, move))
    # Made beside the ones there, which are replaced when all are done.
    folder = root / "frames.new"
    shutil.rmtree(folder, ignore_errors=True)
    with ProcessPoolExecutor(workers) as pool:
        items = [i for made in pool.map(_write_all, [(*k, v, folder) for k, v in jobs.items()]) for i in made]
    items.sort(key=lambda i: i.id)
    missing = [f"{i.id}/{f}" for i in items for f in range(i.first, i.last + 1) if not (folder / i.id / f"{f}.jpg").is_file()]
    if missing or len(items) != len(moments):
        print(f"Pictures are missing ({len(missing)}: {missing[:5]}); the set there is left as it was.", file=sys.stderr)
        return 1
    shutil.rmtree(root / "frames", ignore_errors=True)
    folder.rename(root / "frames")
    labels.save_queue(items, min(GOAL, len(items)))
    print(f"{len(items)} moments to mark in {root}: {dict(Counter(i.about['source'] for i in items))}. {labels.goal()} are enough.")
    return 0


def add_arguments(parser) -> None:
    parser.add_argument("step", choices=("fetch", "find", "queue"))


def main(args) -> int:
    return {"fetch": fetch, "find": find, "queue": make_queue}[args.step]()
