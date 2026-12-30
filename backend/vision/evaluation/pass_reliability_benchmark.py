"""How often would the app's pass search leave someone with nothing to
correct? (``evaluation pass-reliability``, on SN-PCBAS-2026.)

**What is measured.** Someone goes roughly to a pass, stops, and has the five
seconds either side searched (**Find passes**). So each **window** is made round one labelled pass:
the stop is up to ``STOP_REACH`` frames from it, at random, and the window is
what the app would search from there (``windows_of``; the same for the same
seed, spread evenly over the matches). The app's own scan (its networks,
settings and thresholds) then searches it whole, and the result is compared
with every labelled action in the window (``score``):

- **missed**: a labelled pass, cross, throw-in or header with no likely pass
  of ours near it;
- **made up**: a likely pass of ours where nobody was labelled playing the
  ball, in frames that show the game (the labels cover the live wide view
  only: a replay's passes are real, and counted apart);
- **the pass meant**: whether the likeliest one near the stop (``picked_of``) is
  the labelled one nearest it.

The labels say that a pass happened and who played it, not its exact frame
(``pcbas``), so ours counts as the same within ``NEAR`` frames. The exact
frame is scored on hand labels (``passes.exact``).

**Steps**, each kept, so that a run can be stopped and gone on with::

    uv run --no-sync python -m backend.vision.evaluation pass-reliability shift
    uv run --no-sync python -m backend.vision.evaluation pass-reliability run
    uv run --no-sync python -m backend.vision.evaluation pass-reliability score
    uv run --no-sync python -m backend.vision.evaluation pass-reliability queue
    uv run --no-sync python -m backend.vision.evaluation pass-reliability frames
    uv run --no-sync python -m backend.vision.evaluation pass-reliability fit --split train

``run`` saves for each window what the scan found (``ScanChunk``), how long
each part took, and all the networks saw (``Evidence``), so that other settings
or models can be tried on it without the networks. ``queue`` lines up moments
to be marked by hand (``passes.exact``; the developer tools' Labels tab), and
``frames`` scores the frames ours picked against the answers. ``fit`` fits the
touch model on the training matches (``touch_refit``), and ``again`` decides
every window anew with the models now in use, without the networks (what was
found before is kept beside it).
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from itertools import zip_longest
from pathlib import Path

import numpy as np

from ..ball.models import BallTrack
from ..passes.exact import DEFAULT_EXACT
from ..passes.interaction import PersonPose
from ..passes.models import ScanChunk, TouchRecord
from ..passes.pipeline import Evidence
from ..passes.spotter import SpotterScores
from .pcbas import DEFAULT_PCBAS_CACHE, FPS, Action, Match, match_names, read_match, read_video

#: What is searched either side of where someone stops (seconds at 25 a second).
SIDE = 125
#: Up to this far (frames) from the pass that someone stops.
STOP_REACH = 37
#: Ours and a label this near (frames) are the same.
NEAR = 8
#: Players in view for a frame to be of the live wide view.
IN_VIEW = 6
WINDOWS = 51
SEED = 5


@dataclass(frozen=True)
class Window:
    match: str
    #: The labelled pass it was made round, and where the user stops.
    target: int
    stop: int
    first: int
    last: int

    @property
    def id(self) -> str:
        return f"{self.match}-{self.stop}"


def windows_of(matches: Iterable[Match], count: int = WINDOWS, seed: int = SEED) -> list[Window]:
    """``count`` windows, the same number from each match, never overlapping.
    The first ``n`` of each match do not depend on ``count``."""
    matches = list(matches)
    out = []
    for i, m in enumerate(matches):
        rng = np.random.default_rng([seed, int(m.name.split("_")[1])])
        passes = [a.frame for a in m.actions if a.is_pass and a.box is not None]
        wanted = count // len(matches) + (i < count % len(matches))
        mine: list[Window] = []
        for target in rng.permutation(passes):
            if len(mine) == wanted:
                break
            stop = int(target + rng.integers(-STOP_REACH, STOP_REACH + 1))
            w = Window(m.name, int(target), stop, stop - SIDE, stop + SIDE)
            inside = any(a <= w.first and w.last <= b for a, b in m.halves)
            if inside and all(w.last < o.first or w.first > o.last for o in mine):
                mine.append(w)
        out.append(mine)
    # One of each match in turn: a run stopped half way is still even.
    return [w for turn in zip_longest(*out) for w in turn if w is not None]


# --- running ------------------------------------------------------------------------


def _paths(cache: Path, w: Window) -> tuple[Path, Path]:
    return cache / "scans" / f"{w.id}.json", cache / "evidence" / w.id


def save_evidence(folder: Path, evidence: Evidence) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    name = folder / str(evidence.first_frame)
    rows = [(k, p) for k, people in sorted(evidence.people.items()) for p in people]
    look = next((p.look for _, p in rows if p.look is not None), np.zeros(1))
    np.savez_compressed(
        name.with_suffix(".npz"), looked=np.array(sorted(evidence.people), np.int32),
        posed=np.array(sorted(evidence.posed), np.int32), frame=np.array([k for k, _ in rows], np.int32),
        box=np.array([p.box for _, p in rows], np.float32).reshape(-1, 4),
        pose=np.array([p.pose if p.pose is not None else np.full((52, 3), np.nan) for _, p in rows],
                      np.float32).reshape(-1, 52, 3),
        kind=np.array([p.class_name for _, p in rows], "U16"), score=np.array([p.score for _, p in rows], np.float32),
        look=np.array([p.look if p.look is not None else np.full(look.shape, np.nan) for _, p in rows], np.float32),
        swatch=np.array([p.swatch if p.swatch is not None else np.full(3, np.nan) for _, p in rows], np.float32),
        spotter=evidence.spotter.probs.astype(np.float32) if evidence.spotter is not None else np.zeros((0, 13)))
    with gzip.open(name.with_suffix(".track.json.gz"), "wt", encoding="utf-8") as f:
        f.write(evidence.track.model_dump_json())


def load_evidence(folder: Path) -> list[Evidence]:
    out = []
    for path in sorted(folder.glob("*.npz"), key=lambda p: int(p.stem)):
        with gzip.open(path.with_suffix(".track.json.gz"), "rt", encoding="utf-8") as f:
            track = BallTrack.model_validate_json(f.read())
        with np.load(path) as d:
            d = {k: d[k] for k in d.files}
        posed = frozenset(int(k) for k in d["posed"])
        people: dict[int, list[PersonPose]] = {int(k): [] for k in d["looked"]}
        for i, k in enumerate(d["frame"]):
            seen = np.isfinite(d["look"][i]).all()
            people[int(k)].append(PersonPose(
                None, d["box"][i].astype(float), d["pose"][i].astype(float) if int(k) in posed else None,
                str(d["kind"][i]), float(d["score"][i]), d["look"][i].astype(float) if seen else None,
                d["swatch"][i].astype(float) if seen else None))
        scores = SpotterScores(0, d["spotter"].astype(float)) if len(d["spotter"]) else None
        out.append(Evidence(int(path.stem), track, people, posed, scores))
    return out


class Clock:
    """How long each part of a scan took, from its progress reports."""

    def __init__(self) -> None:
        self.spent: Counter = Counter()
        self._at, self._part = time.perf_counter(), "cuts"

    def report(self, stage: str, done: int, total: int) -> None:
        now = time.perf_counter()
        # The first report of the actions follows the cuts, and the ball's first comes before its first frame.
        first = stage != self._part
        self.spent["cuts" if first and stage == "actions" else self._part if first and not done else stage] += now - self._at
        self._at, self._part = now, stage

    def finish(self) -> None:
        self.spent["passes"] += time.perf_counter() - self._at


def app_networks():
    """The networks and models exactly as the app's scan uses them."""
    from backend.api.ball_tracking import default_ball_detector
    from backend.api.ground_positions import CONTACT_NETWORK, PoseService
    from backend.api.player_tracking import _default_detector

    from ..passes.refine import default_frame_model
    from ..passes.scoring import default_model
    from ..passes.spotter import shared_spotter

    ball, threshold, warning = default_ball_detector()
    if warning:
        raise RuntimeError(warning)
    return dict(ball_detector=ball, player_detector=_default_detector(),
                estimator=PoseService(network=CONTACT_NETWORK).estimator(), ball_threshold=threshold,
                spotter=shared_spotter(), model=default_model(True, with_spotter=True),
                frame_model=default_frame_model())


def source_of(match: Match, cache_bytes: int = 96 * 1024 * 1024):
    from ..calibration.camera_tracking import ReaderFrames
    from ..video import FrameCache, FrameReader

    return ReaderFrames(FrameReader(read_video(match.split, match.name), cache=FrameCache(cache_bytes),
                                    cache_key=("pcbas", match.name)))


def run(matches: list[Match], windows: list[Window], cache: Path) -> int:
    """Scan every window not done yet. A file ``<cache>/stop`` ends it after
    the one it is at."""
    from ..passes.eyes import warm_up
    from ..passes.pipeline import ScanSettings, scan_chunk

    todo = [w for w in windows if not _paths(cache, w)[0].is_file()]
    print(f"{len(windows) - len(todo)} of {len(windows)} windows done before.", flush=True)
    if not todo:
        return 0
    networks, sources = app_networks(), {}
    warm_up(networks["ball_detector"], networks["player_detector"], networks["estimator"], networks["spotter"])
    for n, w in enumerate(todo):
        if (cache / "stop").exists():
            print("Stopped: there is a file named stop.", flush=True)
            return 0
        match = next(m for m in matches if m.name == w.match)
        if w.match not in sources:
            sources[w.match] = source_of(match)
        source = sources[w.match]
        path, folder = _paths(cache, w)
        clock, started = Clock(), time.perf_counter()
        chunk = scan_chunk(source, w.first, w.last, (w.first, w.last), settings=ScanSettings(), fps=source.frame_rate,
                           progress=clock.report, keep=lambda e: save_evidence(folder, e), **networks)
        clock.finish()
        took = time.perf_counter() - started
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json.dumps({"window": asdict(w), "seconds": round(took, 1),
                                     "parts": {k: round(v, 1) for k, v in clock.spent.items()},
                                     "chunk": chunk.model_dump(mode="json")}).encode("utf-8"))
        shown = [p.frame_index - w.first for p in chunk.passes or [] if p.shown]
        labelled = [a.frame - w.first for a in match.between(w.first, w.last) if a.is_pass]
        print(f"[{n + 1}/{len(todo)}] {w.id}: {took:.0f} s { {k: round(v) for k, v in clock.spent.items()} }"
              f" ours {shown} labelled {labelled}", flush=True)
    return 0


# --- the one-frame shift ------------------------------------------------------------


def check_shift(matches: list[Match], per_half: int = 8, reach: int = 4) -> dict:
    """In frames where the camera pans fast, the shift at which the labelled
    boxes lie best on the people our detector sees (``pcbas.SHIFTS``).
    ``matches`` are read with a shift of 0."""
    from backend.api.player_tracking import _default_detector

    detector = _default_detector()
    centre = lambda b: (b[0] + b[2]) / 2  # noqa: E731
    out = {}
    for m in matches:
        source = source_of(m)
        for half, (a, b) in enumerate(m.halves, 1):
            speed = {}
            for f in range(a + 10, b - 10, 5):
                before, after = m.people(f - 4), m.people(f + 4)
                same = before.keys() & after.keys()
                if len(same) >= 5:
                    speed[f] = abs(float(np.median([centre(after[p]) - centre(before[p]) for p in same]))) / 8
            picked: list[int] = []
            # The fastest pans of each of ``per_half`` equal parts, so that a drift would show.
            for part in np.array_split(np.array(sorted(speed)), per_half):
                likely = [f for f in part if 6 <= speed[f] <= 25]
                if likely:
                    picked.append(int(max(likely, key=lambda f: speed[f])))
            best, off = [], {s: [] for s in range(-reach, reach + 1)}
            for f in picked:
                seen = np.array([d.box.as_list() for d in detector.detect(source.image(f)).detections
                                 if d.class_name != "ball"], float)
                here = {}
                for s in off:
                    gaps = [abs(centre(seen[np.argmin(np.abs(seen - box).sum(axis=1))]) - centre(box))
                            for box in m.people(f + s).values()] if len(seen) else []
                    if len(gaps) >= 5:
                        here[s] = float(np.median(gaps))
                        off[s].append(here[s])
                if here:
                    best.append(min(here, key=here.get))
            out[f"{m.name} half {half}"] = {"best": best, "median_px": {s: round(float(np.median(v)), 1)
                                                                        for s, v in off.items() if v}}
            print(f"{m.name} half {half}: best shift in each of {len(best)} pans {best}; "
                  f"median px off {out[f'{m.name} half {half}']['median_px']}", flush=True)
        source.reader.close()
    return out


# --- scoring ------------------------------------------------------------------------


@dataclass(frozen=True)
class Found:
    """One of ours: a likely pass, or any likely touch."""

    frame: int
    confidence: float
    box: tuple[float, float, float, float] | None
    is_pass: bool


def found_in(chunk: ScanChunk) -> list[Found]:
    out = [Found(t.frame_index, t.pass_confidence if t.likely_pass else t.confidence, t.toucher_box, bool(t.likely_pass))
           for t in chunk.touches if t.likely_pass or t.shown]
    return sorted(out, key=lambda f: f.frame)


def pair(ours: list[int], theirs: list[int], near: int = NEAR) -> dict[int, int]:
    """Index in ``ours`` -> index in ``theirs``: as many pairs within ``near``
    as can be, and of those the closest together."""
    from scipy.optimize import linear_sum_assignment

    if not ours or not theirs:
        return {}
    apart = np.abs(np.subtract.outer(np.array(ours, float), np.array(theirs, float)))
    cost = np.where(apart <= near, apart, 1000.0)
    return {int(i): int(j) for i, j in zip(*linear_sum_assignment(cost)) if apart[i, j] <= near}


#: The pass someone who stopped here most likely means: the likeliest, each
#: second from the stop making it so many times less likely as e to one over
#: this. Chosen on the training matches (``touch_refit.pick_rules``).
PICK_S = 1.0


def picked_of(passes: list[Found], stop: int, seconds: float = PICK_S) -> Found:
    return max(passes, key=lambda f: f.confidence * np.exp(-abs(f.frame - stop) / (FPS * seconds)))


def _iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return w * h / (area - w * h)


def score_window(w: Window, chunk: ScanChunk, match: Match, pick_s: float = PICK_S) -> dict:
    """``edge``: what is this near the window's ends is left out, as the other
    of a pair may lie beyond."""
    edge = NEAR
    actions = match.between(w.first + edge, w.last - edge)
    ours = found_in(chunk)
    passes = [f for f in ours if f.is_pass]
    c: Counter = Counter(windows=1)
    rows = []

    def live(frame: int) -> bool:
        return len(match.people(frame)) >= IN_VIEW

    # Missed: every labelled pass against our likely passes, then what else we had there.
    labelled = [a for a in match.between(w.first, w.last) if a.is_pass]
    by_pass = {j: i for i, j in pair([f.frame for f in passes], [a.frame for a in labelled]).items()}
    by_touch = {j: i for i, j in pair([f.frame for f in ours], [a.frame for a in labelled]).items()}
    everything = pair([t.frame_index for t in chunk.touches], [a.frame for a in labelled])
    for j, a in enumerate(labelled):
        if a not in actions:
            continue
        c["labelled"] += 1
        c[f"labelled {a.kind}"] += 1
        how = "found" if j in by_pass else "a touch, not a pass" if j in by_touch else (
            "unlikely" if j in everything.values() else "nothing there")
        c[how] += 1
        c[f"{how} {a.kind}"] += 1
        row = {"window": w.id, "frame": a.frame, "kind": a.kind, "player": a.player, "how": how}
        if j in by_pass:
            f = passes[by_pass[j]]
            row |= {"ours": f.frame, "confidence": f.confidence}
            if a.box is not None and f.box is not None:
                box = match.people(f.frame).get(a.player, np.array(a.box))
                row["right player"] = bool(_iou(box, f.box) >= 0.3)
                c["player checked"] += 1
                c["right player"] += row["right player"]
        rows.append(row)

    # Made up: every likely pass of ours against all that was labelled.
    known = match.between(w.first, w.last)
    paired = pair([f.frame for f in passes], [a.frame for a in known])
    for i, f in enumerate(passes):
        if not w.first + edge <= f.frame <= w.last - edge:
            continue
        c["shown"] += 1
        if i in paired:
            kind = known[paired[i]]
            what = "a pass" if kind.is_pass or kind.kind == "shot" else f"a {kind.kind}"
        else:
            what = "nothing labelled" if live(f.frame) else "outside the live view"
        c[f"shown: {what}"] += 1
        rows.append({"window": w.id, "ours": f.frame, "confidence": f.confidence, "shown": what})

    # The pass meant.
    wanted = min(labelled, key=lambda a: abs(a.frame - w.stop))
    c["meant"] += 1
    if passes:
        picked = picked_of(passes, w.stop, pick_s)
        right = abs(picked.frame - wanted.frame) <= NEAR
        c["picked right"] += right
        rank = sorted(passes, key=lambda f: abs(f.frame - w.stop))[:3]
        c["among the three nearest"] += any(abs(f.frame - wanted.frame) <= NEAR for f in rank)
        rows.append({"window": w.id, "stop": w.stop, "meant": wanted.frame, "picked": picked.frame, "right": right})
    return {"counts": dict(c), "rows": rows}


def share(c: Counter, part: str, of: str) -> str:
    n = c[of]
    return f"{c[part]} of {n} ({100 * c[part] / n:.0f}%)" if n else "none"


def report(scored: list[dict], seconds: list[float]) -> str:
    c: Counter = Counter()
    for s in scored:
        c.update(s["counts"])
    offs = [r["ours"] - r["frame"] for s in scored for r in s["rows"] if "ours" in r and "frame" in r]
    lines = [f"{c['windows']} windows, {np.median(seconds):.0f} s each (median)" if seconds else f"{c['windows']} windows",
             f"labelled passes found as likely passes: {share(c, 'found', 'labelled')}"]
    for how in ("a touch, not a pass", "unlikely", "nothing there"):
        lines.append(f"  otherwise {how}: {c[how]}")
    for kind in ("pass", "cross", "throw-in", "header"):
        lines.append(f"  {kind}: found {share(c, f'found {kind}', f'labelled {kind}')}")
    lines.append(f"right player: {share(c, 'right player', 'player checked')}")
    lines.append(f"likely passes shown: {c['shown']}")
    for key in sorted(k for k in c if k.startswith("shown: ")):
        lines.append(f"  {key[7:]}: {share(c, key, 'shown')}")
    lines.append(f"the pass meant is the one picked: {share(c, 'picked right', 'meant')}; "
                 f"among the three nearest: {share(c, 'among the three nearest', 'meant')}")
    if offs:
        lines.append(f"ours less their frame: median {np.median(offs):+.0f}, within 2 {np.mean(np.abs(offs) <= 2):.0%} "
                     "(their frames are not exact)")
    return "\n".join(lines)


def score(matches: list[Match], windows: list[Window], cache: Path) -> dict:
    by_name = {m.name: m for m in matches}
    scored, seconds = [], []
    for w in windows:
        path = _paths(cache, w)[0]
        if not path.is_file():
            continue
        saved = json.loads(path.read_text(encoding="utf-8"))
        seconds.append(saved["seconds"])
        chunk = ScanChunk.model_validate(saved["chunk"])
        scored.append({"window": w.id, **score_window(w, chunk, by_name[w.match])})
    print(report(scored, seconds))
    return {"windows": scored}


# --- the exact frames, marked by hand ------------------------------------------------

#: Moments to mark: passes both have, those only we have, and those only they have.
QUEUE = {"found": 75, "made up": 15, "missed": 10}
REPEATS = 20
#: A moment's frames, and how many of them at least and at most come before where the contact is thought to be.
SHOWN, BEFORE = 25, (8, 16)
#: The part of the picture that is kept, round the ball (pixels).
CUT = (960, 540)


def ball_at(touch: TouchRecord) -> tuple[float, float] | None:
    """Where the ball is in the touch's frame, if it is known."""
    if touch.refinement is None:
        return touch.point
    return next((f.ball for f in touch.refinement.frames if f.frame_index == touch.frame_index), None)


def queue_items(scored: list[dict], chunks: dict[str, ScanChunk], matches: dict[str, Match], seed: int = SEED) -> list[dict]:
    """The moments to mark, in the order to mark them: ``match``, the first of
    its frames, where the ball is, what it was made from, and the place in the
    list of the one it repeats."""
    rng = np.random.default_rng([seed, 1])
    kinds: dict[str, list[dict]] = {k: [] for k in QUEUE}
    for s in scored:
        name = s["window"].rsplit("-", 1)[0]
        touches = {t.frame_index: t for t in chunks[s["window"]].touches}
        for r in s["rows"]:
            touch = touches.get(r.get("ours"))
            ball = ball_at(touch) if touch is not None else None
            about = {"window": s["window"], "ours": r.get("ours"), "touch": touch.id if touch is not None else None}
            if r.get("how") == "found" and ball is not None:
                kinds["found"].append({"match": name, "frame": r["ours"], "at": ball, "about": about | {"theirs": r["frame"], "kind": "found"}})
            elif r.get("shown") == "nothing labelled" and ball is not None:
                kinds["made up"].append({"match": name, "frame": r["ours"], "at": ball, "about": about | {"kind": "made up"}})
            elif "how" in r and r["how"] != "found":
                box = matches[name].people(r["frame"]).get(r["player"])
                if box is not None:
                    kinds["missed"].append({"match": name, "frame": r["frame"], "at": ((box[0] + box[2]) / 2, box[3]),
                                            "about": about | {"theirs": r["frame"], "kind": "missed", "how": r["how"]}})
    picked = [m for k, n in QUEUE.items() for m in (kinds[k][i] for i in rng.permutation(len(kinds[k]))[:n])]
    order = [picked[i] for i in rng.permutation(len(picked))]
    out = [dict(m, repeats=None) for m in order]
    again = [i for i in rng.permutation(len(order)) if order[i]["about"]["kind"] == "found"][:REPEATS]
    # The second time comes at least a third of the way on, in the order of the first.
    for n, i in enumerate(sorted(again)):
        out.insert(min(max(i + len(order) // 3 + n, 0), len(out)), dict(order[i], repeats=order[i]))
    for m in out:
        m["first"] = int(m["frame"] - rng.integers(BEFORE[0], BEFORE[1] + 1))
        m["place"] = [int(v) for v in rng.integers(-60, 61, 2)]
    return out


def make_queue(matches: list[Match], windows: list[Window], cache: Path, root: Path) -> int:
    from PIL import Image

    from ..passes.exact import ExactItem, ExactLabels

    labels = ExactLabels(root)
    if labels.answers():
        print(f"{root} has answers already: they belong to the queue that is there.", file=sys.stderr)
        return 1
    scored = score(matches, windows, cache)["windows"]
    chunks = {w.id: ScanChunk.model_validate(json.loads(_paths(cache, w)[0].read_text(encoding="utf-8"))["chunk"])
              for w in windows if _paths(cache, w)[0].is_file()}
    by_name = {m.name: m for m in matches}
    moments = queue_items(scored, chunks, by_name)
    items, ids = [], {}
    sources = {}
    for n, m in enumerate(moments):
        name = f"x{n + 1:03d}"
        if m["repeats"] is None:
            ids[(m["match"], m["frame"])] = name
    for n, m in enumerate(moments):
        name = f"x{n + 1:03d}"
        if m["match"] not in sources:
            sources[m["match"]] = source_of(by_name[m["match"]])
        source = sources[m["match"]]
        x = int(np.clip(m["at"][0] - CUT[0] / 2 + m["place"][0], 0, source.width - CUT[0]))
        y = int(np.clip(m["at"][1] - CUT[1] / 2 + m["place"][1], 0, source.height - CUT[1]))
        first, last = m["first"], m["first"] + SHOWN - 1
        for f in range(first, last + 1):
            path = root / "frames" / name / f"{f}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(source.image(f)[y:y + CUT[1], x:x + CUT[0]]).save(path, quality=92)
        items.append(ExactItem(id=name, match=m["match"], first=first, last=last, width=CUT[0], height=CUT[1],
                               at=(round(m["at"][0] - x, 1), round(m["at"][1] - y, 1)), about=m["about"],
                               repeats=ids[(m["match"], m["frame"])] if m["repeats"] is not None else None))
    labels.save_queue(items)
    kinds = Counter(i.about["kind"] for i in items if i.repeats is None)
    print(f"{len(items)} moments to mark in {root}: {dict(kinds)}, and {sum(i.repeats is not None for i in items)} of them again.")
    return 0


def score_frames(windows: list[Window], cache: Path, root: Path) -> dict:
    """The frames ours picked, and theirs, against those marked by hand."""
    from ..passes.exact import load_exact, own_agreement

    chunks = {}
    for w in windows:
        path = _paths(cache, w)[0]
        if path.is_file():
            chunks[w.id] = {t.id: t for t in ScanChunk.model_validate(
                json.loads(path.read_text(encoding="utf-8"))["chunk"]).touches}
    answered = load_exact(root)
    rows, said = [], {k: Counter() for k in QUEUE}
    for item, answer in answered:
        if item.repeats is None:
            said[item.about["kind"]][answer.verdict] += 1
        if answer.frame is None or item.repeats is not None or item.about["kind"] == "missed":
            continue
        touch = chunks[item.about["window"]][item.about["touch"]]
        r = touch.refinement
        chance = {f.frame_index: f.probability for f in r.frames} if r is not None else {}
        best = touch.frame_index
        rows.append({"item": item.id, "match": item.match, "marked": answer.frame, "ours": best, "theirs": item.about.get("theirs"),
                     "off": best - answer.frame, "chance": chance.get(best),
                     "chance_within_one": round(sum(chance.get(best + d, 0.0) for d in (-1, 0, 1)), 4),
                     "listed": r is not None and answer.frame in r.candidates[:3]})
    off = np.array([r["off"] for r in rows])
    theirs = np.array([r["theirs"] - r["marked"] for r in rows if r["theirs"] is not None])
    twice = np.array(own_agreement(answered))

    def within(v: np.ndarray) -> str:
        return ", ".join(f"within {n}: {np.mean(np.abs(v) <= n):.0%}" for n in (0, 1, 2)) + f" (of {len(v)})" if len(v) else "none"

    print(f"{len(answered)} answers. The same moment marked twice, {within(twice)}")
    for kind, c in said.items():
        print(f"  {kind}: {dict(c)}")
    print(f"our best frame, {within(off)}; median {np.median(off):+.0f}" if len(off) else "none of ours was marked yet")
    print(f"their frame,    {within(theirs)}")
    if rows:
        print(f"among the three frames offered: {np.mean([r['listed'] for r in rows]):.0%}")
    return {"rows": rows, "twice": twice.tolist(), "said": {k: dict(c) for k, c in said.items()}}


# --- command line -------------------------------------------------------------------


def add_arguments(parser) -> None:
    parser.add_argument("step", choices=("shift", "run", "score", "again", "queue", "frames", "fit"))
    parser.add_argument("--split", default="val", choices=("val", "train"))
    parser.add_argument("--matches", help="Names, by comma (default: all of the split's).")
    parser.add_argument("--windows", type=int, default=WINDOWS)
    parser.add_argument("--cache", type=Path, default=DEFAULT_PCBAS_CACHE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_EXACT)
    parser.add_argument("--save", action="store_true", help="With fit: use the fitted model from now on.")
    parser.add_argument("--report", type=Path)


def main(args) -> int:
    names = args.matches.split(",") if args.matches else match_names(args.split)
    if args.step == "shift":
        return _save(check_shift([read_match(args.split, n, cache=args.cache, shift=0) for n in names]), args.report)
    matches = [read_match(args.split, n, cache=args.cache) for n in names]
    windows = windows_of(matches, args.windows)
    if args.step == "run":
        return run(matches, windows, args.cache)
    if args.step == "fit":
        from . import touch_refit

        if args.split != "train":
            print("The model is fitted on train only: val says how good it is.", file=sys.stderr)
            return 1
        model, out = touch_refit.fit(args.cache, args.split, windows)
        if args.save:
            touch_refit.save(model)
        return _save(out | {"model": model.to_json()}, args.report)
    if args.step == "again":
        from . import touch_refit

        touch_refit.decide_all_again(args.cache, windows)
        return _save(score(matches, windows, args.cache), args.report)
    if args.step == "queue":
        return make_queue(matches, windows, args.cache, args.labels)
    if args.step == "frames":
        return _save(score_frames(windows, args.cache, args.labels), args.report)
    return _save(score(matches, windows, args.cache), args.report)


def _save(out: dict, path: Path | None) -> int:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json.dumps(out, indent=1, default=str).encode("utf-8"))
        print(f"Saved to {path}.", file=sys.stderr)
    return 0
