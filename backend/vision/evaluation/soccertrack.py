"""SoccerTrack v2: whole university matches from one fixed camera that sees the
entire pitch, about 4,000 pixels across at 25 frames a second.

https://huggingface.co/datasets/atomscott/soccertrack-v2 (CC BY 4.0: credit the
authors; its terms are accepted once, on that page, and ``hf auth login`` lets
this machine in). The videos are 85 GB, so only **clips** of them are kept: a
few stretches of each training match (``fetch``), copied out of the files over
the network without decoding them. Layout::

    <root>/bas/<match>/<match>_12_class_events.json    who did what, and when
    <root>/ball/<match>_<half>_ball.npz
    <root>/raw/<match>/<match>_keypoints.json          marks of the pitch in the picture
    <root>/clips/<match>_<half>_<first frame>.mkv      and .json: its frames' numbers

**What the labels are good for.** They say that a pass was played, by whom and
about when. Judged by eye on 47 passes, the labelled frame was the contact's in
26%, within one frame in 45% and within three in 87%, two frames early as a rule
and by a different amount each time. So exact frames are marked by hand here too
(``contact_marks``). ``ball/`` is not measured but drawn in straight lines
between the labelled actions: it says where a labelled pass is played, to a few
metres, and nothing in between.

Frames are counted from 0 here; the files count from 1.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOCCERTRACK = REPO_ROOT / "data" / "samples" / "soccertrack-v2"
REPO = "atomscott/soccertrack-v2"
#: The dataset's own split. Validation (117093, 132877) and test (128057,
#: 132831) are left alone.
TRAIN = ("117092", "118575", "118576", "118577", "118578", "128058")
HALVES = ("1st", "2nd")
FPS = 25.0
PASSES = frozenset({"PASS", "HIGH PASS", "CROSS"})
#: Length and width the labels are measured on (metres), from the middle of the pitch.
PITCH = (105.0, 68.0)

#: A clip's length (seconds), and how many of each match. The first match is at
#: night, its ball hard to see, and its file twice the size.
CLIP_S = 80
CLIPS = {"117092": 2}
CLIPS_EACH = 4


@dataclass(frozen=True)
class LabelledPass:
    #: 0-based, in the half's video.
    frame: int
    kind: str
    player: str | None
    #: Where it is played: on the pitch (metres from its middle), and in the picture.
    on_pitch: tuple[float, float]
    at: tuple[float, float]


@dataclass(frozen=True)
class Clip:
    path: Path
    match: str
    half: str
    #: Its frames' numbers in the half's video, in order.
    frames: tuple[int, ...]

    @property
    def name(self) -> str:
        return self.path.stem

    @cached_property
    def picture(self) -> PitchInPicture:
        return PitchInPicture.read(self.path.parents[1], self.match)

    def read(self, wanted: set[int]):
        """``(frame, RGB image)`` of the wanted frames, in order."""
        import av

        with av.open(str(self.path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            for frame, picture in zip(self.frames, container.decode(stream), strict=False):
                if frame in wanted:
                    yield frame, picture.to_ndarray(format="rgb24")
                if frame >= max(wanted):
                    return


class PitchInPicture:
    """Where the pitch is in the picture, from the marks of it the dataset gives
    (65 a match): smooth between them, as the panorama bends straight lines."""

    def __init__(self, pitch: np.ndarray, pixels: np.ndarray) -> None:
        from scipy.interpolate import RBFInterpolator

        self._to_pixels = RBFInterpolator(pitch, pixels, kernel="thin_plate_spline")

    @classmethod
    def read(cls, root: Path, match: str) -> PitchInPicture:
        marks = json.loads((root / "raw" / match / f"{match}_keypoints.json").read_text(encoding="utf-8"))
        corner = np.array([[float(v) for v in k.strip("()").split(",")] for k in marks])
        return cls(corner - np.array(PITCH) / 2, np.array(list(marks.values()), float))

    def pixels(self, on_pitch) -> tuple[float, float]:
        x, y = self._to_pixels(np.atleast_2d(np.asarray(on_pitch, float)))[0]
        return float(x), float(y)

    def metres(self, on_pitch, at) -> float:
        """How far a place in the picture is from one on the pitch that is near it:
        by how many pixels a metre is there, each way."""
        x, y = on_pitch
        here, along, across = self._to_pixels(np.array([[x, y], [x + 1.0, y], [x, y + 1.0]], float))
        step = np.linalg.solve(np.column_stack([along - here, across - here]), np.asarray(at, float) - here)
        return float(np.hypot(*step))


def _events(root: Path, match: str, half: str) -> list[dict]:
    path = root / "bas" / match / f"{match}_12_class_events.json"
    actions = json.loads(path.read_text(encoding="utf-8"))["actions"]
    return [a for a in actions if a["gameTime"].startswith(half[0])]


def labelled_passes(clip: Clip) -> list[LabelledPass]:
    """The passes labelled in the clip whose place is known."""
    root = clip.path.parents[1]
    with np.load(root / "ball" / f"{clip.match}_{clip.half}_ball.npz") as d:
        where = np.column_stack([d["x"], d["y"]]).astype(float)
    out = []
    for a in _events(root, clip.match, clip.half):
        frame = a["frame"] - 1
        if a["label"] in PASSES and clip.frames[0] <= frame <= clip.frames[-1] and np.isfinite(where[frame]).all():
            place = (float(where[frame][0]), float(where[frame][1]))
            out.append(LabelledPass(frame, a["label"], a.get("player_id"), place, clip.picture.pixels(place)))
    return out


def clips(root: Path = DEFAULT_SOCCERTRACK) -> list[Clip]:
    """The clips fetched so far."""
    out = []
    for path in sorted((root / "clips").glob("*.mkv")):
        listed = path.with_suffix(".json")
        if listed.is_file():
            match, half, _ = path.stem.split("_")
            out.append(Clip(path, match, half, tuple(json.loads(listed.read_text(encoding="utf-8")))))
    return out


# --- fetching ------------------------------------------------------------------------


def stretches(passes: list[int], last: int, count: int, rng: np.random.Generator, length: int = int(CLIP_S * FPS)) -> list[int]:
    """The first frames of ``count`` stretches of a half, at random and apart,
    of those that hold at least the usual number of passes: a stretch with the
    ball out of play is not worth fetching."""
    starts = np.arange(0, last - length, int(FPS) * 5)
    inside = np.array([sum(s <= p < s + length for p in passes) for s in starts])
    out: list[int] = []
    for s in rng.permutation(starts[inside >= np.median(inside)]):
        if len(out) == count:
            break
        if all(abs(int(s) - o) >= length for o in out):
            out.append(int(s))
    return sorted(out)


def _fetch_clip(root: Path, match: str, half: str, first: int, length: int) -> str:
    import av
    from huggingface_hub import get_hf_file_metadata, get_token, hf_hub_url

    path = root / "clips" / f"{match}_{half}_{first}.mkv"
    if path.with_suffix(".json").is_file():
        return f"{path.name}: there already"
    url = hf_hub_url(REPO, f"videos/{match}/{match}_panorama_{half}_half.mp4", repo_type="dataset")
    partial = path.with_name(path.stem + ".part.mkv")
    partial.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    link = get_hf_file_metadata(url, token=get_token()).location
    # A connection that goes quiet fails, instead of waiting for ever.
    with av.open(link, timeout=60) as source, av.open(str(partial), "w") as target:
        stream = source.streams.video[0]
        copy = target.add_stream_from_template(stream)
        # Some files start at 1 s: frames are counted from the first one, whatever its time.
        begin = stream.start_time or 0
        source.seek(int(begin + first / FPS / stream.time_base), stream=stream)
        for packet in source.demux(stream):
            if packet.pts is None:
                break
            frame = round(float((packet.pts - begin) * stream.time_base) * FPS)
            if frame > first + length:
                break
            frames.append(frame)
            packet.stream = copy
            target.mux(packet)
    os.replace(partial, path)
    # Written last: a clip without it is not whole.
    path.with_suffix(".json").write_text(json.dumps(sorted(frames)), encoding="utf-8")
    return f"{path.name}: {len(frames)} frames, {path.stat().st_size / 1e6:.0f} MB"


def fetch(root: Path = DEFAULT_SOCCERTRACK, seed: int = 5, at_once: int = 6) -> int:
    """The labels of the training matches, and the clips not there yet."""
    from huggingface_hub import hf_hub_download

    small = [f for m in TRAIN for f in (f"bas/{m}/{m}_12_class_events.json", f"raw/{m}/{m}_keypoints.json",
                                        *(f"ball/{m}_{h}_ball.npz" for h in HALVES))]
    with ThreadPoolExecutor(at_once) as pool:
        list(pool.map(lambda f: hf_hub_download(REPO, f, repo_type="dataset", local_dir=root), small))
    jobs = []
    for match in TRAIN:
        for half in HALVES:
            with np.load(root / "ball" / f"{match}_{half}_ball.npz") as d:
                last = len(d["x"]) - 1
            passes = [a["frame"] - 1 for a in _events(root, match, half) if a["label"] in PASSES]
            rng = np.random.default_rng([seed, int(match), HALVES.index(half)])
            jobs += [(match, half, s) for s in stretches(passes, last, CLIPS.get(match, CLIPS_EACH) // 2, rng)]
    failed = 0
    with ThreadPoolExecutor(at_once) as pool:
        for job in [pool.submit(_fetch_clip, root, *j, int(CLIP_S * FPS)) for j in jobs]:
            try:
                print(job.result(), flush=True)
            except Exception as exc:  # noqa: BLE001 - the others go on; run it again for this one
                failed += 1
                print(f"Not fetched: {exc}", flush=True)
    return 1 if failed else 0
