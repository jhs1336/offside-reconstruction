"""SoccerNet player-centric ball-action spotting (SN-PCBAS-2026, "FOOTPASS").

Whole broadcast matches (1080p, 25 fps) with, for every frame, a row for each
of the 22 players: who they are, their box when they are in view, and the
action they play on the ball in that frame, if any. Expected layout::

    <root>/videos_<split>/game_<n>.mp4
    <root>/data_<split>/<split>_tactical_data.h5     (datasets game_<n>_H1, game_<n>_H2)

**What the labels are good for.** They say *that* a player played the ball,
who, and about when: good for counting the passes a search misses or makes up.
They do **not** say in which frame: judged by eye, 6 of 14 were 2 to 4 frames
off. Exact frames come from hand labels (``passes.exact``).

**The shift.** In some matches a row for frame ``k`` describes the video's
frame ``k - 1`` (0-based), in others frame ``k``. It shows in fast pans, where
the labelled boxes fit the people our detector sees at one shift only
(``pass-reliability shift``: the same in all 16 pans of each match, over both
halves). ``read_match`` takes it out, so that every frame it gives is a
position in the video, and refuses a match that was not measured.

There is no ball and no referee. ``x, y`` is the box's foot through the
dataset's own calibration, guessed for players out of view: not used here.

The files are large (0.6 GB for three matches) and need ``h5py``, which the
project does not depend on, so each match is first turned into a small
``.npz`` by running this file on its own::

    uv run --no-project --with h5py --with numpy python -I backend/vision/evaluation/pcbas.py val

The dataset's terms: research only, not to be shared. It stays under
``data/``, which git ignores, and so does everything made from it.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PCBAS = REPO_ROOT / "data" / "samples" / "soccernet-pcbas-2026"
DEFAULT_PCBAS_CACHE = REPO_ROOT / "data" / "reports" / "passes" / "pcbas"
SPLITS = ("train", "val")
FPS = 25.0
#: A label's frame less this is its frame in the video, by match.
SHIFTS = {"game_1": 1, "game_2": 0, "game_3": 1, "game_4": 0, "game_5": 0, "game_6": 0, "game_7": 0, "game_8": 1,
          "game_9": 1, "game_10": 1, "game_18": 1, "game_24": 0, "game_47": 1}

CLASSES = ("none", "drive", "pass", "cross", "throw-in", "shot", "header", "tackle", "block")
#: Actions that send the ball away to somebody, as the app counts passes.
PASSES = frozenset({"pass", "cross", "throw-in", "header"})
#: The file's columns.
_FRAME, _PLAYER, _TEAM, _SHIRT, _BOX, _CLASS = 0, 1, 2, 3, slice(9, 13), 13


@dataclass(frozen=True)
class Action:
    frame: int
    #: The player (100 and up: one team, 200 and up: the other) and shirt.
    player: int
    shirt: int
    kind: str
    #: ``x_min, y_min, x_max, y_max`` in the video's pixels (``None``: not in view).
    box: tuple[float, float, float, float] | None

    @property
    def team(self) -> int:
        return self.player // 100

    @property
    def is_pass(self) -> bool:
        return self.kind in PASSES


@dataclass(frozen=True)
class Match:
    name: str
    split: str
    video: Path
    actions: list[Action]
    #: The rows of players in view: frame, player and box, in frame order.
    frames: np.ndarray
    players: np.ndarray
    boxes: np.ndarray
    #: First and last frame of each half.
    halves: list[tuple[int, int]]

    @cached_property
    def _starts(self) -> dict[int, tuple[int, int]]:
        found, first, count = np.unique(self.frames, return_index=True, return_counts=True)
        return {int(f): (int(a), int(a + n)) for f, a, n in zip(found, first, count)}

    def people(self, frame: int) -> dict[int, np.ndarray]:
        """The players in view in a frame: player -> box."""
        a, b = self._starts.get(frame, (0, 0))
        return {int(p): box for p, box in zip(self.players[a:b], self.boxes[a:b])}

    def between(self, first: int, last: int) -> list[Action]:
        return [a for a in self.actions if first <= a.frame <= last]


def match_names(split: str, root: Path = DEFAULT_PCBAS) -> list[str]:
    """The split's matches whose video is there."""
    videos = (root / f"videos_{split}").glob("game_*.mp4")
    return sorted((p.stem for p in videos), key=lambda n: int(n.split("_")[1]))


def cache_path(split: str, name: str, cache: Path = DEFAULT_PCBAS_CACHE) -> Path:
    return cache / "matches" / split / f"{name}.npz"


def read_match(split: str, name: str, root: Path = DEFAULT_PCBAS, cache: Path = DEFAULT_PCBAS_CACHE,
               shift: int | None = None) -> Match:
    """``shift``: instead of the one measured (``SHIFTS``)."""
    if shift is None:
        if name not in SHIFTS:
            raise ValueError(f"The shift of {name} was not measured: run pass-reliability shift --matches {name}.")
        shift = SHIFTS[name]
    path = cache_path(split, name, cache)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: make it with this module's own command (see its doc).")
    with np.load(path) as d:
        frames, players, boxes = d["frame"] - shift, d["player"], d["box"].astype(np.float32)
        rows, action_boxes, halves = d["actions"], d["action_boxes"].astype(float), d["halves"] - shift
    actions = [Action(int(f) - shift, int(p), int(s), CLASSES[int(c)],
                      tuple(float(v) for v in b) if np.isfinite(b).all() else None)
               for (f, p, s, c), b in zip(rows, action_boxes)]
    return Match(name, split, root / f"videos_{split}" / f"{name}.mp4", sorted(actions, key=lambda a: a.frame),
                 frames, players, boxes, [(int(a), int(b)) for a, b in halves])


def read_video(split: str, name: str, root: Path = DEFAULT_PCBAS, cache: Path = DEFAULT_PCBAS_CACHE):
    """The match's video, probed, and kept beside the match's labels.

    The app reads every frame's time by decoding it, which takes many minutes
    for a whole match. Here the times come from the file's packets, in half a
    minute: these files are whole, and each packet is one frame. Reading a
    frame that is not where its packet says fails (``FrameReader``)."""
    import av

    from ..video import VideoProbe, summarize_frame_timing
    from ..video.models import ContainerInfo, ProbeTool, SourceFile
    from ..video.probe import _video_info

    video = root / f"videos_{split}" / f"{name}.mp4"
    kept = cache_path(split, name, cache).with_suffix(".probe.json")
    if kept.is_file():
        found = VideoProbe.model_validate_json(kept.read_text(encoding="utf-8"))
        if found.source.size_bytes == video.stat().st_size:
            return found

    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        packets = [(p.pts, p.duration) for p in container.demux(stream) if p.pts is not None]
        info = _video_info(stream, 0)
        kind = ContainerInfo(format_name=container.format.name, format_long_name=container.format.long_name,
                             duration_s=None, start_time_s=None, bit_rate=container.bit_rate or None)
    found = VideoProbe(
        source=SourceFile(path=str(video.resolve()), size_bytes=video.stat().st_size),
        tool=ProbeTool(pyav_version=av.__version__, libavformat_version="", libavcodec_version=""),
        container=kind, video=info, audio=[], warnings=["Frame times are its packets'."],
        frame_timing=summarize_frame_timing(sorted(pts for pts, _ in packets), info.time_base.to_fraction(),
                                            packets[-1][1]))
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_bytes(found.model_dump_json().encode("utf-8"))
    return found


def convert(split: str, names: list[str] | None = None, root: Path = DEFAULT_PCBAS,
            cache: Path = DEFAULT_PCBAS_CACHE) -> list[Path]:
    """Turn the split's matches into the ``.npz`` files ``read_match`` reads
    (needs ``h5py``)."""
    import h5py

    out = []
    with h5py.File(root / f"data_{split}" / f"{split}_tactical_data.h5", "r") as f:
        for name in names or match_names(split, root):
            path = cache_path(split, name, cache)
            if path.is_file():
                continue
            seen, acted, halves = [], [], []
            for half in ("H1", "H2"):
                d = f[f"{name}_{half}"][:]
                halves.append((int(d[0, _FRAME]), int(d[-1, _FRAME])))
                in_view = np.isfinite(d[:, _BOX]).all(axis=1)
                seen.append(d[in_view][:, [_FRAME, _PLAYER, 9, 10, 11, 12]])
                acted.append(d[d[:, _CLASS] > 0])
            seen, acted = np.concatenate(seen), np.concatenate(acted)

            def corners(b: np.ndarray) -> np.ndarray:
                return np.column_stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]])

            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, frame=seen[:, 0].astype(np.int32), player=seen[:, 1].astype(np.int16),
                                box=corners(seen[:, 2:]).astype(np.int16),
                                actions=acted[:, [_FRAME, _PLAYER, _SHIRT, _CLASS]].astype(np.int32),
                                action_boxes=corners(acted[:, _BOX]).astype(np.float32),
                                halves=np.array(halves, np.int32))
            print(f"{path}: {len(seen)} boxes, {len(acted)} actions, halves {halves}", flush=True)
            out.append(path)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in SPLITS:
        raise SystemExit(f"Say which split: {', '.join(SPLITS)} (then, if not all, which matches).")
    convert(sys.argv[1], sys.argv[2:] or None)
