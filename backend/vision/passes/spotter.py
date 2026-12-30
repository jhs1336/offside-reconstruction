"""The ball-action spotter: a learned model that says, frame by frame, how
likely a player is acting on the ball, and with which action.

The network is **T-DEED** (Xarles et al., winner of the SoccerNet 2024 Ball
Action Spotting challenge), its ``SoccerNetBall_challenge1`` checkpoint:
12 actions (PASS, DRIVE, HEADER, HIGH PASS, OUT, CROSS, THROW IN, SHOT,
BALL PLAYER BLOCK, PLAYER SUCCESSFUL TACKLE, FREE KICK, GOAL) plus
background, from 100 frames at a time at 796×448. Its code is vendored in
``third_party/tdeed`` (GPL-3.0); this module is the only place that uses
it. It is **optional**: without ``timm`` (the ``spotter`` extra) or the
checkpoint, :meth:`Spotter.load` raises :class:`SpotterUnavailable` with
the reason, and the pass scan carries on without it.

**Every frame, from two phases.** The model was trained on every second
frame. It is run on the even frames and on the odd frames separately, and
the two are interleaved: a score for every frame, at twice the cost
(about 0.07 s a frame on an Arc GPU). Within a phase, windows of
:data:`CLIP` model frames start every :data:`STEP`, the last one aligned
to the end, and a frame's scores are the mean over the windows holding it.

**Streaming.** A chunk of the scan is 850 frames; held at 796×448 that
would be 900 MB. :class:`SpotterStream` takes the frames one at a time and
keeps only each phase's last :data:`CLIP` (about 210 MB), running a window
as soon as one is full.

Scores come out as :class:`SpotterScores`: per frame, the 13 probabilities
(background first), with the "any action" score (the actions summed), the
best action, peaks, and the evidence near a given frame that the touch
scoring uses (:class:`SpotterEvidence`).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
TDEED = REPO_ROOT / "third_party" / "tdeed"
MODEL_NAME = "SoccerNetBall_challenge1"
DEFAULT_CHECKPOINT = REPO_ROOT / "models" / "spotter" / MODEL_NAME / "checkpoint_best.pt"
CONFIG = TDEED / "config" / f"{MODEL_NAME}.json"

#: The model's input size (width, height), the frames it was trained on
#: (every ``STRIDE``-th), its window and the step between windows (model
#: frames).
SIZE = (796, 448)
STRIDE = 2
CLIP = 100
STEP = 25


def _classes(name: str) -> tuple[str, ...]:
    return tuple(line.strip() for line in (TDEED / "config" / name).read_text(encoding="utf-8").splitlines()
                 if line.strip())


#: The checkpoint's actions, in its output order (``third_party/tdeed/config/
#: soccernetball_classes.txt``; written out here so that this module, and
#: everything that reads stored scores, works without the vendored code).
ACTIONS: tuple[str, ...] = ("PASS", "DRIVE", "HEADER", "HIGH PASS", "OUT", "CROSS", "THROW IN", "SHOT",
                            "BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE", "FREE KICK", "GOAL")
#: Column names of :attr:`SpotterScores.probs`.
COLUMNS: tuple[str, ...] = ("BACKGROUND", *ACTIONS)
#: Actions that send the ball away to be played on: a "pass" for offside.
PASS_ACTIONS = frozenset({"PASS", "HIGH PASS", "CROSS", "SHOT", "FREE KICK", "THROW IN"})
#: Actions that are a touch but not a pass.
TOUCH_ACTIONS = frozenset({"DRIVE", "BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE"})

#: ``(L, 3, H, W)`` uint8 frames -> ``(L, 13)`` probabilities.
Network = Callable[[np.ndarray], np.ndarray]


class SpotterUnavailable(RuntimeError):
    """The spotter cannot run here (no ``timm``, or no checkpoint)."""


@dataclass(frozen=True)
class SpotterEvidence:
    """What the spotter says near one frame."""

    #: The highest "any action" score within the radius, and its frame's
    #: offset from the frame asked about.
    action: float
    offset: int
    #: Whether that frame is a local peak (not just the edge of a rise).
    peak: bool
    #: Probability that the action there sends the ball away (a pass).
    pass_prob: float
    #: The most likely action there, and its probability.
    best: str
    best_prob: float


@dataclass
class SpotterScores:
    """Per-frame probabilities for frames ``first_frame ..``."""

    first_frame: int
    probs: np.ndarray  # (n, len(COLUMNS)), background first

    def __len__(self) -> int:
        return len(self.probs)

    @property
    def last_frame(self) -> int:
        return self.first_frame + len(self.probs) - 1

    def action(self) -> np.ndarray:
        """The "any action" score of every frame: the actions' probabilities
        summed (at most 1). Not 1 − background: T-DEED moves each frame's
        prediction by its predicted offset and keeps the highest, so a frame
        no prediction lands on is all zeros, background included."""
        return np.clip(self.probs[:, 1:].sum(axis=1), 0.0, 1.0)

    def best(self, frame: int) -> tuple[str, float]:
        row = self.probs[frame - self.first_frame, 1:]
        i = int(np.argmax(row))
        return ACTIONS[i], float(row[i])

    def evidence(self, frame: int, radius: int = 3) -> SpotterEvidence | None:
        """The spotter's evidence of an action within ``radius`` frames of
        ``frame``, or ``None`` when those frames were not scored."""
        lo = max(frame - radius, self.first_frame)
        hi = min(frame + radius, self.last_frame)
        if lo > hi:
            return None
        action = self.action()
        k = lo - self.first_frame + int(np.argmax(action[lo - self.first_frame:hi - self.first_frame + 1]))
        f = self.first_frame + k
        before = action[k - 1] if k > 0 else -1.0
        after = action[k + 1] if k + 1 < len(action) else -1.0
        best, best_prob = self.best(f)
        pass_prob = float(sum(self.probs[k, COLUMNS.index(a)] for a in PASS_ACTIONS))
        peak = bool(action[k] >= max(before, after) and action[k] > min(before, after))  # not a flat stretch
        return SpotterEvidence(action=float(action[k]), offset=f - frame, peak=peak,
                               pass_prob=pass_prob, best=best, best_prob=best_prob)

    def peaks(self, min_score: float = 0.5, window: int = 6) -> list[int]:
        """Frames whose "any action" score is at least ``min_score`` and the
        highest within ``window`` frames either side (ties: the first)."""
        action = self.action()
        out = []
        for k in range(len(action)):
            lo, hi = max(k - window, 0), min(k + window + 1, len(action))
            if action[k] >= min_score and k == lo + int(np.argmax(action[lo:hi])):
                out.append(self.first_frame + k)
        return out

    def between(self, first: int, last: int) -> SpotterScores:
        lo = max(first, self.first_frame) - self.first_frame
        hi = min(last, self.last_frame) - self.first_frame
        return SpotterScores(self.first_frame + lo, self.probs[lo:hi + 1].copy())

    def to_json(self, digits: int = 3) -> dict:
        return {"first_frame_index": self.first_frame, "columns": list(COLUMNS),
                "probs": np.round(self.probs, digits).tolist()}

    @classmethod
    def from_json(cls, data: dict) -> SpotterScores:
        probs = np.asarray(data["probs"], float).reshape(-1, len(COLUMNS))
        return cls(int(data["first_frame_index"]), probs)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, first_frame=self.first_frame, probs=self.probs.astype(np.float32),
                            columns=np.array(COLUMNS))

    @classmethod
    def load(cls, path: Path) -> SpotterScores:
        data = np.load(path)
        return cls(int(data["first_frame"]), np.asarray(data["probs"], float))


def prepare(image: np.ndarray, size: tuple[int, int] = SIZE) -> np.ndarray:
    """An RGB uint8 frame (any size) as the model's input: ``(3, H, W)``
    uint8 at ``size`` (width, height)."""
    import cv2

    if image.shape[1] != size[0] or image.shape[0] != size[1]:
        image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(image.transpose(2, 0, 1))


class _Phase:
    """One phase (every ``STRIDE``-th frame) of a stream: its last ``clip``
    frames, and each frame's summed scores and window count."""

    def __init__(self, network: Network, clip: int = CLIP, step: int = STEP) -> None:
        self.network = network
        self.clip, self.step = clip, step
        self.frames: list[np.ndarray] = []  # the last CLIP frames
        self.n = 0
        self.next_start = 0
        self.ran = False
        self.sums: list[np.ndarray] = []
        self.counts: list[int] = []

    def _run(self, start: int, frames: list[np.ndarray]) -> None:
        clip = np.stack(frames)
        pad = self.clip - len(clip)
        if pad > 0:
            clip = np.concatenate([clip, np.zeros((pad, *clip.shape[1:]), clip.dtype)])
        probs = np.asarray(self.network(clip), float)[:self.clip - max(pad, 0)]
        for j, row in enumerate(probs):
            self.sums[start + j] += row
            self.counts[start + j] += 1
        self.ran = True

    def push(self, frame: np.ndarray) -> None:
        self.frames.append(frame)
        self.sums.append(np.zeros(len(COLUMNS)))
        self.counts.append(0)
        self.n += 1
        if len(self.frames) > self.clip:
            self.frames.pop(0)
        if self.next_start + self.clip == self.n:
            self._run(self.next_start, self.frames)
            self.next_start += self.step

    def finish(self) -> np.ndarray:
        if self.n == 0:
            return np.zeros((0, len(COLUMNS)))
        if not self.ran:
            self._run(0, self.frames)
        elif self.next_start - self.step + self.clip < self.n:  # the last window, aligned to the end
            self._run(self.n - self.clip, self.frames)
        return np.stack(self.sums) / np.maximum(np.array(self.counts), 1)[:, None]


class SpotterStream:
    """Frames in, one at a time; :meth:`finish` gives every frame's scores."""

    def __init__(self, network: Network, first_frame: int, stride: int = STRIDE, clip: int = CLIP,
                 step: int = STEP, size: tuple[int, int] = SIZE) -> None:
        self.first_frame = first_frame
        self.stride = stride
        self.size = size
        self.phases = [_Phase(network, clip, step) for _ in range(stride)]
        self.n = 0

    def push(self, image: np.ndarray) -> None:
        """The next frame: RGB uint8, any size (see :func:`prepare`)."""
        self.push_prepared(prepare(image, self.size))

    def push_prepared(self, image: np.ndarray) -> None:
        self.phases[self.n % self.stride].push(image)
        self.n += 1

    def finish(self) -> SpotterScores:
        probs = np.zeros((self.n, len(COLUMNS)))
        for phase, p in enumerate(self.phases):
            probs[phase::self.stride] = p.finish()
        return SpotterScores(self.first_frame, probs)


class Spotter:
    """The network, loaded once, and a lock so one job uses it at a time.
    ``clip``, ``step`` and ``size`` are the model's (other values for tests)."""

    def __init__(self, network: Network, provenance: dict | None = None, clip: int = CLIP, step: int = STEP,
                 size: tuple[int, int] = SIZE) -> None:
        self.network = network
        self.provenance = provenance or {}
        self.clip, self.step, self.size = clip, step, size
        self.lock = threading.Lock()

    def run(self, clip: np.ndarray) -> np.ndarray:
        """One window of prepared frames, every ``STRIDE``-th of the video's."""
        with self.lock:
            return np.asarray(self.network(clip), float)

    def stream(self, first_frame: int) -> SpotterStream:
        return SpotterStream(self.run, first_frame, STRIDE, self.clip, self.step, self.size)

    def score(self, images: Iterable[np.ndarray], first_frame: int = 0) -> SpotterScores:
        stream = self.stream(first_frame)
        for image in images:
            stream.push(image)
        return stream.finish()

    @classmethod
    def load(cls, checkpoint: Path = DEFAULT_CHECKPOINT, device: str | None = None) -> Spotter:
        """T-DEED on ``device`` (default: Intel XPU, else CUDA, else CPU).
        Raises :class:`SpotterUnavailable` with the reason when it cannot."""
        try:
            import timm  # noqa: F401
            import torch
        except ImportError as exc:
            raise SpotterUnavailable(
                f"The ball-action spotter needs the 'timm' package (the 'spotter' extra): {exc}") from None
        if not checkpoint.is_file():
            raise SpotterUnavailable(f"No ball-action spotter checkpoint at {checkpoint}.")
        from argparse import Namespace

        try:
            from third_party.tdeed.model import TDEEDModel
        except ImportError as exc:
            raise SpotterUnavailable(f"The vendored T-DEED code (third_party/tdeed) is missing: {exc}") from None
        if _classes("soccernetball_classes.txt") != ACTIONS:
            raise SpotterUnavailable("The checkpoint's action list does not match the spotter's.")

        if device is None:
            device = ("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available()
                      else "cuda" if torch.cuda.is_available() else "cpu")
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        args = Namespace(**config)
        args.crop_dim = None if config["crop_dim"] <= 0 else config["crop_dim"]
        model = TDEEDModel(device=device, args=args)
        pretrain = _classes("soccernet_classes.txt")
        model._model.update_pred_head([len(ACTIONS) + 1, len(pretrain) + 1])
        model._num_classes = len(ACTIONS) + 1 + len(pretrain) + 1
        model.load(torch.load(checkpoint, map_location="cpu"))
        model._model.to(device).eval()

        def network(clip: np.ndarray) -> np.ndarray:
            _, pred = model.predict(torch.from_numpy(clip), use_amp=False)
            return pred[0]

        return cls(network, {"model": "T-DEED", "checkpoint": MODEL_NAME, "device": device,
                             "stride": STRIDE, "phases": STRIDE, "clip": CLIP, "step": STEP})


_SHARED: dict[str, Spotter | SpotterUnavailable] = {}
_SHARED_LOCK = threading.Lock()


def shared_spotter(checkpoint: Path = DEFAULT_CHECKPOINT) -> Spotter:
    """The process's spotter, loaded on first use (raises
    :class:`SpotterUnavailable` each time when it cannot load)."""
    key = str(checkpoint)
    with _SHARED_LOCK:
        if key not in _SHARED:
            try:
                _SHARED[key] = Spotter.load(checkpoint)
            except SpotterUnavailable as exc:
                _SHARED[key] = exc
        found = _SHARED[key]
    if isinstance(found, SpotterUnavailable):
        raise found
    return found


def release_shared() -> list[str]:
    """Drop the process's loaded spotter, so another model can use its
    memory; it is loaded again on next use. Returns what was dropped."""
    with _SHARED_LOCK:
        loaded = [k for k, v in _SHARED.items() if isinstance(v, Spotter)]
        for key in loaded:
            del _SHARED[key]
    return ["ball-action spotter"] if loaded else []


def main(argv: list[str] | None = None) -> int:
    """``python -m backend.vision.passes.spotter --check``: whether the
    spotter can run here, and if not why."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="Load the spotter and say whether it works.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args(argv)
    try:
        spotter = Spotter.load(args.checkpoint)
    except SpotterUnavailable as exc:
        print(f"Not available: {exc}")
        print(f"Put the T-DEED checkpoint at {DEFAULT_CHECKPOINT} (see docs/experiments/pass-detection.md).")
        return 1
    print(f"Ready: {spotter.provenance}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
