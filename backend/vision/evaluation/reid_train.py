"""Train the re-identification head (``tracking.reid_head``) on SoccerNet GSR.

1. ``build``: the raw DINOv2 features (``tracking.appearance``) of every
   annotated person's box in every ``every``-th frame of each clip of a
   split, with their track ID, team and role, cached in
   ``data/reports/reid-cache/<split>/<clip>.npz``. GSR's track IDs follow
   one person through the whole clip, so they are identity labels.
2. ``train``: a two-layer head. Each batch is ``players`` people of one
   clip with ``crops`` crops each, taken at least ``min_gap`` frames
   apart, so the hardest negatives are mostly teammates in the same kit,
   and the positives differ in pose and place. The loss (``loss``) is a
   supervised contrastive loss (``supcon``, Khosla et al., 2020: each crop
   should be nearer the other crops of its player than every other crop of
   the batch, softly, at temperature ``temperature``), or a triplet loss
   on the hardest positive and negative of each crop, with a ``margin``
   (``hard``) or soft (``soft``). The hard triplet loss collapsed every
   crop to one point on these batches
   (docs/experiments/tracking-occlusion.md).

Only the ``train`` split is used for training. Selection is on the
held-out ``valid`` clips (the tracking benchmark), and ``test`` is scored
once, in docs/experiments/tracking-occlusion.md.

Command line: ``python -m backend.vision.evaluation reid-train [--build]``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from ..detection.classes import DETECTION_CLASSES, PERSON_CLASSES
from ..tracking.appearance import DEFAULT_HEAD
from .soccernet_gsr import DEFAULT_GSR, GsrSplit, read_sequence
from .tracking_cache import TEAMS

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REID_CACHE = REPO_ROOT / "data" / "reports" / "reid-cache"


def build(split: str = "train", every: int = 5, cache: Path = DEFAULT_REID_CACHE, data: Path = DEFAULT_GSR,
          device: str | None = None) -> list[Path]:
    from ..tracking.appearance import AppearanceSettings, Embedder, crop_people
    from .detection_benchmark import _read_rgb

    embedder = Embedder(AppearanceSettings(device=device))
    written = []
    folders = GsrSplit(data, split).sequences()
    for k, folder in enumerate(folders):
        path = cache / split / f"{folder.name}.npz"
        if path.is_file():
            written.append(path)
            continue
        start = time.perf_counter()
        info = json.loads((folder / "Labels-GameState.json").read_text(encoding="utf-8")).get("info", {})
        rows: dict[str, list] = {k: [] for k in ("frame", "track", "team", "cls", "box", "feat")}
        for frame in read_sequence(folder)[::every]:
            people = [b for b in frame.boxes if b.class_name in PERSON_CLASSES and b.track_id is not None]
            if not people:
                continue
            image = _read_rgb(frame.path)
            boxes = np.array([b.as_list() for b in people], np.float64)
            rows["feat"].append(embedder.features(crop_people(image, boxes, embedder.settings.margin)))
            for b in people:
                rows["frame"].append(frame.index)
                rows["track"].append(int(b.track_id))
                rows["team"].append(TEAMS.get(b.team or "", -1))
                rows["cls"].append(DETECTION_CLASSES.index(b.class_name))
                rows["box"].append(b.as_list())
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, frame=np.array(rows["frame"], np.int32), track=np.array(rows["track"], np.int32),
                            team=np.array(rows["team"], np.int8), cls=np.array(rows["cls"], np.int8),
                            box=np.array(rows["box"], np.float32).reshape(-1, 4),
                            feat=np.concatenate(rows["feat"]).astype(np.float16) if rows["feat"]
                            else np.zeros((0, 768), np.float16),
                            match=np.array(str(info.get("game_id", folder.name))))
        written.append(path)
        print(f"  {k + 1}/{len(folders)} {folder.name}: {len(rows['frame'])} crops, "
              f"{time.perf_counter() - start:.0f} s", file=sys.stderr, flush=True)
    return written


def load(cache: Path, split: str) -> list[dict]:
    out = []
    for path in sorted((cache / split).glob("*.npz")):
        with np.load(path) as d:
            out.append({k: d[k] for k in d.files} | {"name": path.stem})
    return out


def train(clips: list[dict], hidden: int = 256, out: int = 128, steps: int = 6000, players: int = 16, crops: int = 4,
          min_gap: int = 25, margin: float = 0.3, lr: float = 1e-3, weight_decay: float = 1e-4, seed: int = 0,
          log_every: int = 500, loss: str = "supcon", temperature: float = 0.1):
    """A ``ReidHead`` trained as the module doc says."""
    import torch

    from ..tracking.reid_head import ReidHead

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    usable = []
    for c in clips:
        feat = torch.from_numpy(c["feat"].astype(np.float32))
        groups = {}
        for t in np.unique(c["track"]):
            idx = np.flatnonzero(c["track"] == t)
            if len(idx) >= crops and np.ptp(c["frame"][idx]) >= min_gap * (crops - 1):
                groups[int(t)] = idx
        if len(groups) >= players // 2:
            usable.append((feat, c["frame"], groups))
    model = torch.nn.Sequential(torch.nn.Linear(768, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, out))
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    running = 0.0
    for step in range(steps):
        feat, frame, groups = usable[rng.integers(len(usable))]
        ids = rng.choice(list(groups), size=min(players, len(groups)), replace=False)
        picks, labels = [], []
        for label, t in enumerate(ids):
            idx = groups[t]
            chosen = [int(rng.choice(idx))]
            for _ in range(200):
                if len(chosen) == crops:
                    break
                j = int(rng.choice(idx))
                if all(abs(frame[j] - frame[c]) >= min_gap for c in chosen):
                    chosen.append(j)
            while len(chosen) < crops:
                chosen.append(int(rng.choice(idx)))
            picks.extend(chosen)
            labels.extend([label] * crops)
        x = feat[picks]
        y = torch.tensor(labels)
        z = torch.nn.functional.normalize(model(x), dim=1)
        same = y[:, None] == y[None, :]
        eye = torch.eye(len(y), dtype=torch.bool)
        if loss == "supcon":
            logits = (z @ z.T / temperature).masked_fill(eye, -1e9)
            log_p = logits - torch.logsumexp(logits, dim=1, keepdim=True)
            positive = same & ~eye
            value = -(log_p * positive).sum(1).div(positive.sum(1).clamp(min=1)).mean()
        else:
            d = torch.cdist(z, z)
            hardest_pos = (d * same).max(1).values
            hardest_neg = torch.where(same, torch.full_like(d, 1e3), d).min(1).values
            gap = hardest_pos - hardest_neg
            value = torch.nn.functional.softplus(gap).mean() if loss == "soft" else torch.relu(gap + margin).mean()
        optimiser.zero_grad()
        value.backward()
        optimiser.step()
        schedule.step()
        running += float(value.detach())
        if log_every and (step + 1) % log_every == 0:
            print(f"  step {step + 1}: loss {running / log_every:.4f}", file=sys.stderr, flush=True)
            running = 0.0
    state = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    weights = {"w1": state["0.weight"], "b1": state["0.bias"], "w2": state["2.weight"], "b2": state["2.bias"]}
    info = {"backbone": "facebook/dinov2-small (class + mean patch token)", "hidden": hidden, "out": out,
            "steps": steps, "players": players, "crops": crops, "min_gap": min_gap, "loss": loss,
            "margin": margin, "temperature": temperature, "lr": lr,
            "weight_decay": weight_decay, "seed": seed, "clips": len(usable),
            "trained_on": "SoccerNet GSR train, annotated boxes"}
    return ReidHead(weights, info)


def add_arguments(parser) -> None:
    parser.add_argument("--build", action="store_true", help="Cache the train split's features first.")
    parser.add_argument("--every", type=int, default=5)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--loss", choices=["supcon", "soft", "hard"], default="supcon")
    parser.add_argument("--out", type=Path, default=DEFAULT_HEAD)
    parser.add_argument("--cache", type=Path, default=DEFAULT_REID_CACHE)
    parser.add_argument("--data", type=Path, default=DEFAULT_GSR)
    parser.add_argument("--device", default=None)


def main(args) -> int:
    if args.build:
        build("train", args.every, args.cache, args.data, args.device)
    clips = load(args.cache, "train")
    if not clips:
        print(f"No cached features in {args.cache / 'train'}; run with --build first.", file=sys.stderr)
        return 1
    head = train(clips, steps=args.steps, loss=args.loss)
    head.save(args.out)
    print(f"Saved {args.out}")
    return 0
