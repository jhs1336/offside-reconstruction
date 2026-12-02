"""Train the ball heatmap network (``heatmap.BallNet``) on SoccerNet GSR.

    uv run --no-sync python -m backend.vision.ball.train [--frames 3] [--iterations 8000]
        [--batch 8] [--crop 512] [--lr 5e-4] [--eval-every 1000] [--workers 3] [--out FILE]

**Data.** The GSR ``train`` clips and the ``valid`` clips the role detector
also trained on: every ``valid`` clip except the ones it held out
(``rf-detr-roles-v2.json``), so the same held-out clips can compare the
two detectors fairly. Each example is a random frame of a random clip
(with ``--frames 3``, with the frames before and after it), cut to a
``crop`` x ``crop`` square at a random scale (0.75-1.33) around the
ball in 80% of examples and anywhere in the rest, randomly mirrored and
colour-jittered, the same way in all three frames.

**Targets** (CenterNet). A Gaussian at the ball's centre on a quarter-
resolution grid (sigma one cell, more for a larger ball), and the
centre's offset within its cell and the ball's log width and height at
that cell. Loss: CenterNet's focal loss on the heatmap, L1 on the offset
and (x0.1) on the size, per ball.

**Choosing.** Every ``eval_every`` updates the network is run on the
held-out ``valid`` clips (one frame a second) and scored by centre
distance (``metrics``); the update with the best average precision is
kept, fixed before training. Its best-F1 top-1 threshold is stored in the
record beside the weights (``<out>.json``) as the display threshold.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from ..evaluation.soccernet_gsr import DEFAULT_GSR, GsrSplit, read_sequence
from .heatmap import DEFAULT_CHECKPOINT, MEAN, STD, STRIDE, build_net, decode

#: Save the training state (for ``--resume``) every this many updates.
SAVE_EVERY = 250


@dataclass(frozen=True)
class TrainSettings:
    frames: int = 3
    iterations: int = 8000
    batch: int = 8
    crop: int = 512
    lr: float = 5e-4
    weight_decay: float = 1e-4
    warmup: int = 300
    ball_share: float = 0.8
    scale_min: float = 0.75
    scale_max: float = 1.33
    eval_every: int = 1000
    eval_step: int = 25
    workers: int = 3
    seed: int = 0


def _clips(root: Path) -> tuple[list[Path], list[Path]]:
    from ..evaluation.ball_benchmark import heldout_clips

    held = set(heldout_clips())
    train = GsrSplit(root, "train").sequences()
    valid = GsrSplit(root, "valid").sequences()
    return train + [p for p in valid if p.name not in held], [p for p in valid if p.name in held]


def _read_bgr(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Cannot read {path}")
    return image


def _read(path: Path) -> np.ndarray:
    return cv2.cvtColor(_read_bgr(path), cv2.COLOR_BGR2RGB)


def _between(rng, low: float, high: float) -> float:
    return float(rng.uniform(low, high)) if high > low else float((low + high) / 2)


class BallTrainingSet:
    """Random examples (see the module doc); ``index`` only seeds them."""

    def __init__(self, clips: list[Path], settings: TrainSettings) -> None:
        self.settings = settings
        self.clips = []
        for folder in clips:
            frames = read_sequence(folder)
            balls = []
            for f in frames:
                bb = [b for b in f.boxes if b.class_name == "ball"]
                balls.append(bb[0].as_list() if bb else None)
            self.clips.append(([f.path for f in frames], balls))

    def __len__(self) -> int:
        return self.settings.iterations * self.settings.batch

    def __getitem__(self, index: int):
        import torch

        s = self.settings
        rng = np.random.default_rng((s.seed, index))
        paths, balls = self.clips[rng.integers(len(self.clips))]
        t = int(rng.integers(1, len(paths) - 1))
        ball = balls[t]
        scale = float(np.exp(rng.uniform(np.log(s.scale_min), np.log(s.scale_max))))
        size = s.crop / scale
        first = _read_bgr(paths[t])
        height, width = first.shape[:2]
        size = min(size, height, width)
        if ball is not None and rng.random() < s.ball_share:
            cx, cy = (ball[0] + ball[2]) / 2, (ball[1] + ball[3]) / 2
            x0 = _between(rng, max(0, cx - size + 8), min(width - size, cx - 8))
            y0 = _between(rng, max(0, cy - size + 8), min(height - size, cy - 8))
        else:
            x0, y0 = rng.uniform(0, width - size), rng.uniform(0, height - size)
        x0, y0 = float(np.clip(x0, 0, width - size)), float(np.clip(y0, 0, height - size))
        k = s.crop / size
        affine = np.array([[k, 0, -x0 * k], [0, k, -y0 * k]])
        flip = rng.random() < 0.5
        if flip:
            affine = np.array([[-1, 0, s.crop], [0, 1, 0]]) @ np.vstack([affine, [0, 0, 1]])
        offsets = (-1, 0, 1) if s.frames == 3 else (0,)
        images = [first if o == 0 else _read_bgr(paths[t + o]) for o in offsets]
        crops = [cv2.warpAffine(im, affine, (s.crop, s.crop), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
                 for im in images]
        # BGR to RGB; the colour jitter (the same in every frame) is applied
        # on the device (``prepare``).
        x = np.concatenate([c[:, :, ::-1] for c in crops], axis=2)
        jitter = np.array([rng.uniform(0.75, 1.25), rng.uniform(-0.08, 0.08), rng.uniform(0.7, 1.3)], np.float32)

        g = s.crop // STRIDE
        heat = np.zeros((g, g), np.float32)
        target = np.zeros(5, np.float32)  # has_ball, cell index, offset x, offset y (as float), and padding
        reg = np.zeros(4, np.float32)  # offset x, y, log w, log h
        if ball is not None:
            corners = np.array([[ball[0], ball[1], 1], [ball[2], ball[3], 1]]) @ affine.T
            bx0, bx1 = sorted(corners[:, 0])
            by0, by1 = sorted(corners[:, 1])
            cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
            if 0 <= cx < s.crop and 0 <= cy < s.crop:
                gx, gy = cx / STRIDE, cy / STRIDE
                ix, iy = int(gx), int(gy)
                bw, bh = max(bx1 - bx0, 2.0), max(by1 - by0, 2.0)
                sigma = max(1.0, math.hypot(bw, bh) / STRIDE / 4)
                yy, xx = np.mgrid[0:g, 0:g]
                heat = np.exp(-((xx - ix) ** 2 + (yy - iy) ** 2) / (2 * sigma ** 2)).astype(np.float32)
                heat[iy, ix] = 1.0
                target[:2] = (1, iy * g + ix)
                reg[:] = (gx - ix, gy - iy, np.log(bw / STRIDE), np.log(bh / STRIDE))
        return (torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))), torch.from_numpy(jitter),
                torch.from_numpy(heat), torch.from_numpy(target), torch.from_numpy(reg))


def prepare(x, jitter):
    """uint8 ``(B, 3F, H, W)`` RGB frames and per-example ``(gain, bias,
    saturation)`` -> the network's normalised input, on ``x``'s device."""
    import torch

    b, c, h, w = x.shape
    x = x.float().div_(255).view(b, c // 3, 3, h, w)
    gain, bias, sat = (jitter[:, k].view(b, 1, 1, 1, 1) for k in range(3))
    x = x * gain + bias
    grey = x.mean(dim=2, keepdim=True)
    x = (grey + (x - grey) * sat).clamp_(0, 1)
    mean = torch.tensor(MEAN, device=x.device).view(1, 1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 1, 3, 1, 1)
    return ((x - mean) / std).view(b, c, h, w)


def focal_loss(logits, heat):
    import torch

    p = logits.float().sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = heat.eq(1).float()
    neg = 1 - pos
    pos_loss = -(torch.log(p) * (1 - p) ** 2 * pos).sum()
    neg_loss = -(torch.log(1 - p) * p ** 2 * (1 - heat) ** 4 * neg).sum()
    return (pos_loss + neg_loss) / pos.sum().clamp(min=1)


def losses(net_out, heat, target, reg):
    import torch

    heat_logits, offset, size = net_out
    loss_heat = focal_loss(heat_logits[:, 0], heat)
    # Every example's centre cell (cell 0 without a ball, masked out), so
    # every tensor has the same shape in every batch: the XPU runtime ran
    # out of resources after a few hundred batches of varying shapes.
    has = target[:, 0:1]
    idx = target[:, 1].long().view(-1, 1, 1).expand(-1, 2, 1)
    off = offset.flatten(2).float().gather(2, idx)[:, :, 0]
    sz = size.flatten(2).float().gather(2, idx)[:, :, 0]
    balls = has.sum().clamp(min=1)
    loss_off = ((off - reg[:, :2]).abs() * has).sum() / balls
    loss_size = ((sz - reg[:, 2:]).abs() * has).sum() / balls
    return loss_heat + loss_off + 0.1 * loss_size, (loss_heat.item(), loss_off.item(), loss_size.item())


def evaluate(net, clips: list[Path], frames: int, device: str, step: int) -> dict:
    """AP and the best top-1 scores on every ``step``-th frame of ``clips``."""
    import torch
    import torch.nn.functional as F

    from ..evaluation.ball_benchmark import clip_truths
    from .heatmap import normalise
    from .metrics import BallGuess, BallTally

    tally = BallTally()
    net.eval()
    with torch.no_grad():
        for folder in clips:
            seq = read_sequence(folder)
            truths = clip_truths(seq)
            for i in range(0, len(seq), step):
                offs = (-1, 0, 1) if frames == 3 else (0,)
                ims = [_read(seq[min(max(i + o, 0), len(seq) - 1)].path) for o in offs]
                x = normalise(ims)
                h, w = x.shape[-2:]
                x = F.pad(x, (0, (-w) % 32, 0, (-h) % 32)).to(device)
                with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16, enabled=device != "cpu"):
                    out = net(x)
                found = decode(*out, keep=0.05)
                tally.add([BallGuess(c[0], c[1], c[4]) for c in found], truths[i], seq[i].height)
    net.train()
    return tally.summary()


def train(settings: TrainSettings, root: Path, out: Path, device: str | None = None, resume: bool = False) -> dict:
    """Train; with ``resume``, carry on from the state saved beside
    ``out`` (``<out>.state.pt``, every ``SAVE_EVERY`` updates) with the same
    examples in the same order, as if never stopped."""
    import torch
    from torch.utils.data import DataLoader

    from ..detection.detector import pick_device

    torch.manual_seed(settings.seed)
    device = pick_device(device)
    train_clips, held_clips = _clips(root)
    data = BallTrainingSet(train_clips, settings)
    net = build_net(settings.frames).to(device)
    net.train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=settings.lr, weight_decay=settings.weight_decay, foreach=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    state_path = out.with_suffix(".state.pt")
    first = 0
    history: list[dict] = []
    best = None
    running = np.zeros(3)
    if resume and state_path.is_file():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state["settings"] != asdict(settings):
            raise ValueError("The saved state was made with other settings; train afresh instead.")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first, history, best, running = state["step"], state["history"], state["best"], np.array(state["running"])
        print(f"resuming after update {first}", file=sys.stderr, flush=True)
    # The examples are seeded by their index, so starting the sampler at the
    # first unseen index continues the same sequence.
    loader = DataLoader(data, batch_size=settings.batch, sampler=range(first * settings.batch, len(data)),
                        num_workers=settings.workers, persistent_workers=settings.workers > 0, drop_last=True)

    def lr_at(step: int) -> float:
        if step < settings.warmup:
            return settings.lr * (step + 1) / settings.warmup
        p = (step - settings.warmup) / max(1, settings.iterations - settings.warmup)
        return settings.lr * 0.5 * (1 + math.cos(math.pi * p))

    start = time.perf_counter()

    for step, (x, jitter, heat, target, reg) in enumerate(loader, start=first):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step)
        x = prepare(x.to(device), jitter.to(device))
        heat, target, reg = heat.to(device), target.to(device), reg.to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16, enabled=device != "cpu"):
            out_ = net(x)
        loss, parts = losses(out_, heat, target, reg)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        optimizer.step()
        running = 0.98 * running + 0.02 * np.array(parts) if step else np.array(parts)
        done = step + 1
        if done % 50 == 0:
            rate = (time.perf_counter() - start) / (done - first)
            print(f"\r{done}/{settings.iterations} heat {running[0]:.3f} off {running[1]:.3f} size {running[2]:.3f}"
                  f" {rate:.2f} s/it", end="", file=sys.stderr, flush=True)
        if done % settings.eval_every == 0 or done == settings.iterations:
            summary = evaluate(net, held_clips, settings.frames, device, settings.eval_step)
            entry = {"iteration": done, "minutes": round((time.perf_counter() - start) / 60, 1),
                     "ap": summary["ap"], "candidate_recall": summary["candidate_recall"], "top1": summary["top1"]}
            history.append(entry)
            print(f"\n{json.dumps(entry)}", file=sys.stderr, flush=True)
            if best is None or (summary["ap"] or 0) > (best["ap"] or 0):
                best = entry
                out.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": net.state_dict(), "frames": settings.frames, "scale": 1.0}, out)
        if done % SAVE_EVERY == 0 and done < settings.iterations:
            torch.save({"model": net.state_dict(), "optimizer": optimizer.state_dict(), "step": done,
                        "history": history, "best": best, "running": running.tolist(),
                        "settings": asdict(settings)}, state_path)
        if done >= settings.iterations:
            break
    state_path.unlink(missing_ok=True)
    record = {
        "network": "BallNet (ResNet-18 to stage 3, FPN to stride 4, CenterNet heads)",
        "frames": settings.frames,
        "trained_on": ("SoccerNet GSR 2025 train + valid (all but the role detector's held-out clips), "
                       "ImageNet-initialised ResNet-18"),
        "settings": asdict(settings), "held_out_clips": [p.name for p in held_clips],
        "evaluations": history, "kept_iteration": best["iteration"] if best else None,
        "threshold": best["top1"]["threshold"] if best and best["top1"] else None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    out.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = TrainSettings()
    for name, value in asdict(defaults).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    parser.add_argument("--data", type=Path, default=DEFAULT_GSR)
    parser.add_argument("--out", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", action="store_true", help="Carry on from the saved state beside --out.")
    args = parser.parse_args(argv)
    settings = TrainSettings(**{k: getattr(args, k) for k in asdict(defaults)})
    record = train(settings, args.data, args.out, args.device, args.resume)
    print(json.dumps({"kept_iteration": record["kept_iteration"], "threshold": record["threshold"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
