"""Train the semantic marking network on SoccerNet calibration frames.

Loss: quality focal loss (Li et al., "Generalized Focal Loss", 2020) on every
heatmap, the focal loss generalised to soft targets. Plain binary
cross-entropy is swamped by the empty background, and CenterNet's focal loss
needs targets of exactly 1 at each peak, which sub-pixel targets do not
have. Line and keypoint terms are each normalised by their target mass.

Each epoch is validated on the validation matches (see ``dataset``); the
checkpoint with the best mean of keypoint and line F1 at 5 px is kept, and
its decoding thresholds are then tuned on the same matches.

Long runs survive interruptions: a step that runs out of device memory
(an integrated GPU shares system RAM with everything else) is skipped, and
``resume`` continues from the last finished epoch.
"""

from __future__ import annotations

import math
import platform
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from backend.vision.evaluation.semantic_metrics import KeypointScore, LineScore
from backend.vision.evaluation.soccernet_calibration import SoccerNetCalibrationSet

from .classes import LINE_IDS
from .dataset import Augmentation, SampleGeometry, SoccerNetSemanticDataset, ThreadedLoader, training_names
from .decode import DecodeSettings, decode
from .detector import build_network, load_checkpoint, pick_device, save_checkpoint
from .labels import from_soccernet
from .network import normalise


@dataclass(frozen=True)
class TrainConfig:
    data: Path
    out: Path
    backbone: str = "resnet34"
    input_width: int = 640
    context_layers: int = 2
    pretrained: bool = True
    epochs: int = 12
    batch_size: int = 8
    lr: float = 1e-3
    #: The pretrained encoder learns at this fraction of ``lr``.
    encoder_lr_scale: float = 0.25
    weight_decay: float = 1e-4
    warmup_steps: int = 300
    #: Threads preparing samples (see ``dataset.ThreadedLoader``).
    threads: int = 4
    #: Use at most this many training / validation frames (for quick runs).
    train_limit: int | None = None
    val_limit: int | None = 600
    seed: int = 0
    device: str | None = None
    line_sigma: float = 1.0
    point_sigma: float = 1.5
    #: Continue from the ``.last.pt`` checkpoint beside ``out`` if there is one.
    resume: bool = False

    @property
    def last(self) -> Path:
        return self.out.with_name(self.out.stem + ".last.pt")

    def network_config(self) -> dict:
        return {"backbone": self.backbone, "input_width": self.input_width, "stride": 2,
                "context_layers": self.context_layers, "line_sigma": self.line_sigma,
                "point_sigma": self.point_sigma}


def quality_focal_loss(logits: torch.Tensor, target: torch.Tensor, beta: float = 2.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (bce * (p - target).abs().pow(beta)).sum()


def heatmap_loss(logits: torch.Tensor, target: torch.Tensor, n_lines: int) -> tuple[torch.Tensor, dict]:
    lines = quality_focal_loss(logits[:, :n_lines], target[:, :n_lines]) / target[:, :n_lines].sum().clamp(min=1)
    points = quality_focal_loss(logits[:, n_lines:], target[:, n_lines:]) / target[:, n_lines:].sum().clamp(min=1)
    return lines + points, {"lines": lines.item(), "keypoints": points.item()}


#: Consecutive out-of-memory steps tolerated before training gives up.
MAX_MEMORY_FAILURES = 20


def _out_of_memory(exc: BaseException) -> bool:
    text = str(exc).lower()
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in text or "out_of_device_memory" in text


def _empty_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "xpu":
        torch.xpu.empty_cache()


def _device_memory_gb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.memory_reserved(device) / 1e9
    if device.type == "xpu":
        return torch.xpu.memory_reserved(device) / 1e9
    return 0.0


def _subsample(names: list[str], limit: int | None, seed: int) -> list[str]:
    if limit is None or limit >= len(names):
        return names
    return sorted(random.Random(seed).sample(names, limit))


def _autocast(device: torch.device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type in ("cuda", "xpu"))


def forward(net: torch.nn.Module, images: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Float32 logits for a uint8 RGB batch, without gradients."""
    x = normalise(images.to(device)).contiguous(memory_format=torch.channels_last)
    with torch.no_grad(), _autocast(device):
        return net(x).float()


class Scorer:
    """Keypoint and line scores of several decoding settings, filled batch by
    batch so heatmaps never pile up in memory."""

    def __init__(self, source: SoccerNetCalibrationSet, geometry: SampleGeometry,
                 settings: list[DecodeSettings], tol: float = 5.0) -> None:
        self.source, self.geometry, self.settings = source, geometry, settings
        self.scores = [(KeypointScore(tol), LineScore(tol)) for _ in settings]

    def add(self, names: list[str], probs: np.ndarray) -> None:
        for name, p in zip(names, probs):
            frame = self.source.load(name)
            truth = from_soccernet(frame.polylines, frame.width, frame.height)
            iw, ih = self.geometry.input_size(frame.width, frame.height)
            scale = (self.geometry.stride * frame.width / iw, self.geometry.stride * frame.height / ih)
            for (kp_score, line_score), s in zip(self.scores, self.settings):
                keypoints, lines = decode(p, scale, s, frame=(frame.width, frame.height))
                kp_score.add({k.landmark_id: (k.u, k.v) for k in keypoints}, truth.keypoints)
                line_score.add({ln.class_id: np.array(ln.points) for ln in lines}, truth.lines,
                               (frame.height, frame.width))


def _batches(loader: ThreadedLoader, names: list[str]):
    """Loader batches with their frame names (the loader must not shuffle)."""
    start = 0
    for images, targets in loader:
        yield names[start:start + len(images)], images, targets
        start += len(images)


def run_validation(net, loader, names, source, geometry, device) -> dict:
    net.eval()
    losses, scorer = [], Scorer(source, geometry, [DecodeSettings()])
    for batch_names, images, targets in _batches(loader, names):
        logits = forward(net, images, device)
        losses.append(heatmap_loss(logits, targets.to(device).float() / 255, len(LINE_IDS))[0].item())
        scorer.add(batch_names, torch.sigmoid(logits).cpu().numpy())
    (kp, ln), = scorer.scores
    k, l_ = kp.totals(), ln.total()
    return {"loss": float(np.mean(losses)), "keypoint_f1": k["f1"], "keypoint_precision": k["precision"],
            "keypoint_recall": k["recall"], "line_f1": l_.f1, "line_precision": l_.precision,
            "line_recall": l_.recall, "score": (k["f1"] + l_.f1) / 2}


def tune_thresholds(net, loader, names, source, geometry, device,
                    grid: tuple[float, ...] = (0.15, 0.2, 0.3, 0.4, 0.5)) -> tuple[DecodeSettings, dict]:
    """Pick the keypoint and line thresholds with the best validation F1."""
    net.eval()
    base = DecodeSettings()
    scorer = Scorer(source, geometry, [replace(base, keypoint_threshold=t, line_threshold=t) for t in grid])
    for batch_names, images, _ in _batches(loader, names):
        scorer.add(batch_names, torch.sigmoid(forward(net, images, device)).cpu().numpy())
    kp_f1 = [kp.totals()["f1"] for kp, _ in scorer.scores]
    line_f1 = [ln.total().f1 for _, ln in scorer.scores]
    best = replace(base, keypoint_threshold=grid[int(np.argmax(kp_f1))],
                   line_threshold=grid[int(np.argmax(line_f1))])
    table = {f"{t:g}": {"keypoint_f1": k, "line_f1": l_} for t, k, l_ in zip(grid, kp_f1, line_f1)}
    return best, table


def train(cfg: TrainConfig, log: Callable[[str], None] = print) -> Path:
    """Train, keep the best checkpoint at ``cfg.out`` (and the last beside
    it), tune its decoding thresholds, and return its path."""
    # Loader threads supply the parallelism; OpenCV's own threads would only
    # compete with them.
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        return _train(cfg, log)
    finally:
        cv2.setNumThreads(threads)


def _train(cfg: TrainConfig, log: Callable[[str], None]) -> Path:
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    source = SoccerNetCalibrationSet(cfg.data)
    train_names = _subsample(training_names(source, "train"), cfg.train_limit, cfg.seed)
    val_names = _subsample(training_names(source, "val"), cfg.val_limit, cfg.seed)
    geometry = SampleGeometry(cfg.input_width, 2, cfg.line_sigma, cfg.point_sigma)
    train_set = SoccerNetSemanticDataset(source, train_names, geometry, Augmentation(), cfg.seed)
    val_set = SoccerNetSemanticDataset(source, val_names, geometry, None)
    train_loader = ThreadedLoader(train_set, cfg.batch_size, shuffle=True, drop_last=True,
                                  threads=cfg.threads, seed=cfg.seed)
    val_loader = ThreadedLoader(val_set, cfg.batch_size, threads=cfg.threads)
    log(f"device {device}; {len(train_names)} training and {len(val_names)} validation frames")

    net = build_network(cfg.network_config(), pretrained=cfg.pretrained).to(device)
    net = net.to(memory_format=torch.channels_last)
    encoder = [p for name, p in net.named_parameters() if name.startswith(("stem.", "layers."))]
    others = [p for name, p in net.named_parameters() if not name.startswith(("stem.", "layers."))]
    optimiser = torch.optim.AdamW([{"params": encoder, "lr": cfg.lr * cfg.encoder_lr_scale},
                                   {"params": others, "lr": cfg.lr}], weight_decay=cfg.weight_decay)
    total = cfg.epochs * len(train_loader)

    def factor(step: int) -> float:
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, factor)
    history, best_score, best_epoch, first, started = [], -1.0, -1, 1, time.time()
    if cfg.resume and cfg.last.is_file():
        state = torch.load(cfg.last, map_location="cpu", weights_only=True)
        if state["config"] != cfg.network_config():
            raise ValueError(f"{cfg.last} was trained with a different network configuration")
        net.load_state_dict(state["state_dict"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        history = state["training"]["history"]
        first = state["training"]["epoch"] + 1
        best = max(history, key=lambda h: h["score"])
        best_score, best_epoch = best["score"], best["epoch"]
        train_loader.epoch = first - 1
        log(f"resuming after epoch {first - 1} (best so far: epoch {best_epoch})")
    info = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            "train_frames": len(train_names), "val_frames": len(val_names), "device": str(device),
            "torch": str(torch.__version__), "python": platform.python_version()}
    for epoch in range(first, cfg.epochs + 1):
        net.train()
        tick, seen, running = time.time(), 0, []
        failures = 0
        for step, (images, targets) in enumerate(train_loader, 1):
            try:
                x = normalise(images.to(device)).contiguous(memory_format=torch.channels_last)
                y = targets.to(device).float() / 255
                with _autocast(device):
                    logits = net(x)
                loss, _ = heatmap_loss(logits.float(), y, len(LINE_IDS))
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                optimiser.step()
                schedule.step()
                running.append(loss.item())
                failures = 0
            except RuntimeError as exc:
                # An integrated GPU takes its memory from system RAM, so other
                # programs can briefly starve it. Skip the batch and carry on.
                if not _out_of_memory(exc) or failures >= MAX_MEMORY_FAILURES:
                    raise
                failures += 1
                log(f"epoch {epoch} step {step}: out of device memory, skipping the batch ({failures})")
                x = y = logits = loss = None
                optimiser.zero_grad(set_to_none=True)
                _empty_cache(device)
                time.sleep(5)
            seen += len(images)
            if step % 100 == 0 or step == len(train_loader):
                rate = seen / (time.time() - tick)
                log(f"epoch {epoch} step {step}/{len(train_loader)} loss {np.mean(running[-100:] or [np.nan]):.4f} "
                    f"({rate:.1f} img/s, device memory {_device_memory_gb(device):.2f} GB)")
        val = run_validation(net, val_loader, val_names, source, geometry, device)
        val.update(epoch=epoch, train_loss=float(np.mean(running or [np.nan])), minutes=(time.time() - started) / 60,
                   skipped_batches=len(train_loader) - len(running))
        history.append(val)
        log(f"epoch {epoch} val loss {val['loss']:.4f} keypoint F1 {val['keypoint_f1']:.3f} "
            f"(P {val['keypoint_precision']:.3f} R {val['keypoint_recall']:.3f}) line F1 {val['line_f1']:.3f} "
            f"(P {val['line_precision']:.3f} R {val['line_recall']:.3f})")
        training = {**info, "history": history, "best_epoch": best_epoch}
        save_checkpoint(cfg.last, net, cfg.network_config(),
                        {"training": {**training, "epoch": epoch}, "optimiser": optimiser.state_dict(),
                         "schedule": schedule.state_dict()})
        if val["score"] > best_score:
            best_score, best_epoch = val["score"], epoch
            training["best_epoch"] = epoch
            save_checkpoint(cfg.out, net, cfg.network_config(), {"training": training})

    best_net, payload = load_checkpoint(cfg.out, device)
    settings, table = tune_thresholds(best_net, val_loader, val_names, source, geometry, device)
    log(f"best epoch {best_epoch}; tuned thresholds: keypoints {settings.keypoint_threshold}, "
        f"lines {settings.line_threshold}")
    training = {**payload["training"], "best_epoch": best_epoch, "history": history,
                "threshold_search": table, "minutes": (time.time() - started) / 60,
                "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    save_checkpoint(cfg.out, best_net, cfg.network_config(), {"training": training, "decode": asdict(settings)})
    return cfg.out
