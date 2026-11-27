"""Fine-tune RF-DETR to tell players, goalkeepers, referees, other people and
the ball apart, on SoccerNet Game State Reconstruction (GSR).

COCO weights know only "person" and "sports ball". This starts from them,
replaces the class head with the project's five role classes
(``classes.ROLE_LABELS``) and trains on GSR ``train`` clips, choosing the
checkpoint on ``valid`` clips; ``test`` is left for the final benchmark.

**Kit recolouring.** A detector trained on three matches learns their kits:
"black or yellow means referee", "white means player". With
``--recolour P``, each training frame is, with probability P, recoloured
kit by kit: every team's players, each goalkeeper and the referees get
their own random hue shift and saturation change (and sometimes a tint of
white, grey or black kits, or a light/dark swap), applied to the
non-grass, non-skin pixels of their boxes. Absolute kit colours stop being
a cue, while "who wears the same kit as whom" stays true, which is the
cue that tells a referee from a player.

**More matches.** ``--extra-split valid`` adds the ``valid`` clips to the
training data, except every ``--holdout-every``-th clip, which is kept for
choosing the epoch. GSR's splits hold three matches each, so this doubles
the kits the network sees; the held-out clips come from the same matches,
so the final measurement must be on ``test``.

RF-DETR's own trainer runs on PyTorch Lightning, which has no Intel XPU
support, so this is a plain PyTorch loop around RF-DETR's network and loss
(``LWDETR``, ``SetCriterion``) with its learning-rate groups (lower and
layer-decayed for the backbone), AdamW, warm-up then cosine decay, gradient
clipping and an exponential moving average of the weights. Frames are
resized without antialiasing, as RF-DETR's inference does, to the training
shape, which keeps the broadcast aspect ratio (544x960 by default).

    python -m backend.vision.detection.train [--variant RFDETRMedium] [--shape 544 960]
        [--epochs 6] [--batch 2] [--accumulate 4] [--step 5] [--device xpu] [--resume]

Writes ``models/rf_detr/rf-detr-roles.pth`` (loadable by
``RFDETR.from_checkpoint``) and ``rf-detr-roles.json`` (the variant, input
shape, training record; thresholds are added by ``--thresholds``).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..evaluation.soccernet_gsr import DEFAULT_GSR, GsrBox, GsrFrame, GsrSplit, read_sequence
from .classes import ROLE_LABELS
from .detector import MODELS_DIR, ROLE_CHECKPOINT, file_sha256, pick_device
from .kit import grass_hue

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CLASS_INDEX = {name: i for i, name in enumerate(ROLE_LABELS)}


@dataclass
class TrainSettings:
    variant: str = "RFDETRMedium"
    shape: tuple[int, int] = (544, 960)
    epochs: int = 6
    batch: int = 2
    accumulate: int = 4
    step: int = 5
    lr: float = 1e-4
    lr_encoder: float = 1.5e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 300
    clip: float = 0.1
    ema_decay: float = 0.993
    gradient_checkpointing: bool = False
    val_step: int = 50
    seed: int = 0
    workers: int = 4
    #: Probability of recolouring a training frame's kits.
    recolour: float = 0.0
    #: Another split to train on too (``valid``), and every n-th of its
    #: clips held out for choosing the epoch.
    extra_split: str | None = None
    holdout_every: int = 4


def kit_identity(box: GsrBox, index: int) -> str | None:
    """Who wears the same kit: each team's players, each team's goalkeeper,
    the referees; anyone else alone; the ball is not recoloured."""
    if box.class_name == "ball":
        return None
    if box.class_name in ("player", "goalkeeper"):
        return f"{box.class_name}:{box.team or '?'}"
    if box.class_name == "referee":
        return "referee"
    return f"other:{index}"


def recolour_kits(image: np.ndarray, boxes: np.ndarray, identities: list[str | None],
                  rng: random.Random) -> np.ndarray:
    """``image`` (RGB) with each kit identity's pixels recoloured at random,
    the same way for every box of one identity (see the module notes).
    Grass (near the frame's grass hue) and skin are left alone; boxes are
    painted from back to front (by their bottom edge)."""
    if len(boxes) == 0:
        return image
    hsv = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0].astype(np.int16)
    sat = hsv[..., 1]
    val = hsv[..., 2]
    grass = grass_hue(hsv)
    dh = np.abs(hue - grass)
    dh = np.minimum(dh, 180 - dh)
    # Tighter than the kit descriptor's grass test, so yellow kits are still recoloured.
    paintable = ~((dh < 6) & (sat > 50) & (val > 30))
    paintable &= ~((hue <= 25) & (sat >= 40) & (sat <= 170) & (val >= 60))  # skin
    out = hsv.copy()
    height, width = image.shape[:2]
    params: dict[str, tuple] = {}
    for i in sorted(range(len(boxes)), key=lambda k: boxes[k][3]):
        identity = identities[i]
        if identity is None:
            continue
        if identity not in params:
            params[identity] = (rng.randrange(180), rng.uniform(0.7, 1.3), rng.random() < 0.3,
                                rng.randrange(180), rng.uniform(60, 160), rng.random() < 0.15)
        shift, gain, tint, tint_hue, tint_sat, invert = params[identity]
        x0, y0, x1, y1 = boxes[i]
        x0, x1 = max(int(x0), 0), min(int(np.ceil(x1)), width)
        y0, y1 = max(int(y0), 0), min(int(np.ceil(y1)), height)
        if x1 <= x0 or y1 <= y0:
            continue
        region = (slice(y0, y1), slice(x0, x1))
        mask = paintable[region]
        h = hsv[region][..., 0].astype(np.int16)
        s = hsv[region][..., 1].astype(np.float32)
        v = hsv[region][..., 2].astype(np.float32)
        coloured = s >= 50
        new_h = (h + shift) % 180
        new_s = np.clip(s * gain, 0, 255)
        new_v = v
        if tint:
            new_h = np.where(coloured, new_h, tint_hue)
            new_s = np.where(coloured, new_s, np.maximum(new_s, tint_sat))
        if invert:
            new_v = np.where(coloured, v, 255 - v)
        target = out[region]
        target[..., 0] = np.where(mask, new_h, target[..., 0])
        target[..., 1] = np.where(mask, new_s, target[..., 1])
        target[..., 2] = np.where(mask, new_v, target[..., 2])
    return cv2.cvtColor(out, cv2.COLOR_HSV2RGB)


class GsrTrainingSet(Dataset):
    """GSR frames as (normalised image tensor, target), with augmentation:
    horizontal flip, a random zoom-in crop (as a broadcast camera zooms),
    colour jitter and, with probability ``recolour``, kit recolouring.
    Boxes are normalised ``cx, cy, w, h`` as RF-DETR's loss expects."""

    def __init__(self, frames: list[GsrFrame], shape: tuple[int, int], augment: bool,
                 recolour: float = 0.0) -> None:
        self.frames = frames
        self.shape = shape
        self.augment = augment
        self.recolour = recolour

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int):
        frame = self.frames[i]
        image = cv2.imdecode(np.fromfile(str(frame.path), dtype=np.uint8), cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        boxes = np.array([b.as_list() for b in frame.boxes], dtype=np.float32).reshape(-1, 4)
        labels = np.array([CLASS_INDEX[b.class_name] for b in frame.boxes], dtype=np.int64)
        identities = [kit_identity(b, k) for k, b in enumerate(frame.boxes)]
        if self.augment:
            rng = random.Random()
            scale = rng.uniform(0.6, 1.0) if rng.random() < 0.5 else 1.0
            cw, ch = int(width * scale), int(height * scale)
            x0, y0 = rng.randint(0, width - cw), rng.randint(0, height - ch)
            image = image[y0:y0 + ch, x0:x0 + cw]
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            boxes = boxes - np.array([x0, y0, x0, y0], np.float32)
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, cw)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, ch)
            kept = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])) >= 0.4 * np.maximum(area, 1e-6)
            boxes, labels = boxes[kept], labels[kept]
            identities = [identity for identity, keep in zip(identities, kept) if keep]
            height, width = ch, cw
            if rng.random() < 0.5:
                image = image[:, ::-1]
                boxes = np.stack([width - boxes[:, 2], boxes[:, 1], width - boxes[:, 0], boxes[:, 3]], axis=1)
            if self.recolour and rng.random() < self.recolour:
                image = recolour_kits(image, boxes, identities, rng)
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float().div_(255)
        tensor = F.interpolate(tensor[None], size=self.shape, mode="bilinear", align_corners=False,
                               antialias=False)[0]
        if self.augment:
            tensor = _jitter(tensor)
        tensor = (tensor - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
        b = torch.from_numpy(boxes)
        cxcywh = torch.stack([(b[:, 0] + b[:, 2]) / 2 / width, (b[:, 1] + b[:, 3]) / 2 / height,
                              (b[:, 2] - b[:, 0]) / width, (b[:, 3] - b[:, 1]) / height], dim=1).clamp(0, 1)
        target = {"labels": torch.from_numpy(labels), "boxes": cxcywh.reshape(-1, 4),
                  "orig_size": torch.tensor(self.shape), "size": torch.tensor(self.shape)}
        return tensor, target


def _jitter(image: torch.Tensor) -> torch.Tensor:
    brightness = random.uniform(0.8, 1.2)
    contrast = random.uniform(0.8, 1.2)
    saturation = random.uniform(0.8, 1.2)
    image = image * brightness
    mean = image.mean()
    image = (image - mean) * contrast + mean
    grey = image.mean(dim=0, keepdim=True)
    image = (image - grey) * saturation + grey
    return image.clamp(0, 1)


def _collate(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def _param_groups(net, namespace) -> list[dict]:
    """RF-DETR's groups: layer-decayed backbone rates, decoder and the rest."""
    pairs = net.backbone[0].get_named_param_lr_pairs(namespace, prefix="backbone.0")
    decoder = [p for n, p in net.named_parameters() if "transformer.decoder" in n and p.requires_grad]
    other = [p for n, p in net.named_parameters()
             if n not in pairs and "transformer.decoder" not in n and p.requires_grad]
    groups = [{"params": other, "lr": namespace.lr}, *pairs.values(),
              {"params": decoder, "lr": namespace.lr * namespace.lr_component_decay}]
    for g in groups:
        g["initial_lr"] = g["lr"]
    return groups


def _load_model(settings: TrainSettings, device: str):
    import rfdetr

    cls = getattr(rfdetr, settings.variant)
    weights = MODELS_DIR / str(cls._model_config_class.model_fields["pretrain_weights"].default)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return cls(num_classes=len(ROLE_LABELS), pretrain_weights=str(weights), device=device,
               gradient_checkpointing=settings.gradient_checkpointing)


def save(path: Path, rf, state: dict, record: dict, variant: str) -> None:
    """A checkpoint ``RFDETR.from_checkpoint`` reads, and its record."""
    args = copy.copy(rf.model.args)
    args.class_names = list(ROLE_LABELS)
    args.num_classes = len(ROLE_LABELS)
    args.pretrain_weights = None
    args.resume = ""
    args.dataset_dir = None
    args.output_dir = "output"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save({"model": state, "args": args, "model_name": variant}, temp)
    temp.replace(path)
    record = {**record, "weights_sha256": file_sha256(path)}
    path.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def _validate(rf_eval, frames: list[GsrFrame], shape) -> dict:
    from ..evaluation.detection_metrics import Box, DetectionTally

    tally = DetectionTally()
    for frame in frames:
        image = cv2.cvtColor(cv2.imdecode(np.fromfile(str(frame.path), dtype=np.uint8), cv2.IMREAD_COLOR),
                             cv2.COLOR_BGR2RGB)
        found = rf_eval.predict(image, threshold=0.05, shape=shape, include_source_image=False)
        names = found.data["class_name"]
        predictions = [Box(str(names[i]), *map(float, found.xyxy[i]), float(found.confidence[i]))
                       for i in range(len(found))]
        truths = [Box(b.class_name, *b.as_list()) for b in frame.boxes]
        tally.add(predictions, truths, frame.height)
    summary = tally.summary()
    aps = {k: v["ap50"] for k, v in summary["classes"].items()}
    main = [aps.get(c) for c in ("player", "goalkeeper", "referee", "ball")]
    return {"ap50": aps, "score": float(np.mean([a or 0.0 for a in main]))}


def train(settings: TrainSettings, data: Path = DEFAULT_GSR, out: Path = ROLE_CHECKPOINT,
          device: str | None = None, resume: bool = False, log=print) -> dict:
    from rfdetr._namespace import _namespace_from_configs
    from rfdetr.config import TrainConfig
    from rfdetr.models.lwdetr import build_criterion_from_config
    from rfdetr.utilities.tensors import NestedTensor

    torch.manual_seed(settings.seed)
    random.seed(settings.seed)
    device = pick_device(device)
    rf = _load_model(settings, device)
    net = rf.model.model.to(device)
    train_config = TrainConfig(dataset_dir=str(data), output_dir=str(out.parent), lr=settings.lr,
                               lr_encoder=settings.lr_encoder, weight_decay=settings.weight_decay)
    criterion, _ = build_criterion_from_config(rf.model_config, train_config)
    criterion.to(device)
    namespace = _namespace_from_configs(rf.model_config, train_config)
    optimizer = torch.optim.AdamW(_param_groups(net, namespace), lr=settings.lr,
                                  weight_decay=settings.weight_decay, foreach=False)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    train_frames = GsrSplit(data, "train").frames(settings.step)
    held_out: list[str] = []
    if settings.extra_split:
        sequences = GsrSplit(data, settings.extra_split).sequences()
        held = set(sequences[::settings.holdout_every])
        held_out = sorted(p.name for p in held)
        for folder in sequences:
            if folder not in held:
                train_frames.extend(read_sequence(folder)[::settings.step])
        val_frames = [f for folder in sorted(held) for f in read_sequence(folder)[::settings.val_step]]
    else:
        val_frames = GsrSplit(data, "valid").frames(settings.val_step)
    loader = DataLoader(GsrTrainingSet(train_frames, settings.shape, augment=True, recolour=settings.recolour),
                        batch_size=settings.batch,
                        shuffle=True, num_workers=settings.workers, collate_fn=_collate, drop_last=True,
                        persistent_workers=settings.workers > 0)
    updates_per_epoch = len(loader) // settings.accumulate
    total = updates_per_epoch * settings.epochs
    log(f"{len(train_frames)} training frames ({settings.step}-frame step), {len(val_frames)} validation frames; "
        f"{total} updates of {settings.batch * settings.accumulate} frames on {device}")

    rf_eval = _load_model(settings, device)
    # The head was replaced: name its classes, or predictions are read as COCO's.
    rf_eval.model.class_names = list(ROLE_LABELS)
    rf_eval.model.args.class_names = list(ROLE_LABELS)
    trained_on = "SoccerNet GSR 2025 train"
    if settings.extra_split:
        trained_on += f" + {settings.extra_split} (all but every {settings.holdout_every}th clip)"
    trained_on += ", fine-tuned from COCO"
    if settings.recolour:
        trained_on += f"; kits recoloured in {settings.recolour:.0%} of frames"
    record = {"variant": settings.variant, "shape": list(settings.shape), "labels": list(ROLE_LABELS),
              "trained_on": trained_on, "settings": asdict(settings), "held_out_clips": held_out,
              "epochs": []}
    state_path = out.with_suffix(".state.pt")
    start_epoch, update, best = 0, 0, -1.0
    if resume and state_path.is_file():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, update, best, record = state["epoch"], state["update"], state["best"], state["record"]
        log(f"resumed at epoch {start_epoch}, update {update}")

    weight_dict = criterion.weight_dict
    for epoch in range(start_epoch, settings.epochs):
        net.train()
        criterion.train()
        started = time.perf_counter()
        running = 0.0
        optimizer.zero_grad(set_to_none=True)
        for k, (images, targets) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            targets = [{key: v.to(device) for key, v in t.items()} for t in targets]
            mask = torch.zeros(images.shape[0], *images.shape[2:], dtype=torch.bool, device=device)
            with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16):
                outputs = net(NestedTensor(images, mask), targets)
            losses = criterion(outputs, targets)
            loss = sum(losses[key] * weight_dict[key] for key in losses if key in weight_dict)
            (loss / settings.accumulate).backward()
            running += float(loss.detach())
            if (k + 1) % settings.accumulate:
                continue
            # Warm-up, then cosine decay to 5% of the starting rate.
            factor = (min(1.0, (update + 1) / settings.warmup_steps)
                      * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(update / max(total, 1), 1.0)))))
            for g in optimizer.param_groups:
                g["lr"] = g["initial_lr"] * factor
            torch.nn.utils.clip_grad_norm_(net.parameters(), settings.clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            update += 1
            decay = settings.ema_decay * (1 - math.exp(-update / 2000))
            with torch.no_grad():
                for e, p in zip(ema.state_dict().values(), net.state_dict().values()):
                    if e.dtype.is_floating_point:
                        e.mul_(decay).add_(p.detach(), alpha=1 - decay)
                    else:
                        e.copy_(p)
            if update % 50 == 0:
                rate = (time.perf_counter() - started) / (k + 1)
                log(f"epoch {epoch + 1} update {update}/{total} loss {running / settings.accumulate / 50:.3f} "
                    f"({rate:.2f} s/frame-batch, epoch ends in {rate * (len(loader) - k - 1) / 60:.0f} min)")
                running = 0.0
        rf_eval.model.model.load_state_dict(ema.state_dict())
        rf_eval.model.model.eval()
        with torch.no_grad():
            val = _validate(rf_eval, val_frames, settings.shape)
        entry = {"epoch": epoch + 1, "updates": update, "minutes": round((time.perf_counter() - started) / 60, 1),
                 **val}
        record["epochs"].append(entry)
        log(f"epoch {epoch + 1}: validation AP50 {json.dumps({k: round(v or 0, 3) for k, v in val['ap50'].items()})}")
        if val["score"] > best:
            best = val["score"]
            save(out, rf, {k: v.detach().cpu() for k, v in ema.state_dict().items()},
                 {**record, "best_epoch": epoch + 1}, settings.variant)
            log(f"  saved {out} (mean AP50 of player/goalkeeper/referee/ball {best:.3f})")
        torch.save({"model": net.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1, "update": update, "best": best, "record": record}, state_path)
    return record


def add_thresholds(report: Path, out: Path = ROLE_CHECKPOINT,
                   limits: dict[str, int] | None = None) -> dict[str, float]:
    """Store the per-class thresholds chosen on a ``valid`` benchmark report
    in the checkpoint's record, for the app to show detections at, with the
    per-frame role limits (if the experiment adopted any) they were chosen
    under. A report post-processed by ``evaluation roles`` (duplicate
    merging and the kit check, as the app does) records how in
    ``thresholds_from``."""
    from ..evaluation.detection_benchmark import chosen_thresholds

    data = json.loads(report.read_text(encoding="utf-8"))
    if data.get("split") != "valid":
        raise ValueError("Choose thresholds on the valid split only.")
    thresholds = {k: v for k, v in chosen_thresholds(data, limits=limits).items() if k in ROLE_LABELS}
    path = out.with_suffix(".json")
    record = json.loads(path.read_text(encoding="utf-8"))
    record["thresholds"] = thresholds
    record["role_limits"] = limits
    processing = data.get("processing")
    if processing is not None:
        # Thresholds chosen on a report post-processed as the app does: the
        # app then post-processes the same way (kit check or not).
        record["kit_check"] = bool(processing.get("kit_check"))
    record["thresholds_from"] = {"report": report.name, "split": "valid", "rule": "best F1 per class, IoU 0.5",
                                 "processing": data.get("processing")}
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return thresholds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.vision.detection.train", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = TrainSettings()
    parser.add_argument("--variant", default=defaults.variant)
    parser.add_argument("--shape", type=int, nargs=2, default=list(defaults.shape), metavar=("H", "W"))
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch", type=int, default=defaults.batch)
    parser.add_argument("--accumulate", type=int, default=defaults.accumulate)
    parser.add_argument("--step", type=int, default=defaults.step, help="Use every N-th training frame.")
    parser.add_argument("--val-step", type=int, default=defaults.val_step)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--workers", type=int, default=defaults.workers)
    parser.add_argument("--recolour", type=float, default=defaults.recolour,
                        help="Probability of recolouring a frame's kits (team-consistent hue shifts).")
    parser.add_argument("--extra-split", default=None, choices=["valid"],
                        help="Also train on this split, holding out every --holdout-every-th clip for selection.")
    parser.add_argument("--holdout-every", type=int, default=defaults.holdout_every)
    parser.add_argument("--checkpointing", action="store_true",
                        help="Gradient checkpointing (failed with out-of-memory errors on Intel XPU).")
    parser.add_argument("--data", type=Path, default=DEFAULT_GSR)
    parser.add_argument("--out", type=Path, default=ROLE_CHECKPOINT)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--thresholds", type=Path, default=None,
                        help="Only add thresholds chosen on this valid-split benchmark report.")
    parser.add_argument("--role-limits", default=None,
                        help='With --thresholds: per-frame limits to adopt, e.g. "referee=3,goalkeeper=2".')
    args = parser.parse_args(argv)
    if args.thresholds is not None:
        from ..evaluation.detection_benchmark import parse_limits

        print(add_thresholds(args.thresholds, args.out, parse_limits(args.role_limits)))
        return 0
    settings = TrainSettings(variant=args.variant, shape=tuple(args.shape), epochs=args.epochs, batch=args.batch,
                             accumulate=args.accumulate, step=args.step, val_step=args.val_step, lr=args.lr,
                             workers=args.workers, gradient_checkpointing=args.checkpointing,
                             recolour=args.recolour, extra_split=args.extra_split,
                             holdout_every=args.holdout_every)
    train(settings, args.data, args.out, args.device, args.resume, log=lambda m: print(m, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
