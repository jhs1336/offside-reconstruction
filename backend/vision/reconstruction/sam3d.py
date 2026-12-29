"""SAM 3D Body (Meta): a full 3D body mesh for each person, from the frame,
their box and refined mask, the calibrated camera's intrinsics and their 2D
landmarks as keypoint prompts.

This module is the only place that uses the vendored model code
(``third_party/sam_3d_body``, SAM License). The checkpoints are gated on
Hugging Face (``VARIANTS``): request access on the model page and log in
(``hf auth login``) before the first use, which downloads them.

What it is given, per person (``BodyRequest``), in the frame's pinhole
image (``inputs.pinhole_frame``):

- the box, which the model crops around;
- the refined mask, when the checkpoint takes one (``uses_mask``);
- the camera's intrinsic matrix ``K``. The model conditions on the rays
  of the crop's pixels, and puts the body at the depth where its size
  matches the crop under that focal length; with the real ``K`` the
  camera-frame estimate is in the same projective frame as the
  calibration, which is what ``placement`` needs;
- keypoint clicks (``prompts``), given one at a time as the model was
  trained.

The body decoder alone is run (``inference_type="body"``): at broadcast
size a hand is a few pixels, too small for the separate hand decoder.
"""

from __future__ import annotations

import contextlib
import io
import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from backend.vision.detection.detector import pick_device

from .models import BodyModelInfo
from .loading import downloaded, without_random_start
from .prompts import Candidates, PromptSettings, all_clicks, next_click

#: Checkpoint name: Hugging Face repository.
VARIANTS: dict[str, str] = {
    "sam-3d-body-dinov3": "facebook/sam-3d-body-dinov3",
    "sam-3d-body-vith": "facebook/sam-3d-body-vith",
}
DEFAULT_VARIANT = "sam-3d-body-dinov3"
LICENCE = "SAM License"
#: What a checkpoint's folder holds.
_FILES = ("model.ckpt", "model_config.yaml", "assets/mhr_model.pt")
#: Checkpoints known to hold every weight the network starts with at random:
#: loaded with and without that start, all 1,242 tensors were the same.
_COMPLETE = ("sam-3d-body-dinov3",)
#: People run through the model together.
BATCH_SIZE = 8
#: MHR's facial expression parameters (left at zero).
_EXPRESSION = 72

log = logging.getLogger(__name__)


class BodyModelUnavailable(RuntimeError):
    """The body model cannot run here; the message is for the user."""


class GpuMemoryError(BodyModelUnavailable):
    """The GPU has too little free memory for the model (other models loaded
    in the same process may hold it); the message is for the user."""


#: Modules of the hand decoder: never used by body-only inference, so they
#: stay on the CPU (about 0.8 GB: a second MHR body model and the decoder).
HAND_SUFFIX = "_hand"


#: A GPU with less memory than this (GB) does not hold SAM 3D Body (about
#: 2.5 GB, more while it runs) beside every other model of the app.
SMALL_GPU_GB = 12.0


def _is_oom(exc: BaseException) -> bool:
    import torch

    # Intel's says UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY.
    text = str(exc).lower().replace("_", " ")
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in text or "out of device memory" in text


def _empty_cache(device: str) -> None:
    import gc

    import torch

    gc.collect()
    backend = getattr(torch, device.split(":")[0], None)
    if backend is not None and hasattr(backend, "empty_cache"):
        backend.empty_cache()


def _free_memory(device: str) -> str:
    import torch

    backend = getattr(torch, device.split(":")[0], None)
    try:
        free, total = backend.mem_get_info()
        return f"{free / 2**30:.1f} GB of the GPU's {total / 2**30:.1f} GB is free"
    except Exception:  # not every backend reports it
        return "the GPU has too little free memory"


@dataclass(frozen=True)
class BodyRequest:
    #: ``x0, y0, x1, y1`` in the pinhole image.
    box: np.ndarray
    #: Boolean, the pinhole image's size, or ``None``.
    mask: np.ndarray | None
    candidates: Candidates


@dataclass(frozen=True)
class BodyEstimate:
    """One person's body in the camera frame (OpenCV axes, metres)."""

    #: ``(V, 3)`` vertices and ``(70, 3)`` MHR70 keypoints, translation included.
    vertices: np.ndarray
    keypoints: np.ndarray
    #: ``(70, 2)``: the model's own projection of its keypoints (pinhole pixels).
    keypoints_2d: np.ndarray
    #: The same body in the rest pose, standing: its height (m).
    rest_height_m: float
    #: Landmark names given as clicks, in order.
    clicks: tuple[str, ...]
    #: The model's parameters (MHR): global rotation, body pose, shape,
    #: scale, hands. Approach C fits from them (``posable``).
    params: dict[str, list[float]] = field(default_factory=dict)
    #: The model's translation of the body in the camera frame
    #: (``pred_cam_t``, metres): ``vertices`` minus the posed body's own.
    translation: np.ndarray | None = None


class SamBodyEstimator:
    """Loads a SAM 3D Body checkpoint on first use; one inference at a time."""

    def __init__(self, variant: str = DEFAULT_VARIANT, device: str | None = None,
                 batch_size: int = BATCH_SIZE) -> None:
        if variant not in VARIANTS:
            raise KeyError(variant)
        self.variant = variant
        self.device = pick_device(device)
        self.batch_size = batch_size
        self._model = None
        self._cfg = None
        self._transform = None
        self._on_device = False
        self.faces: np.ndarray | None = None
        self._parts = None

    # --- loading ---------------------------------------------------------

    def load(self) -> None:
        """Load the checkpoint (on the CPU, once), then move what body
        inference uses to the device. Raises :class:`GpuMemoryError` when it
        does not fit; the CPU copy is kept, so a later call only moves it."""
        if self._model is None:
            self._load_cpu()
        if not self._on_device:
            self._to_device()

    def needs_room(self) -> bool:
        """It is not on the GPU yet, and the GPU is too small to hold it beside
        the app's other models: let those go first."""
        return not self._on_device and self._small_gpu()

    def crowds_gpu(self) -> bool:
        """It is on a GPU too small for the app's other models beside it."""
        return self._on_device and self._small_gpu()

    def _small_gpu(self) -> bool:
        if self.device == "cpu":
            return False
        import torch

        try:
            total = getattr(torch, self.device.split(":")[0]).mem_get_info()[1]
        except Exception:  # not every backend reports it
            return False
        return total / 2**30 < SMALL_GPU_GB

    def _move(self, device: str) -> None:
        model = self._model
        for name, module in model.named_children():
            if not name.endswith(HAND_SUFFIX):
                module.to(device)
        # The model's own buffers (the image mean and spread) are in no submodule.
        for name, buf in list(model._buffers.items()):
            if buf is not None:
                model._buffers[name] = buf.to(device)

    def _to_device(self) -> None:
        if self.device == "cpu":
            self._on_device = True
            return
        try:
            self._move(self.device)
        except Exception as exc:
            if not _is_oom(exc):
                raise
            self._move("cpu")
            _empty_cache(self.device)
            raise GpuMemoryError(
                f"Not enough GPU memory to load SAM 3D Body (it needs about 2.5 GB): {_free_memory(self.device)}."
            ) from None
        self._on_device = True

    def _load_cpu(self) -> None:
        try:
            from huggingface_hub.errors import GatedRepoError
        except ImportError as exc:  # pragma: no cover - a dependency of transformers
            raise BodyModelUnavailable(f"huggingface_hub is missing: {exc}") from None
        try:
            from torchvision.transforms import ToTensor

            from third_party.sam_3d_body.build_models import load_sam_3d_body
            from third_party.sam_3d_body.data.transforms import (
                Compose,
                GetBBoxCenterScale,
                TopdownAffine,
                VisionTransformWrapper,
            )
        except ImportError as exc:
            raise BodyModelUnavailable(
                f"SAM 3D Body cannot be imported ({exc}); install the `body3d` extra "
                "(uv sync --extra body3d, with your torch extra).") from None
        repo = VARIANTS[self.variant]
        try:
            folder = downloaded(repo, _FILES)
        except GatedRepoError:
            raise BodyModelUnavailable(
                f"{repo} is gated: request access on https://huggingface.co/{repo} with your Hugging Face "
                "account, then log in on this machine (hf auth login).") from None
        except Exception as exc:  # no network, disk full
            raise BodyModelUnavailable(f"{repo} could not be downloaded: {exc}") from None
        # Upstream warns of the state dict's missing keys: the MHR model's own
        # buffers (loaded from mhr_model.pt) and DINOv3's training mask token,
        # none of which the checkpoint holds; DINOv3 warns that it ignores the
        # training-only drop-path rate. Kept out of the server's output.
        quiet = [logging.getLogger(n) for n in ("third_party.sam_3d_body.utils.checkpoint", "dinov3")]
        levels = [q.level for q in quiet]
        for q in quiet:
            q.setLevel(logging.ERROR)
        printed = io.StringIO()
        try:
            start = without_random_start() if self.variant in _COMPLETE else contextlib.nullcontext()
            with contextlib.redirect_stdout(printed), start:
                # On the CPU first: the hand decoder stays there (see HAND_SUFFIX).
                model, cfg = load_sam_3d_body(checkpoint_path=f"{folder}/model.ckpt", device="cpu",
                                              mhr_path=f"{folder}/assets/mhr_model.pt")
        finally:
            for q, level in zip(quiet, levels):
                q.setLevel(level)
        log.debug("SAM 3D Body loading: %s", printed.getvalue())
        # The crop transform of upstream's SAM3DBodyEstimator (not used: it
        # runs its own detector, segmenter and field-of-view estimator).
        self._transform = Compose([GetBBoxCenterScale(),
                                   TopdownAffine(input_size=cfg.MODEL.IMAGE_SIZE, use_udp=False),
                                   VisionTransformWrapper(ToTensor())])
        self._model, self._cfg = model, cfg
        self.faces = model.head_pose.faces.detach().cpu().numpy().astype(np.int64)

    @property
    def uses_mask(self) -> bool:
        return self._cfg is not None and self._cfg.MODEL.PROMPT_ENCODER.get("MASK_EMBED_TYPE", None) is not None

    @property
    def max_clicks(self) -> int:
        if self._cfg is None or not self._cfg.MODEL.PROMPT_ENCODER.ENABLE:
            return 0
        return int(self._cfg.MODEL.PROMPT_ENCODER.MAX_NUM_CLICKS)

    def info(self) -> BodyModelInfo:
        return BodyModelInfo(
            name=self.variant, weights=VARIANTS[self.variant], licence=LICENCE, body_model="MHR",
            device=self.device, vertices=0 if self.faces is None else int(self.faces.max()) + 1,
            faces=0 if self.faces is None else len(self.faces), uses_mask=self.uses_mask,
            max_clicks=self.max_clicks)

    # --- inference -------------------------------------------------------

    def estimate(self, image_rgb: np.ndarray, intrinsics: np.ndarray, requests: list[BodyRequest],
                 settings: PromptSettings, progress: Callable[[int, int], None] | None = None) -> list[BodyEstimate]:
        """``progress(done, total)`` is told after every pass of the model, in
        people times passes; what it raises stops the work there."""
        self.load()
        passes = 1 + (min(settings.max_clicks, self.max_clicks) if settings.mode == "worst" else 0)
        out: list[BodyEstimate] = []
        size = self.batch_size
        start = 0
        while start < len(requests):
            batch = requests[start:start + size]

            def told(n: int, before: int = start, people: int = len(batch)) -> None:
                if progress is not None:
                    progress(before * passes + people * min(n, passes), len(requests) * passes)

            try:
                out += self._estimate_batch(image_rgb, intrinsics, batch, settings, told)
            except Exception as exc:
                if not _is_oom(exc):
                    raise
                _empty_cache(self.device)
                if size == 1:
                    raise GpuMemoryError(
                        f"Not enough GPU memory to run SAM 3D Body on one person: {_free_memory(self.device)}."
                    ) from None
                size = max(1, size // 2)  # fewer people at a time
                log.warning("SAM 3D Body ran out of GPU memory; retrying %d people at a time.", size)
                continue
            told(passes)
            start += size
        return out

    def _estimate_batch(self, image_rgb, intrinsics, requests: list[BodyRequest],
                        settings: PromptSettings, told: Callable[[int], None]) -> list[BodyEstimate]:
        import torch

        from third_party.sam_3d_body.data.utils.prepare_batch import prepare_batch
        from third_party.sam_3d_body.utils import recursive_to

        model = self._model
        boxes = np.stack([r.box for r in requests]).astype(np.float32)
        masks = None
        if self.uses_mask and any(r.mask is not None for r in requests):
            h, w = image_rgb.shape[:2]
            masks = np.stack([r.mask if r.mask is not None else np.zeros((h, w), bool) for r in requests])
            masks = masks.astype(np.uint8)[..., None]
            scores = np.array([1.0 if r.mask is not None else 0.0 for r in requests], np.float32)
        with torch.no_grad():
            batch = prepare_batch(image_rgb, self._transform, boxes, masks, scores if masks is not None else None)
            batch = recursive_to(batch, self.device)
            model._initialize_batch(batch)
            batch["cam_int"] = torch.as_tensor(intrinsics, dtype=torch.float32)[None].to(batch["img"])
            output = model.forward_step(batch, decoder_type="body")
            n = len(requests)
            final = [self._person(output["mhr"], i) for i in range(n)]
            told(1)
            clicks: list[list[int]] = [[] for _ in range(n)]
            limit = min(settings.max_clicks, self.max_clicks)
            if settings.mode == "all" and self.max_clicks > 0:
                # Every usable landmark, beyond the checkpoint's training limit
                # (upstream itself prompts four at once to refine the arms).
                clicks = [all_clicks(r.candidates, len(r.candidates.names)) for r in requests]
                if any(clicks):
                    output = self._prompt(model, batch, output, requests, clicks)
                    final = [self._person(output["mhr"], i) for i in range(n)]
            elif settings.mode == "worst":
                active = [not r.candidates.empty for r in requests]
                for k_pass in range(limit):
                    added = False
                    for i, r in enumerate(requests):
                        if not active[i]:
                            continue
                        k = next_click(r.candidates, final[i]["keypoints_2d"], set(clicks[i]),
                                       float(r.box[3] - r.box[1]), settings)
                        if k is None:
                            active[i] = False
                        else:
                            clicks[i].append(k)
                            added = True
                    if not added:
                        break
                    output = self._prompt(model, batch, output, requests, clicks)
                    # Only those still being corrected take the new estimate.
                    for i in range(n):
                        if active[i]:
                            final[i] = self._person(output["mhr"], i)
                    told(2 + k_pass)
            heights = self._rest_heights(model, final)
        return [BodyEstimate(vertices=f["vertices"], keypoints=f["keypoints"], keypoints_2d=f["keypoints_2d"],
                             rest_height_m=h, clicks=tuple(r.candidates.names[k] for k in c), params=f["params"],
                             translation=f["translation"])
                for f, h, r, c in zip(final, heights, requests, clicks)]

    def posable(self, estimates: list[BodyEstimate]):
        """The estimated bodies as a differentiable function of their pose
        (``hybrid.body.MhrBodies``), on the model's device."""
        from .hybrid.body import MhrBodies

        self.load()
        return MhrBodies(self._model.head_pose, estimates)

    def vertex_parts(self, like: dict[str, list[float]]):
        """Which body part each vertex of this model's meshes belongs to
        (``parts.VertexParts``), found once on the mean body in the rest
        pose, where the limbs are apart. ``like`` is any estimate's
        parameters (``BodyEstimate.params``): it gives their sizes."""
        if self._parts is None:
            import torch

            from .mhr import to_canonical
            from .parts import nearest_segments

            self.load()
            head = self._model.head_pose
            device = next(head.parameters()).device

            def zeros(size: int):
                return torch.zeros((1, size), device=device)

            with torch.no_grad():
                verts, keypoints = head.mhr_forward(
                    global_trans=zeros(3), global_rot=zeros(3), body_pose_params=zeros(len(like["body_pose"])),
                    hand_pose_params=zeros(len(like["hand"])), scale_params=zeros(len(like["scale"])),
                    shape_params=zeros(len(like["shape"])), expr_params=zeros(_EXPRESSION),
                    return_keypoints=True)
            self._parts = nearest_segments(verts[0].float().cpu().numpy(),
                                           to_canonical(keypoints[0, :70].float().cpu().numpy()))
        return self._parts

    @staticmethod
    def _person(mhr: dict, i: int) -> dict:
        def arr(key):
            return mhr[key][i].detach().float().cpu().numpy()

        t = arr("pred_cam_t")
        return {
            "vertices": arr("pred_vertices").astype(np.float64) + t,
            "keypoints": arr("pred_keypoints_3d").astype(np.float64) + t,
            "keypoints_2d": arr("pred_keypoints_2d").astype(np.float64),
            "translation": t.astype(np.float64),
            "params": {k: [round(float(v), 6) for v in arr(k).ravel()]
                       for k in ("global_rot", "body_pose", "shape", "scale", "hand")},
            "raw": {k: mhr[k][i:i + 1].detach() for k in ("shape", "scale", "body_pose", "hand", "face")},
        }

    @staticmethod
    def _prompt(model, batch, output, requests: list[BodyRequest], clicks: list[list[int]]):
        """Re-run the body decoder with each person's clicks so far (padded
        with the model's "no point" label, -2)."""
        import torch

        n, k_max = len(requests), max(len(c) for c in clicks)
        points = np.zeros((n, k_max, 2), np.float32)
        labels = np.full((n, k_max), -2.0, np.float32)
        for i, (r, c) in enumerate(zip(requests, clicks)):
            for j, k in enumerate(c):
                points[i, j] = r.candidates.points[k]
                labels[i, j] = r.candidates.mhr[k]
        device = batch["img"].device
        crop = model._full_to_crop(batch, torch.as_tensor(points, device=device))  # [-0.5, 0.5]
        outside = ((crop < -0.5) | (crop > 0.5)).any(dim=-1)
        crop = torch.clamp(crop + 0.5, 0.0, 1.0)
        label = torch.as_tensor(labels, device=device)
        label = torch.where(outside, torch.full_like(label, -2.0), label)
        prompt = torch.cat([crop, label[..., None]], dim=-1).to(batch["img"])
        output, _ = model.run_keypoint_prompt(batch, output, prompt)
        return output

    @staticmethod
    def _rest_heights(model, people: list[dict]) -> list[float]:
        """Each body's height standing in the rest pose (its shape and scale, no pose)."""
        import torch

        head = model.head_pose
        out = []
        for p in people:
            raw = p.pop("raw")
            zeros3 = torch.zeros((1, 3), device=raw["shape"].device, dtype=raw["shape"].dtype)
            verts = head.mhr_forward(global_trans=zeros3, global_rot=zeros3,
                                     body_pose_params=torch.zeros_like(raw["body_pose"]),
                                     hand_pose_params=torch.zeros_like(raw["hand"]), scale_params=raw["scale"],
                                     shape_params=raw["shape"], expr_params=torch.zeros_like(raw["face"]))
            if isinstance(verts, tuple):
                verts = verts[0]
            y = verts[0, :, 1].detach().float().cpu().numpy()
            out.append(float(y.max() - y.min()))
        return out
