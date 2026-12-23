"""SoccerNet GSR people with their keypoints and each frame's camera, cached.

Ground positions are compared on the same inputs many times, so the slow
parts run once per frame (``build``) and are kept:

- every annotated person's box (the annotation, so that detection errors
  are not mixed in), track ID, class and team, and GSR's own pitch position
  of the box's bottom centre;
- the pose network's keypoints of each person (``ground_positions.pose``);
- the frame's reference camera, fitted to the frame's annotated pitch
  lines and goal frames (``camera_ceiling``), started from the homography
  GSR's box positions imply;
- with ``mask_step``, every ``mask_step``-th frame is also run through the
  segmentation detector and each annotated person matched to a mask
  (IoU at least 0.5); the mask's contact point (``contact.mask_contact``)
  is kept for a few band heights.

Each clip becomes ``<cache>/<split>/<clip>.npz``; a clip already there is
skipped.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ..detection.classes import DETECTION_CLASSES
from .soccernet_gsr import DEFAULT_GSR, GsrSplit

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE = REPO_ROOT / "data" / "reports" / "ground-positions-cache"
MASK_BANDS = (0.02, 0.04, 0.08)
TEAMS = {"left": 0, "right": 1}
ROLES = {"player": "player", "goalkeeper": "goalkeeper", "referee": "referee", "other": "other_person"}


def _labels(folder: Path) -> tuple[dict, list[dict], dict[str, dict], dict[str, list[dict]]]:
    labels = json.loads((folder / "Labels-GameState.json").read_text(encoding="utf-8"))
    pitch = {a["image_id"]: a.get("lines", {}) for a in labels["annotations"] if a.get("supercategory") == "pitch"}
    people: dict[str, list[dict]] = {}
    for a in labels["annotations"]:
        role = (a.get("attributes") or {}).get("role")
        if a.get("supercategory") != "object" or role not in ROLES or "bbox_image" not in a:
            continue
        if a["bbox_image"]["w"] <= 0 or a["bbox_image"]["h"] <= 0:
            continue
        people.setdefault(a["image_id"], []).append(a)
    return labels.get("info", {}), labels["images"], pitch, people


def reference_camera(job: tuple) -> np.ndarray:
    """``[ok, focal, R (9), C (3), k, length, width]`` of one frame's camera
    fitted to its annotations (``ok`` 0 when none fits)."""
    lines, people, width, height = job
    from ..calibration.semantic_markings.labels import from_soccernet
    from .camera_ceiling import annotation_camera

    out = np.zeros(17)
    poly = {k: np.array([[p["x"] * width, p["y"] * height] for p in v]) for k, v in lines.items()}
    src, dst = [], []
    for a in people:
        b, bp = a["bbox_image"], a.get("bbox_pitch")
        if not bp:
            continue
        for u, key in ((b["x"], "left"), (b["x"] + b["w"], "right"), (b["x"] + b["w"] / 2, "middle")):
            src.append((bp[f"x_bottom_{key}"] + 52.5, bp[f"y_bottom_{key}"] + 34.0))
            dst.append((u, b["y"] + b["h"]))
    start = None
    if len(src) >= 6:
        start, _ = cv2.findHomography(np.array(src), np.array(dst), 0)
    try:
        cam, dims = annotation_camera(from_soccernet(poly, width, height), width, height, start=start)
    except Exception:  # noqa: BLE001 - a frame without a camera is just skipped
        return out
    if cam is None:
        return out
    out[0], out[1] = 1, cam.focal_px
    out[2:11] = cam.rotation.ravel()
    out[11:14] = cam.centre
    out[14], out[15], out[16] = cam.lens_k, dims.length, dims.width
    return out


def camera_from_row(row: np.ndarray, width: int = 1920, height: int = 1080):
    from ..calibration.camera_model.camera import Camera

    if not row[0]:
        return None
    return Camera(float(row[1]), row[2:11].reshape(3, 3), row[11:14].copy(), width, height, float(row[14]))


def smooth_cameras(rows: np.ndarray, width: int = 1920, height: int = 1080, half: int = 6) -> list:
    """The clip's per-frame reference cameras made consistent over time.

    Each frame's camera is fitted alone, and annotation clicks of a few
    pixels make it jitter (people's ground positions through them move by
    0.2 m RMS from frame to frame). A broadcast camera stays put and turns
    and zooms smoothly, so: the centre is fixed at the median of the
    frames' centres, each frame's rotation and focal length are refitted
    with it to reproduce that frame's own view of the pitch, and those are
    smoothed with a robust local quadratic over ``half`` frames either
    side. Frames with no camera within ``half`` frames get ``None``."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    from ..calibration.camera_model.camera import Camera

    cams = [camera_from_row(r, width, height) for r in rows]
    ok = [i for i, c in enumerate(cams) if c is not None]
    if not ok:
        return [None] * len(rows)
    centre = np.median([cams[i].centre for i in ok], axis=0)
    lens = float(np.median([cams[i].lens_k for i in ok]))
    r0 = cams[ok[len(ok) // 2]].rotation
    gx, gz = np.meshgrid(np.arange(0.0, 105.1, 5.0), np.arange(0.0, 68.1, 4.0))
    grid = np.column_stack([gx.ravel(), np.zeros(gx.size), gz.ravel()])
    params = np.full((len(rows), 4), np.nan)
    for i in ok:
        cam = cams[i]
        image, front = cam.project(grid)
        seen = front & np.isfinite(image).all(axis=1) & (image[:, 0] >= 0) & (image[:, 0] <= width)             & (image[:, 1] >= 0) & (image[:, 1] <= height)
        if seen.sum() < 6:
            continue
        target, world = image[seen], grid[seen]

        def residual(x, world=world, target=target):
            rot = Rotation.from_rotvec(x[:3]).as_matrix() @ r0
            c = Camera(float(np.exp(x[3])), rot, centre, width, height, lens)
            # A point that falls behind the moved camera counts as far off.
            return np.nan_to_num((c.project(world)[0] - target).ravel(), nan=1e3, posinf=1e3, neginf=-1e3)

        start = np.concatenate([Rotation.from_matrix(cam.rotation @ r0.T).as_rotvec(), [np.log(cam.focal_px)]])
        fit = least_squares(residual, start, method="lm")
        params[i] = fit.x
    out = []
    frames = np.arange(len(rows))
    have = np.isfinite(params).all(axis=1)
    for t in frames:
        near = have & (np.abs(frames - t) <= half)
        if near.sum() < 3:
            out.append(None)
            continue
        dt = (frames[near] - t).astype(np.float64)
        y = params[near]
        a = np.column_stack([np.ones(len(dt)), dt, dt ** 2]) if near.sum() >= 5 else np.ones((len(dt), 1))
        weight = np.ones(len(dt))
        for _ in range(3):
            coef, *_ = np.linalg.lstsq(a * weight[:, None], y * weight[:, None], rcond=None)
            res = np.linalg.norm((y - a @ coef) / np.array([1e-3, 1e-3, 1e-3, 1e-2]), axis=1)
            scale = max(np.median(res) * 1.4826, 1e-6)
            weight = np.where(res <= 3 * scale, 1.0, 0.0)
            if weight.sum() < a.shape[1]:
                weight[:] = 1.0
                break
        x = coef[0]
        rot = Rotation.from_rotvec(x[:3]).as_matrix() @ r0
        out.append(Camera(float(np.exp(x[3])), rot, centre.copy(), width, height, lens))
    return out


def _mask_points(detector, rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    from scipy.optimize import linear_sum_assignment

    from ..detection import PERSON_CLASSES, decode_mask
    from ..ground_positions.contact import ContactSettings, mask_contact
    from ..tracking.matching import iou

    out = np.full((len(boxes), len(MASK_BANDS), 2), np.nan)
    people = [d for d in detector.detect(rgb).detections if d.class_name in PERSON_CLASSES and d.mask is not None]
    if not people or not len(boxes):
        return out
    overlap = iou(boxes, np.array([d.box.as_list() for d in people]))
    for r, c in zip(*linear_sum_assignment(-overlap)):
        if overlap[r, c] < 0.5:
            continue
        mask = decode_mask(people[c].mask)
        for j, band in enumerate(MASK_BANDS):
            p = mask_contact(mask, boxes[r], ContactSettings(mask_band=band))
            if p is not None:
                out[r, j] = p
    return out


def action_frame(info: dict) -> int:
    """The clip frame of its annotated action (``action_position`` is in
    milliseconds of the match half, as is ``clip_start``)."""
    ms = float(info.get("action_position", 0)) - float(info.get("clip_start", 0))
    return max(0, int(round(ms / 1000 * float(info.get("frame_rate", 25)))))


def build_clip(folder: Path, frames: int | None, estimator, pool: ProcessPoolExecutor, detector=None,
               mask_step: int = 0, around_action: bool = False) -> dict:
    info, images, pitch, people = _labels(folder)
    images = [im for im in images if im.get("is_labeled", True)]
    first = 0
    if around_action and frames:
        first = min(max(0, action_frame(info) - frames // 2), max(0, len(images) - frames))
    images = images[first:first + frames if frames else None]
    width, height = int(images[0]["width"]), int(images[0]["height"])
    jobs = [(pitch.get(im["image_id"], {}), people.get(im["image_id"], []), width, height) for im in images]
    cameras = pool.map(reference_camera, jobs, chunksize=8)
    rows: dict[str, list] = {k: [] for k in ("frame", "box", "track", "cls", "team", "gsr", "pose", "mask")}
    im_dir = info.get("im_dir", "img1")
    for position, im in enumerate(images):
        found = people.get(im["image_id"], [])
        boxes = np.array([[a["bbox_image"]["x"], a["bbox_image"]["y"], a["bbox_image"]["x"] + a["bbox_image"]["w"],
                           a["bbox_image"]["y"] + a["bbox_image"]["h"]] for a in found], np.float64).reshape(-1, 4)
        rgb = cv2.cvtColor(cv2.imread(str(folder / im_dir / im["file_name"])), cv2.COLOR_BGR2RGB)
        poses = estimator.estimate(rgb, boxes)
        masks = np.full((len(boxes), len(MASK_BANDS), 2), np.nan)
        if detector is not None and mask_step and position % mask_step == 0:
            masks = _mask_points(detector, rgb, boxes)
        for a, box, pose, mask in zip(found, boxes, poses, masks):
            attrs = a.get("attributes") or {}
            bp = a.get("bbox_pitch") or {}
            rows["frame"].append(position)
            rows["box"].append(box)
            rows["track"].append(int(a.get("track_id", -1)))
            rows["cls"].append(DETECTION_CLASSES.index(ROLES[attrs["role"]]))
            rows["team"].append(TEAMS.get(attrs.get("team") or "", -1))
            rows["gsr"].append((bp.get("x_bottom_middle", np.nan), bp.get("y_bottom_middle", np.nan)))
            rows["pose"].append(pose)
            rows["mask"].append(mask)
    return {
        "name": folder.name, "match": str(info.get("game_id", folder.name)), "fps": float(info.get("frame_rate", 25)),
        "width": width, "height": height, "first_frame": first,
        "cameras": np.array(list(cameras)),
        "frame": np.array(rows["frame"], np.int32), "box": np.array(rows["box"], np.float32).reshape(-1, 4),
        "track": np.array(rows["track"], np.int32), "cls": np.array(rows["cls"], np.int8),
        "team": np.array(rows["team"], np.int8), "gsr": np.array(rows["gsr"], np.float64).reshape(-1, 2),
        "pose": np.array(rows["pose"], np.float32).reshape(len(rows["pose"]), -1, 3),
        "mask": np.array(rows["mask"], np.float32).reshape(-1, len(MASK_BANDS), 2),
    }


def network_path(cache: Path, network: str, split: str, clip: str) -> Path:
    """Another pose network's keypoints for a cached clip's people."""
    return cache.with_name(f"{cache.name}-{network}") / split / f"{clip}.npz"


def build_network(network: str, split: str, clips: list[str] | None = None, cache: Path = DEFAULT_CACHE,
                  data: Path = DEFAULT_GSR) -> None:
    """Run another pose network on the people of the cached clips: the same
    frames and boxes, so only the network differs. A clip already there is
    skipped."""
    from ..ground_positions.networks import pose_network

    estimator = None
    folders = {f.name: f for f in GsrSplit(data, split).sequences()}
    for clip in load_split(cache, split, clips):
        path = network_path(cache, network, split, clip["name"])
        if path.exists():
            continue
        estimator = estimator or pose_network(network).factory()
        start = time.perf_counter()
        folder = folders[clip["name"]]
        info, images, _, _ = _labels(folder)
        images = [im for im in images if im.get("is_labeled", True)][clip["first_frame"]:]
        pose = np.zeros((len(clip["frame"]), clip["pose"].shape[1], 3), np.float32)
        for f in np.unique(clip["frame"]):
            image = cv2.imread(str(folder / info.get("im_dir", "img1") / images[f]["file_name"]))
            rows = np.flatnonzero(clip["frame"] == f)
            pose[rows] = estimator.estimate(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), clip["box"][rows])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, pose=pose)
        print(f"  {clip['name']}: {len(pose)} people, {time.perf_counter() - start:.0f} s", file=sys.stderr, flush=True)


def use_network(clips: list[dict], network: str, split: str, cache: Path = DEFAULT_CACHE) -> list[dict]:
    """The clips with ``network``'s keypoints in place of SynthPose's; those
    it was not run on are left out."""
    out = []
    for clip in clips:
        path = network_path(cache, network, split, clip["name"])
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                out.append({**clip, "pose": z["pose"]})
    return out


def load_split(cache: Path, split: str, clips: list[str] | None = None) -> list[dict]:
    paths = sorted((cache / split).glob("*.npz"))
    if clips is not None:
        paths = [p for p in paths if p.stem in clips]
    out = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        for k in ("name", "match"):
            d[k] = str(d[k])
        for k in ("fps", "width", "height", "first_frame"):
            if k in d:
                d[k] = d[k].item()
        d.setdefault("first_frame", 0)
        out.append(d)
    return out


def build(split: str, clips: list[str] | None, frames: int | None, cache: Path = DEFAULT_CACHE,
          data: Path = DEFAULT_GSR, mask_step: int = 0, workers: int = 6, flip: bool = False,
          around_action: bool = False, folder_name: str | None = None) -> None:
    """``around_action``: the ``frames`` centred on each clip's annotated
    action instead of its first ones, saved under ``folder_name`` (default
    the split) so as not to mix with the others."""
    from ..ground_positions.pose import PoseEstimator, PoseSettings

    estimator = PoseEstimator(PoseSettings(flip=flip))
    detector = None
    if mask_step:
        from ..detection import RFDetrDetector, default_settings

        detector = RFDetrDetector(default_settings())
    folders = GsrSplit(data, split).sequences()
    if clips is not None:
        folders = [f for f in folders if f.name in clips]
    out_dir = cache / (folder_name or split)
    out_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, folder in enumerate(folders):
            path = out_dir / f"{folder.name}.npz"
            if path.exists():
                continue
            start = time.perf_counter()
            clip = build_clip(folder, frames, estimator, pool, detector, mask_step, around_action)
            np.savez_compressed(path, **clip)
            print(f"  {n + 1}/{len(folders)} {folder.name}: {len(clip['frame'])} people, "
                  f"{int(clip['cameras'][:, 0].sum())}/{len(clip['cameras'])} cameras, "
                  f"{time.perf_counter() - start:.0f} s", file=sys.stderr, flush=True)
