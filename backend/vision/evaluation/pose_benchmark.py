"""Compare 2D pose models on people the size of broadcast players.

Two measurements, because no dataset has keypoints of broadcast footballers:

**COCO-WholeBody at broadcast size** (accuracy, with truth). The people of
COCO-WholeBody ``val`` whose feet are annotated, at least 200 px tall,
with at least 10 keypoints labelled, are shrunk until they are as tall as
broadcast players (the image resized with area averaging, then saved as a
JPEG at quality 80, as broadcast frames are compressed) and the model runs
on their annotated box. ``--scales`` are the heights in pixels: 60, 100 and
150 px are SoccerNet GSR's 10th, 50th and 90th percentile; 0 keeps the
original size. Each canonical landmark with a truth (COCO's 17 and the six
foot points) is scored by its distance from the truth over the person's
box height, at the original size:

- **PCK@5%** and **PCK@10%**: the share within 5% (10%) of the height, about
  9 (18) cm on a 1.8 m player;
- the median error;
- **confidence AUC**: how well the model's confidence separates landmarks
  within 10% from those beyond (0.5 is chance), since a reconstruction will
  weigh landmarks by it.

**SoccerNet GSR tracks** (behaviour on the real footage, without truth).
Every annotated person of the ground-position cache's clips (the annotated
boxes, so detection errors are not mixed in), every frame:

- **jitter**: each landmark's distance, over the box height, from a
  quadratic through the same track's landmark at the frames within ±4
  (itself left out). Real motion is the same for every model, so a lower
  jitter is a steadier model. Measured on every landmark, and again on
  seen landmarks only (``jitter_seen``: at or above the threshold, fitted
  to seen neighbours), since a guessed hidden foot is expected to wander;
- **left/right swaps**: a pair (shoulders, hips, knees, ankles) whose two
  points move less if exchanged than if not, by half, between consecutive
  frames, with the points at least 5% of the height apart;
- **coverage**: the share of landmarks the model counts as seen: at or
  above its confidence threshold, the one where 90% of COCO-WholeBody
  landmarks at 100 px are within 5% of the height (unlabelled, hidden or
  cut-off landmarks counting as wrong);
- **speed**: people per second, cropping and decoding included.

Predictions are cached (``data/reports/pose-cache``), so ``report`` can be
rerun. COCO-WholeBody is CC BY-NC 4.0 (research only) and stays local under
``data/``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from ..pose.estimators import MODELS, load_model
from ..pose.landmarks import COCO17 as COCO17_NAMES
from ..pose.landmarks import GROUPS, INDEX, LANDMARKS, to_landmarks

REPO_ROOT = Path(__file__).resolve().parents[3]
COCO_WB = REPO_ROOT / "data" / "samples" / "coco-wholebody"
CACHE = REPO_ROOT / "data" / "reports" / "pose-cache"
GSR = REPO_ROOT / "data" / "samples" / "soccernet-gsr"
SCALES = (60, 100, 150, 0)
JPEG_QUALITY = 80
#: GSR's foot names to the canonical ones, COCO-WholeBody's ``foot_kpts`` order.
FOOT_ORDER = ("left_big_toe", "left_small_toe", "left_heel", "right_big_toe", "right_small_toe", "right_heel")
SWAP_PAIRS = (("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"), ("left_knee", "right_knee"),
              ("left_ankle", "right_ankle"))


# --------------------------------------------------------------------- COCO

def coco_people(min_height: float = 200, min_keypoints: int = 10) -> tuple[list[dict], dict[int, str]]:
    data = json.loads((COCO_WB / "coco_wholebody_val_v1.0.json").read_text(encoding="utf-8"))
    names = {im["id"]: im["file_name"] for im in data["images"]}
    people = [a for a in data["annotations"] if not a["iscrowd"] and a["foot_valid"]
              and a["num_keypoints"] >= min_keypoints and a["bbox"][3] >= min_height]
    people.sort(key=lambda a: a["id"])
    return people, names


def coco_truth(people: list[dict]) -> np.ndarray:
    """``(P, len(LANDMARKS), 3)``: ``u, v, labelled`` (0 where no truth)."""
    out = np.zeros((len(people), len(LANDMARKS), 3))
    out[..., :2] = np.nan
    for p, a in enumerate(people):
        for names, flat in ((COCO17_NAMES, a["keypoints"]), (FOOT_ORDER, a["foot_kpts"])):
            for j, name in enumerate(names):
                u, v, vis = flat[3 * j:3 * j + 3]
                if vis > 0:
                    out[p, INDEX[name]] = (u, v, 1.0)
    return out


def _shrink(image: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 1:
        return image
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()


def run_coco(model_name: str, scales: tuple[int, ...] = SCALES, limit: int | None = None, flip: bool = False,
             cache: Path = CACHE) -> Path:
    people, names = coco_people()
    if limit:
        people = people[:limit]
    model = load_model(model_name, flip=flip)
    spec = model.spec
    out = np.zeros((len(people), len(scales), len(LANDMARKS), 3))
    seconds = 0.0
    images: dict[int, np.ndarray] = {}
    for p, a in enumerate(people):
        if a["image_id"] not in images:
            images = {a["image_id"]: cv2.imread(str(COCO_WB / "val2017" / names[a["image_id"]]))[..., ::-1].copy()}
        image = images[a["image_id"]]
        x, y, w, h = a["bbox"]
        for s, target in enumerate(scales):
            scale = target / h if target else 1.0
            small = _shrink(image, scale)
            box = np.array([[x, y, x + w, y + h]]) * (scale if scale < 1 else 1.0)
            pts, dt = model.timed(small, box)
            seconds += dt
            if scale < 1:
                pts[..., :2] /= scale
            out[p, s], sources = to_landmarks(pts, spec.keypoints)
        if p % 100 == 0:
            print(f"  {model_name}: {p}/{len(people)}", flush=True)
    path = cache / "coco" / f"{model_name}{'-flip' if flip else ''}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, pred=out, scales=np.array(scales), ids=np.array([a["id"] for a in people]),
                        seconds=seconds, sources=np.array(sources))
    return path


def _auc(score: np.ndarray, good: np.ndarray) -> float:
    if good.all() or not good.any():
        return float("nan")
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    n1 = good.sum()
    return float((ranks[good].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(score) - n1)))


def coco_scores(pred: np.ndarray, truth: np.ndarray, heights: np.ndarray) -> dict:
    """Scores of one scale's predictions ``(P, L, 3)``."""
    err = np.linalg.norm(pred[..., :2] - truth[..., :2], axis=-1) / heights[:, None]
    labelled = truth[..., 2] > 0
    per_landmark = {}
    for name, i in INDEX.items():
        m = labelled[:, i] & np.isfinite(err[:, i])
        if m.sum() < 20:
            continue
        e, c = err[m, i], pred[m, i, 2]
        per_landmark[name] = {"n": int(m.sum()), "pck5": float((e < 0.05).mean()), "pck10": float((e < 0.10).mean()),
                              "median": float(np.median(e)), "auc": _auc(c, e < 0.10)}
    groups = {}
    for group, names in GROUPS.items():
        idx = [INDEX[n] for n in names if n in per_landmark]
        if not idx:
            continue
        m = labelled[:, idx] & np.isfinite(err[:, idx])
        e, c = err[:, idx][m], pred[:, idx, 2][m]
        groups[group] = {"n": int(m.sum()), "pck5": float((e < 0.05).mean()), "pck10": float((e < 0.10).mean()),
                         "median": float(np.median(e)), "auc": _auc(c, e < 0.10)}
    idx = [INDEX[n] for n in per_landmark]
    m = labelled[:, idx] & np.isfinite(err[:, idx])
    e, c = err[:, idx][m], pred[:, idx, 2][m]
    return {"all": {"n": int(m.sum()), "pck5": float((e < 0.05).mean()), "pck10": float((e < 0.10).mean()),
                    "median": float(np.median(e)), "auc": _auc(c, e < 0.10)},
            "groups": groups, "landmarks": per_landmark}


def confidence_threshold(pred: np.ndarray, truth: np.ndarray, heights: np.ndarray, precision: float = 0.9,
                         within: float = 0.05) -> float:
    """The lowest confidence above which ``precision`` of the landmarks are
    within ``within`` of the height. Landmarks COCO-WholeBody leaves
    unlabelled (cut off by the frame, or hidden) count as wrong: a seen
    landmark must be both there and in the right place. Only landmarks the
    dataset can label (COCO's 17 and the feet) and the model predicts count."""
    scored = [INDEX[n] for n in (*COCO17_NAMES, *FOOT_ORDER) if np.isfinite(pred[:, INDEX[n], 0]).all()]
    err = np.linalg.norm(pred[:, scored, :2] - truth[:, scored, :2], axis=-1) / heights[:, None]
    good = (truth[:, scored, 2] > 0) & (np.nan_to_num(err, nan=np.inf) < within)
    c = pred[:, scored, 2].ravel()
    order = np.argsort(-c)
    cum = np.cumsum(good.ravel()[order]) / np.arange(1, len(order) + 1)
    ok = np.nonzero(cum >= precision)[0]
    return float(c[order][ok[-1]]) if len(ok) else float("inf")


# ---------------------------------------------------------------------- GSR

def _gsr_frames(split: str, clip: str) -> list[Path]:
    from .ground_position_cache import _labels

    folder = GSR / split / clip
    info, images, _, _ = _labels(folder)
    images = [im for im in images if im.get("is_labeled", True)]
    return [folder / info.get("im_dir", "img1") / im["file_name"] for im in images]


def run_gsr(model_name: str, split: str = "valid", clips: list[str] | None = None, flip: bool = False,
            cache: Path = CACHE) -> list[Path]:
    from .ground_position_cache import DEFAULT_CACHE, load_split

    model = load_model(model_name, flip=flip)
    written = []
    for clip in load_split(DEFAULT_CACHE, split, clips):
        path = cache / f"gsr-{split}" / clip["name"] / f"{model_name}{'-flip' if flip else ''}.npz"
        if path.exists():
            written.append(path)
            continue
        frames = _gsr_frames(split, clip["name"])
        first = int(clip.get("first_frame", 0))
        out = np.zeros((len(clip["frame"]), len(LANDMARKS), 3))
        seconds = 0.0
        for f in np.unique(clip["frame"]):
            rows = np.nonzero(clip["frame"] == f)[0]
            rgb = cv2.imread(str(frames[first + int(f)]))[..., ::-1].copy()
            pts, dt = model.timed(rgb, clip["box"][rows])
            seconds += dt
            out[rows], sources = to_landmarks(pts, model.spec.keypoints)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, landmarks=out.astype(np.float32), seconds=seconds, sources=np.array(sources))
        print(f"  {model_name} {clip['name']}: {len(out)} people, {len(out) / seconds:.0f}/s", flush=True)
        written.append(path)
    return written


def _loo_quadratic(t: np.ndarray, y: np.ndarray, half: int = 4) -> np.ndarray:
    """Each sample's distance from a quadratic through its neighbours
    within ``half`` frames (itself left out); NaN without 4 neighbours."""
    out = np.full(len(t), np.nan)
    for i in range(len(t)):
        m = (np.abs(t - t[i]) <= half) & (t != t[i]) & np.isfinite(y[:, 0])
        if m.sum() < 4 or not np.isfinite(y[i, 0]):
            continue
        tt = t[m] - t[i]
        A = np.stack([np.ones_like(tt), tt, tt * tt], 1)
        coef, *_ = np.linalg.lstsq(A, y[m], rcond=None)
        out[i] = np.linalg.norm(y[i] - coef[0])
    return out


def gsr_scores(clips: list[dict], landmarks: list[np.ndarray], threshold: float) -> dict:
    """Jitter, swaps and coverage of one model over the clips."""
    jitter = {g: [] for g in GROUPS}
    jitter_seen = {g: [] for g in GROUPS}
    jitter_crowd: list[float] = []
    swaps = trials = 0
    covered = {g: [0, 0] for g in GROUPS}
    for clip, lm in zip(clips, landmarks):
        boxes = clip["box"].astype(np.float64)
        heights = boxes[:, 3] - boxes[:, 1]
        crowded = _crowded(clip)
        for g, names in GROUPS.items():
            idx = [INDEX[n] for n in names]
            conf = lm[:, idx, 2]
            covered[g][0] += int((conf >= threshold).sum())
            covered[g][1] += conf.size
        for track in np.unique(clip["track"]):
            rows = np.nonzero(clip["track"] == track)[0]
            if len(rows) < 9:
                continue
            rows = rows[np.argsort(clip["frame"][rows])]
            t = clip["frame"][rows].astype(np.float64)
            h = heights[rows]
            for g, names in GROUPS.items():
                for n in names:
                    y = lm[rows, INDEX[n], :2].astype(np.float64)
                    if not np.isfinite(y).any():
                        continue
                    r = _loo_quadratic(t, y) / h
                    ok = np.isfinite(r)
                    jitter[g].extend(r[ok].tolist())
                    # Seen landmarks only, fitted to seen neighbours only.
                    seen = lm[rows, INDEX[n], 2] >= threshold
                    ys = np.where(seen[:, None], y, np.nan)
                    rs = _loo_quadratic(t, ys) / h
                    jitter_seen[g].extend(rs[np.isfinite(rs)].tolist())
                    if g in ("knees", "ankles"):
                        jitter_crowd.extend(r[ok & crowded[rows]].tolist())
            step = np.nonzero(np.diff(t) == 1)[0]
            for a, b in SWAP_PAIRS:
                L, R = lm[rows, INDEX[a], :2], lm[rows, INDEX[b], :2]
                same = np.linalg.norm(L[step + 1] - L[step], axis=1) + np.linalg.norm(R[step + 1] - R[step], axis=1)
                cross = np.linalg.norm(L[step + 1] - R[step], axis=1) + np.linalg.norm(R[step + 1] - L[step], axis=1)
                apart = np.linalg.norm(L[step] - R[step], axis=1) / h[step] >= 0.05
                ok = apart & np.isfinite(same) & np.isfinite(cross)
                trials += int(ok.sum())
                swaps += int((ok & (cross < 0.5 * same)).sum())
    out = {"jitter": {g: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "n": len(v)}
                      for g, v in jitter.items() if v},
           "jitter_seen": {g: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "n": len(v)}
                           for g, v in jitter_seen.items() if v},
           "jitter_crowded_legs": {"median": float(np.median(jitter_crowd)), "p90": float(np.percentile(jitter_crowd, 90)),
                                   "n": len(jitter_crowd)} if jitter_crowd else None,
           "swaps_per_1000": 1000 * swaps / max(trials, 1), "swap_trials": trials,
           "coverage": {g: c / n for g, (c, n) in covered.items() if n}}
    return out


def _crowded(clip: dict) -> np.ndarray:
    """People whose box overlaps another's by at least a fifth of its area."""
    out = np.zeros(len(clip["frame"]), bool)
    boxes = clip["box"].astype(np.float64)
    for f in np.unique(clip["frame"]):
        rows = np.nonzero(clip["frame"] == f)[0]
        b = boxes[rows]
        x0 = np.maximum(b[:, None, 0], b[None, :, 0])
        y0 = np.maximum(b[:, None, 1], b[None, :, 1])
        x1 = np.minimum(b[:, None, 2], b[None, :, 2])
        y1 = np.minimum(b[:, None, 3], b[None, :, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        np.fill_diagonal(inter, 0)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        out[rows] = (inter / area[:, None]).max(axis=1) >= 0.2
    return out


# ------------------------------------------------------------------- report

def report(models: list[str], split: str = "valid", clips: list[str] | None = None, cache: Path = CACHE) -> dict:
    from .ground_position_cache import DEFAULT_CACHE, load_split

    people, _ = coco_people()
    by_id = {a["id"]: a for a in people}
    result: dict = {"coco": {}, "gsr": {}}
    thresholds: dict[str, float] = {}
    for name in models:
        path = cache / "coco" / f"{name}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        chosen = [by_id[int(i)] for i in z["ids"]]
        truth = coco_truth(chosen)
        heights = np.array([a["bbox"][3] for a in chosen], np.float64)
        scales = [int(s) for s in z["scales"]]
        entry = {"seconds": float(z["seconds"]), "people": len(chosen),
                 "people_per_second": len(chosen) * len(scales) / float(z["seconds"]), "scales": {}}
        for s, target in enumerate(scales):
            entry["scales"][str(target or "original")] = coco_scores(z["pred"][:, s], truth, heights)
        s100 = scales.index(100) if 100 in scales else 0
        thresholds[name] = confidence_threshold(z["pred"][:, s100], truth, heights)
        entry["threshold"] = thresholds[name]
        result["coco"][name] = entry
    gsr_clips = load_split(DEFAULT_CACHE, split, clips)
    for name in models:
        paths = [cache / f"gsr-{split}" / c["name"] / f"{name}.npz" for c in gsr_clips]
        have = [(c, p) for c, p in zip(gsr_clips, paths) if p.exists()]
        if not have:
            continue
        lms, secs, n = [], 0.0, 0
        for c, p in have:
            z = np.load(p)
            lms.append(z["landmarks"])
            secs += float(z["seconds"])
            n += len(z["landmarks"])
        entry = gsr_scores([c for c, _ in have], lms, thresholds.get(name, 0.5))
        entry["clips"] = [c["name"] for c, _ in have]
        entry["people"] = n
        entry["people_per_second"] = n / secs
        result["gsr"][name] = entry
    return result


def print_report(result: dict) -> None:
    for name, entry in result["coco"].items():
        print(f"\n{name}  (COCO-WholeBody, {entry['people']} people, seen at {entry['threshold']:.2f})")
        for scale, s in entry["scales"].items():
            row = "  ".join(f"{g} {v['pck10']:.2f}/{v['pck5']:.2f}" for g, v in s["groups"].items())
            print(f"  {scale:>8}: all {s['all']['pck10']:.3f}/{s['all']['pck5']:.3f} auc {s['all']['auc']:.2f} | {row}")
    for name, entry in result["gsr"].items():
        jit = "  ".join(f"{g} {v['median']:.3f}" for g, v in entry["jitter"].items())
        cov = "  ".join(f"{g} {v:.2f}" for g, v in entry["coverage"].items())
        print(f"\n{name}  (GSR, {entry['people']} people, {entry['people_per_second']:.0f}/s)")
        print(f"  jitter median: {jit}")
        seen = "  ".join(f"{g} {v['median']:.3f}/{v['p90']:.3f}" for g, v in entry["jitter_seen"].items())
        print(f"  seen jitter median/p90: {seen}")
        if entry["jitter_crowded_legs"]:
            print(f"  crowded legs jitter median {entry['jitter_crowded_legs']['median']:.3f}")
        print(f"  swaps per 1000: {entry['swaps_per_1000']:.2f} ({entry['swap_trials']} trials)")
        print(f"  coverage: {cov}")


def draw_skeleton(image: np.ndarray, landmarks: np.ndarray, threshold: float, scale: float = 1.0,
                  offset: tuple[float, float] = (0.0, 0.0)) -> None:
    """Draw seen landmarks and the bones between them (left side orange,
    right side blue, middle white) on a BGR image, in place."""
    from ..pose.landmarks import BONES

    def at(i: int) -> tuple[int, int] | None:
        u, v, c = landmarks[i]
        if not np.isfinite(u) or c < threshold:
            return None
        return int(round((u - offset[0]) * scale)), int(round((v - offset[1]) * scale))

    def colour(name: str) -> tuple[int, int, int]:
        return (0, 140, 255) if name.startswith("left_") else (255, 160, 0) if name.startswith("right_") else (255, 255, 255)

    for a, b in BONES:
        pa, pb = at(INDEX[a]), at(INDEX[b])
        if pa and pb:
            cv2.line(image, pa, pb, colour(b if a in ("neck", "pelvis", "nose") else a), 1, cv2.LINE_AA)
    for name, i in INDEX.items():
        p = at(i)
        if p:
            cv2.circle(image, p, 2, colour(name), -1, cv2.LINE_AA)


def contact_sheet(models: list[str], split: str, clips: list[str] | None, people: int, out: Path,
                  seed: int = 0, crowded_only: bool = False, cache: Path = CACHE) -> Path:
    """The same randomly chosen GSR people under each model's landmarks:
    one row per person, one column per model, crops enlarged 4 times."""
    from .ground_position_cache import DEFAULT_CACHE, load_split

    rng = np.random.default_rng(seed)
    thresholds = {}
    for name in models:
        path = cache / "coco" / f"{name}.npz"
        thresholds[name] = 0.5
        if path.exists():
            all_people, _ = coco_people()
            by_id = {a["id"]: a for a in all_people}
            z = np.load(path)
            chosen = [by_id[int(i)] for i in z["ids"]]
            s100 = [int(v) for v in z["scales"]].index(100)
            thresholds[name] = confidence_threshold(z["pred"][:, s100], coco_truth(chosen),
                                                    np.array([a["bbox"][3] for a in chosen], np.float64))
    pool = []
    for clip in load_split(DEFAULT_CACHE, split, clips):
        lms = {m: np.load(cache / f"gsr-{split}" / clip["name"] / f"{m}.npz")["landmarks"] for m in models}
        rows = np.nonzero(_crowded(clip))[0] if crowded_only else np.arange(len(clip["frame"]))
        for r in rng.choice(rows, size=min(len(rows), max(1, people // 3)), replace=False):
            pool.append((clip, int(r), {m: lms[m][r] for m in models}))
    picked = [pool[i] for i in rng.choice(len(pool), size=min(people, len(pool)), replace=False)]
    scale, cell_w, cell_h = 4.0, 0, 0
    tiles = []
    for clip, r, lm in picked:
        frames = _gsr_frames(split, clip["name"])
        bgr = cv2.imread(str(frames[int(clip.get("first_frame", 0)) + int(clip["frame"][r])]))
        x0, y0, x1, y1 = clip["box"][r].astype(float)
        pad = 0.15 * (y1 - y0)
        x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(bgr.shape[1], x1 + pad), min(bgr.shape[0], y1 + pad)
        crop = bgr[int(y0):int(y1), int(x0):int(x1)]
        row = []
        for m in models:
            big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            draw_skeleton(big, lm[m], thresholds[m], scale, (int(x0), int(y0)))
            row.append(big)
        cell_w = max(cell_w, max(t.shape[1] for t in row))
        cell_h = max(cell_h, row[0].shape[0])
        tiles.append(row)
    header = 24
    sheet = np.zeros((header + len(tiles) * cell_h, len(models) * cell_w, 3), np.uint8)
    for j, m in enumerate(models):
        cv2.putText(sheet, m, (j * cell_w + 4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for i, row in enumerate(tiles):
        for j, t in enumerate(row):
            y = header + i * cell_h
            sheet[y:y + t.shape[0], j * cell_w:j * cell_w + t.shape[1]] = t
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)
    return out


def main(args) -> int:
    models = [m.strip() for m in args.models.split(",")] if args.models else list(MODELS)
    clips = args.clips.split(",") if args.clips else None
    if args.action in ("coco", "all"):
        scales = tuple(int(s) for s in args.scales.split(","))
        for m in models:
            start = time.perf_counter()
            print(f"coco: {m}", flush=True)
            print(f"  wrote {run_coco(m, scales, args.limit, args.flip)} in {time.perf_counter() - start:.0f}s")
    if args.action in ("gsr", "all"):
        for m in models:
            print(f"gsr: {m}", flush=True)
            run_gsr(m, args.split, clips, args.flip)
    if args.action == "sheet":
        out = contact_sheet(models, args.split, clips, args.people, Path(args.out), args.seed, args.crowded)
        print(f"wrote {out}")
        return 0
    result = report(models, args.split, clips)
    print_report(result)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("pose", help="Compare 2D pose models on broadcast-sized people (COCO-WholeBody, GSR tracks).")
    p.add_argument("action", choices=("coco", "gsr", "all", "report", "sheet"))
    p.add_argument("--models", help=f"Comma-separated, from: {', '.join(MODELS)} (default all).")
    p.add_argument("--scales", default=",".join(str(s) for s in SCALES), help="Heights in px; 0 = original.")
    p.add_argument("--limit", type=int, help="First N COCO people only (a quick check).")
    p.add_argument("--split", default="valid")
    p.add_argument("--clips", help="Comma-separated GSR clips (default: the whole cached split).")
    p.add_argument("--flip", action="store_true", help="Also run the mirrored crop and average (heatmap models).")
    p.add_argument("--report", help="Write the scores as JSON.")
    p.add_argument("--people", type=int, default=12, help="sheet: people shown.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--crowded", action="store_true", help="sheet: only people overlapped by another box.")
    p.add_argument("--out", default=str(CACHE / "sheet.png"), help="sheet: image written.")
    p.set_defaults(func=main)
