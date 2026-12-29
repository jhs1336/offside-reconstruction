"""How well each way of finding a person's ground position works, on GSR.

There is no ground truth for where a broadcast player's feet are: GSR's
own pitch positions are the bottom centre of the annotated box through the
annotated camera, the very estimate keypoints are meant to improve on. So
three things are measured instead, on the annotated people and tracks of
GSR clips, each frame through its reference camera (fitted to the frame's
annotated lines, ``ground_position_cache``):

1. **Frame noise.** A person's ground position moves smoothly; what an
   estimate adds frame to frame is error. Along each annotated track, each
   frame's estimate is compared with a local quadratic fitted to the frames
   within ``half_s`` either side, the frame itself left out; the residual's
   RMS is the noise (``noise``). Every estimate meets the same reference
   cameras, so their own jitter is common to all.
2. **Fallback error.** Where both feet are seen, the feet give the
   position. Hiding them shows how far each fallback lands from it: one foot
   only, the mask, the hips, the box, and the track filled across a gap of
   ``g`` frames (``fallbacks``). This also gives each method's error model
   (``contact.MethodError``), fitted as a part proportional to the person's
   height in pixels and a part in metres, and checks the fitted sigmas
   (share of errors inside the one-sigma ellipse, 39% expected in 2D).
3. **Lifted feet and jumps.** The distribution of the lower foot's height
   over the ground path (``heights``) is the noise floor the airborne rule
   must clear; the jumps found are listed for checking by eye.

Settings are chosen on ``valid`` and the chosen ones scored once on
``test``.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..detection.classes import DETECTION_CLASSES
from ..ground_positions.contact import ContactSettings, MethodError, candidates, combine_feet, covariance
from ..ground_positions.flights import covered, over_someone
from ..ground_positions.networks import NETWORKS
from ..ground_positions.projection import GroundProjector
from ..ground_positions.skeleton import INDEX
from ..ground_positions.temporal import TemporalSettings
from ..ground_positions.track import TrackInput, locate_track
from .ground_position_cache import DEFAULT_CACHE, REPO_ROOT, MASK_BANDS, camera_from_row, load_split, smooth_cameras

PEOPLE = {DETECTION_CLASSES.index(c) for c in ("player", "goalkeeper", "referee")}
#: Frames whose reference camera jumps by more than this (m) against GSR's
#: positions, relative to the frames around them, are left out.
CAMERA_JUMP_M = 0.15


def _stats(values) -> dict:
    v = np.asarray([x for x in values if np.isfinite(x)], np.float64)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "rms": float(np.sqrt(np.mean(v ** 2))), "median": float(np.median(v)),
            "p90": float(np.percentile(v, 90)), "mean": float(v.mean())}


def projectors(clip: dict, smooth: bool = True) -> list[GroundProjector | None]:
    """Each frame's reference camera, made consistent over the clip
    (``smooth_cameras``) unless ``smooth`` is false. Cached on the clip."""
    key = "_projectors" if smooth else "_projectors_raw"
    if key not in clip:
        if smooth:
            cams = smooth_cameras(clip["cameras"], clip["width"], clip["height"])
        else:
            cams = [camera_from_row(r, clip["width"], clip["height"]) for r in clip["cameras"]]
        proj = [None if c is None else GroundProjector.of_camera(c) for c in cams]
        # A frame's reference camera is trusted when the people's offset
        # from GSR's own positions (an independent calibration, smoothed
        # along each track) is close to that offset in the frames around
        # it: the two calibrations may differ by a steady half metre (pitch
        # size), but a jump in one frame is a camera that went wrong there.
        offset = np.full((len(proj), 2), np.nan)
        for f in range(len(proj)):
            rows = np.flatnonzero((clip["frame"] == f) & np.isfinite(clip["gsr"]).all(axis=1))
            if proj[f] is None or rows.size < 3:
                continue
            box = clip["box"][rows].astype(np.float64)
            ours = proj[f].to_pitch(np.column_stack([(box[:, 0] + box[:, 2]) / 2, box[:, 3]]))
            length, width = clip["cameras"][f, 15] or 105.0, clip["cameras"][f, 16] or 68.0
            offset[f] = np.nanmedian(ours - clip["gsr"][rows] - [length / 2, width / 2], axis=0)
        for f in range(len(proj)):
            near = offset[max(0, f - 12):f + 13]
            near = near[np.isfinite(near).all(axis=1)]
            if not np.isfinite(offset[f]).all() or len(near) < 5                     or np.linalg.norm(offset[f] - np.median(near, axis=0)) > CAMERA_JUMP_M:
                proj[f] = None
        clip[key] = proj
    return clip[key]


def _people(clip: dict) -> np.ndarray:
    return np.flatnonzero(np.isin(clip["cls"], list(PEOPLE)))


def attach_detections(clips: list[dict], cache: Path) -> None:
    """Give each annotated person the detector's box for them, from the
    player-tracking cache (``tracking_cache``; held-out clips only): the
    most overlapping person detection scoring at least 0.5, at IoU 0.5 or
    more. ``clip["det_box"]`` is ``nan`` where there is none."""
    from ..detection.classes import PERSON_CLASSES
    from ..tracking.matching import iou
    from .tracking_cache import load_split as load_tracking

    person = [DETECTION_CLASSES.index(c) for c in PERSON_CLASSES]
    found = {c.name: c for c in load_tracking(cache, clips[0].get("split", "valid"), [c["name"] for c in clips])}
    for clip in clips:
        clip["det_box"] = np.full((len(clip["frame"]), 4), np.nan)
        t = found.get(clip["name"])
        if t is None:
            continue
        for f in np.unique(clip["frame"]):
            rows = np.flatnonzero(clip["frame"] == f)
            keep = (t.det_frame == f) & np.isin(t.det_class, person) & (t.det_confidence >= 0.5)
            if not keep.any():
                continue
            boxes = t.det_box[keep].astype(np.float64)
            overlap = iou(clip["box"][rows].astype(np.float64), boxes)
            best = overlap.argmax(axis=1)
            ok = overlap[np.arange(len(rows)), best] >= 0.5
            clip["det_box"][rows[ok]] = boxes[best[ok]]


# --- 1. frame noise ----------------------------------------------------------------


def loo_residuals(times: np.ndarray, points: np.ndarray, half_s: float = 0.5, min_points: int = 8) -> np.ndarray:
    """Distance of each point from a quadratic fitted to its neighbours
    within ``half_s`` (itself left out); ``nan`` without enough of them."""
    out = np.full(len(times), np.nan)
    ok = np.isfinite(points).all(axis=1)
    for i in np.flatnonzero(ok):
        near = ok & (np.abs(times - times[i]) <= half_s)
        near[i] = False
        if near.sum() < min_points:
            continue
        dt = times[near] - times[i]
        if dt.min() > -half_s / 2 or dt.max() < half_s / 2:
            continue  # both sides needed
        a = np.column_stack([np.ones(near.sum()), dt, dt ** 2])
        coef, *_ = np.linalg.lstsq(a, points[near], rcond=None)
        out[i] = float(np.linalg.norm(points[i] - coef[0]))
    return out


def noise(clips: list[dict], variants: dict[str, ContactSettings], half_s: float = 0.5) -> dict:
    """RMS frame noise (m) of each per-frame estimate, on people for whom
    every compared estimate exists in the frame (so all see the same frames)."""
    rows: dict[str, list[float]] = {}
    own: dict[str, list[float]] = {}
    coverage: dict[str, list[int]] = {}
    for clip in clips:
        proj = projectors(clip)
        fps = clip["fps"]
        people = _people(clip)
        by_track: dict[int, list[int]] = {}
        for i in people:
            by_track.setdefault(int(clip["track"][i]), []).append(int(i))
        for track, idx in by_track.items():
            idx = sorted(idx, key=lambda i: clip["frame"][i])
            times = clip["frame"][idx] / fps
            estimates: dict[str, np.ndarray] = {}
            for name, settings in variants.items():
                pts = np.full((len(idx), 2), np.nan)
                for k, i in enumerate(idx):
                    p = proj[clip["frame"][i]]
                    if p is None:
                        continue
                    c = candidates(clip["pose"][i].astype(np.float64), clip["box"][i].astype(np.float64), p, None,
                                   settings)
                    if c.feet_point is not None and len(c.feet) == 2:
                        pts[k] = c.feet_point
                estimates[name] = pts
                coverage.setdefault(name, []).extend(np.isfinite(pts).all(axis=1).astype(int).tolist())
            box = np.full((len(idx), 2), np.nan)
            gsr = np.full((len(idx), 2), np.nan)
            for k, i in enumerate(idx):
                p = proj[clip["frame"][i]]
                if p is not None:
                    b = clip["box"][i].astype(np.float64)
                    box[k] = p.to_pitch(np.array([(b[0] + b[2]) / 2, b[3]]))[0]
                gsr[k] = clip["gsr"][i]
            estimates["box"] = box
            estimates["gsr_box"] = gsr
            if "det_box" in clip and np.isfinite(clip["det_box"][idx]).all(axis=1).any():
                det = np.full((len(idx), 2), np.nan)
                for k, i in enumerate(idx):
                    p = proj[clip["frame"][i]]
                    b = clip["det_box"][i]
                    if p is not None and np.isfinite(b).all():
                        det[k] = p.to_pitch(np.array([(b[0] + b[2]) / 2, b[3]]))[0]
                estimates["detector_box"] = det
            common = np.ones(len(idx), bool)
            for v in estimates.values():
                common &= np.isfinite(v).all(axis=1)
            for name, v in estimates.items():
                r = loo_residuals(times, np.where(common[:, None], v, np.nan), half_s)
                rows.setdefault(name, []).extend(r[np.isfinite(r)].tolist())
                if name in variants:
                    # Each variant on every frame it covers, for choosing its settings.
                    r = loo_residuals(times, v, half_s)
                    own.setdefault(name, []).extend(r[np.isfinite(r)].tolist())
    out = {name: _stats(v) for name, v in rows.items()}
    for name, v in own.items():
        out[name]["own_frames"] = _stats(v)
    for name, c in coverage.items():
        out[name]["both_feet_share"] = float(np.mean(c)) if c else 0.0
    return {k: {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()} for k, v in out.items()}


# --- 2. fallbacks --------------------------------------------------------------------


def _fit_error(errors: np.ndarray, box_h: np.ndarray, jj: np.ndarray) -> MethodError:
    """``relative`` and ``metres`` of ``E|e|^2 = rel^2 h^2 tr(JJ^T) + 2 m^2``,
    by non-negative least squares on the squared errors."""
    from scipy.optimize import nnls

    a = np.column_stack([box_h ** 2 * jj, np.full(len(errors), 2.0)])
    coef, _ = nnls(a, errors ** 2)
    return MethodError(relative=float(np.sqrt(coef[0])), metres=float(np.sqrt(coef[1])))


def fallbacks(clips: list[dict], settings: ContactSettings, gaps=(1, 3, 5, 10, 15, 25), band: int | None = None
              ) -> dict:
    """Errors of each fallback against the two-feet position (see the module
    doc), the fitted error models, and the radial bias (positive: away from
    the camera)."""
    if band is None:  # the mask band the settings use
        band = MASK_BANDS.index(settings.mask_band) if settings.mask_band in MASK_BANDS else 1
    per: dict[str, dict[str, list]] = {}

    def add(name, err, h, jj, radial, cov=None):
        d = per.setdefault(name, {"err": [], "h": [], "jj": [], "radial": [], "cov": []})
        d["err"].append(err)
        d["h"].append(h)
        d["jj"].append(jj)
        d["radial"].append(radial)
        d["cov"].append(cov)

    gap_rows: dict[int, list[float]] = {g: [] for g in gaps}
    hip_heights: list[float] = []
    box_gap: list[tuple[float, float]] = []
    for clip in clips:
        proj = projectors(clip)
        fps = clip["fps"]
        refs: dict[int, list[tuple[float, np.ndarray]]] = {}
        for i in _people(clip):
            p = proj[clip["frame"][i]]
            if p is None:
                continue
            box = clip["box"][i].astype(np.float64)
            mask_uv = clip["mask"][i, band].astype(np.float64)
            c = candidates(clip["pose"][i].astype(np.float64), box, p, None, settings,
                           mask_uv if np.isfinite(mask_uv).all() else None)
            if c.feet_point is None or len(c.feet) != 2:
                continue
            ref = c.feet_point
            refs.setdefault(int(clip["track"][i]), []).append((clip["frame"][i] / fps, ref))
            image = p.to_image(ref)[0]
            box_gap.append((float(box[3] - image[1]), float((box[3] - image[1]) / (box[3] - box[1]))))
            j = p.jacobian(image)[0]
            jj = float(np.trace(j @ j.T))
            h = float(box[3] - box[1])
            away = ref - p.camera_ground()
            away /= np.linalg.norm(away)
            pose = clip["pose"][i]
            hips = pose[[INDEX["L_Hip"], INDEX["R_Hip"]]]
            if (hips[:, 2] >= settings.visible).all():
                hip_heights.append(float(p.height_above(hips[:, :2].mean(axis=0), ref)[0]))
            for name, est in (("box", c.box), ("hips", c.hips), ("mask", c.mask),
                              ("feet_one_left", c.feet[0].pitch), ("feet_one_right", c.feet[1].pitch),
                              ("feet_nearer", combine_feet(c.feet, p, "nearer"))):
                if est is None:
                    continue
                e = est - ref
                key = "feet_one" if name.startswith("feet_one") else name
                err = settings.errors.get(key)
                add(key, e, h, jj, float(e @ away),
                    covariance(p, image, h, err) if err is not None else None)
        for track, rows in refs.items():
            rows.sort(key=lambda r: r[0])
            t = np.array([r[0] for r in rows])
            pts = np.array([r[1] for r in rows])
            for g in gaps:
                # Hide g consecutive frames and interpolate the middle one.
                for s in range(1, len(t) - g, max(1, g)):
                    a, b = s - 1, s + g
                    if b >= len(t) or abs((t[b] - t[a]) - (g + 1) / fps) > 1e-6:
                        continue
                    mid = s + g // 2
                    w = (t[mid] - t[a]) / (t[b] - t[a])
                    gap_rows[g].append(float(np.linalg.norm((1 - w) * pts[a] + w * pts[b] - pts[mid])))
    out: dict = {}
    for name, d in per.items():
        err = np.array(d["err"])
        dist = np.linalg.norm(err, axis=1)
        fitted = _fit_error(dist, np.array(d["h"]), np.array(d["jj"]))
        row = {"error_m": _stats(dist), "radial_bias_m": float(np.mean(d["radial"])),
               "radial_median_m": float(np.median(d["radial"])),
               "fitted": {"relative": fitted.relative, "metres": fitted.metres}}
        covs = [c for c in d["cov"] if c is not None]
        if len(covs) == len(err):
            inv = np.linalg.inv(np.array(covs))
            m = np.einsum("ni,nij,nj->n", err, inv, err)
            row["inside_one_sigma_current"] = float(np.mean(m <= 1.0))
            row["mahalanobis"] = m
        out[name] = row
    out["gaps"] = {str(g): _stats(v) for g, v in gap_rows.items()}
    if box_gap:
        gap = np.array(box_gap)
        # How far the box's bottom edge is below where the feet meet the pitch.
        out["box_below_feet"] = {"px": {q: float(np.percentile(gap[:, 0], q)) for q in (10, 25, 50, 75, 90)},
                                 "share_of_height": {q: float(np.percentile(gap[:, 1], q)) for q in (10, 50, 90)}}
    if hip_heights:
        out["hip_height_m"] = {q: float(np.percentile(hip_heights, q)) for q in (5, 25, 50, 75, 95)}
    return out


#: Share of 2D Gaussian errors inside their one-sigma ellipse.
INSIDE_ONE_SIGMA = 1 - np.exp(-0.5)


def calibrated(clips: list[dict], settings: ContactSettings, fits: dict) -> dict:
    """The fitted error models, each scaled so that 39% of its errors fall
    inside their one-sigma ellipse (as for a Gaussian); the squared-error
    fit alone is pulled up by the long tail. Returns the scaled models and
    the share inside each before and after."""
    errors = dict(settings.errors)
    for name, row in fits.items():
        if name in errors and "fitted" in row:
            errors[name] = MethodError(**row["fitted"])
    out = {}
    for scale_round in range(1):
        again = fallbacks(clips, replace(settings, errors=errors), gaps=())
        for name, row in again.items():
            if not isinstance(row, dict) or "mahalanobis" not in row or name not in errors:
                continue
            m = np.asarray(row["mahalanobis"])
            factor = float(np.sqrt(np.quantile(m, INSIDE_ONE_SIGMA)))
            out[name] = {"before": row["inside_one_sigma_current"], "scale": factor}
            e = errors[name]
            errors[name] = MethodError(relative=e.relative * factor, metres=e.metres * factor)
    final = fallbacks(clips, replace(settings, errors=errors), gaps=())
    for name in out:
        out[name]["after"] = final[name]["inside_one_sigma_current"]
        out[name]["model"] = {"relative": errors[name].relative, "metres": errors[name].metres}
    return out


# --- 3. heights and jumps ----------------------------------------------------------------


def track_inputs(clip: dict, band: int | None = 1) -> list[TrackInput]:
    proj = projectors(clip)
    out = []
    hidden, mixed = np.zeros(clip["pose"].shape[:2], bool), np.zeros(len(clip["frame"]), bool)
    for f in np.unique(clip["frame"]):
        rows = np.flatnonzero(clip["frame"] == f)
        hidden[rows] = covered(clip["box"][rows], clip["pose"][rows])
        mixed[rows] = over_someone(clip["box"][rows], clip["pose"][rows])
    for i in _people(clip):
        mask_uv = clip["mask"][i, band].astype(np.float64) if band is not None else None
        out.append(TrackInput(
            track_id=int(clip["track"][i]), frame_index=int(clip["frame"][i]),
            time_s=float(clip["frame"][i] / clip["fps"]), box=clip["box"][i].astype(np.float64),
            points=clip["pose"][i].astype(np.float64), projector=proj[clip["frame"][i]],
            mask_point=mask_uv if mask_uv is not None and np.isfinite(mask_uv).all() else None, key=str(i),
            hidden=hidden[i], mixed=bool(mixed[i])))
    return out


def heights(clips: list[dict], contact: ContactSettings, temporal: TemporalSettings) -> dict:
    lows, jumps, methods = [], [], {}
    lifted = []
    for clip in clips:
        inputs = track_inputs(clip)
        by: dict[int, list[TrackInput]] = {}
        for o in inputs:
            by.setdefault(o.track_id, []).append(o)
        for track, obs in by.items():
            r = locate_track(obs, contact, temporal)
            both = np.array([len(f) == 2 for f in r.feet], bool)
            lows.extend(r.low[both & ~r.airborne & np.isfinite(r.low)].tolist())
            for fp in r.foot_positions:
                for f in fp:
                    if f.planted is not None:
                        lifted.append(not f.planted)
            for m in r.method:
                methods[m or "none"] = methods.get(m or "none", 0) + 1
            for i0, i1 in r.spans:
                jumps.append({"clip": clip["name"], "track": track, "first_frame": int(r.inputs[i0].frame_index),
                              "last_frame": int(r.inputs[i1].frame_index),
                              "peak_m": float(np.nanmax(r.low[i0:i1 + 1])),
                              "box_height_px": float(r.inputs[i0].box[3] - r.inputs[i0].box[1])})
    lows_a = np.array(lows)
    return {
        "lower_foot_height_m": {q: float(np.percentile(lows_a, q)) for q in (1, 5, 25, 50, 75, 95, 99, 99.5, 99.9)}
        if lows_a.size else {},
        "frames_with_both_feet": int(lows_a.size),
        "lifted_foot_share": float(np.mean(lifted)) if lifted else None,
        "methods": methods,
        "jumps": jumps,
    }


# --- command line ----------------------------------------------------------------------


def add_arguments(parser) -> None:
    parser.add_argument("--split", default="valid", choices=("train", "valid", "test"))
    parser.add_argument("--clips", default=None, help="Comma-separated clip names (default: all cached).")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--build", action="store_true", help="Run the pose network and fit cameras first.")
    parser.add_argument("--network", default="synthpose-b", choices=sorted(NETWORKS),
                        help="Whose keypoints to score, on the cached people (with --build: run it on them first).")
    parser.add_argument("--frames", type=int, default=200, help="With --build: frames per clip.")
    parser.add_argument("--mask-step", type=int, default=5, help="With --build: segment every Nth frame (0: none).")
    parser.add_argument("--detections", type=Path, default=REPO_ROOT / "data" / "reports" / "player-tracking-cache",
                        help="Player-tracking cache with the detector's boxes (for the detector-box baseline).")
    parser.add_argument("--sweep", action="store_true", help="Also compare keypoint settings (frame noise).")
    parser.add_argument("--report", type=Path, default=None)


def main(args) -> int:
    from .ground_position_cache import build, build_network, use_network

    clips_arg = args.clips.split(",") if args.clips else None
    if args.build:
        build(args.split, clips_arg, args.frames, args.cache, mask_step=args.mask_step)
    network = NETWORKS[args.network]
    clips = load_split(args.cache, args.split, clips_arg)
    if network.name != "synthpose-b":
        if args.build:
            build_network(network.name, args.split, clips_arg, args.cache)
        clips = use_network(clips, network.name, args.split, args.cache)
    if not clips:
        print(f"No cached clips in {args.cache / args.split}; run with --build.", file=sys.stderr)
        return 1
    for c in clips:
        c["split"] = args.split
    contact, temporal = network.contact, network.temporal
    report: dict = {"network": network.name, "split": args.split, "clips": [c["name"] for c in clips],
                    "people": int(sum(len(_people(c)) for c in clips)),
                    "cameras": int(sum(c["cameras"][:, 0].sum() for c in clips)),
                    "frames": int(sum(len(c["cameras"]) for c in clips)),
                    "contact": contact.info().values, "temporal": temporal.info(), "mask_bands": list(MASK_BANDS)}
    variants = {"feet": contact}
    if args.sweep:
        for v in (0.3, 0.4, 0.6, 0.7):
            variants[f"feet_visible_{v}"] = replace(contact, visible=v)
        variants["ankles_only"] = replace(contact, foot_points="ankles")
        variants["sole_only"] = replace(contact, foot_points="sole")
        variants["nearer_foot"] = replace(contact, combine="nearer")
    print("noise ...", file=sys.stderr, flush=True)
    report["noise"] = noise(clips, variants)
    detected: list[dict] = []
    if args.detections and (args.detections / args.split).is_dir():
        attach_detections(clips, args.detections)
        detected = [c for c in clips if np.isfinite(c["det_box"]).all(axis=1).any()]
        for c in clips:
            if c not in detected:
                c.pop("det_box", None)
    if detected:
        # On the clips with detections, people the detector found too.
        report["noise_with_detector"] = {"clips": [c["name"] for c in detected],
                                         **noise(detected, {"feet": contact})}
    print("fallbacks ...", file=sys.stderr, flush=True)
    report["fallbacks"] = fallbacks(clips, contact)
    if args.sweep:
        report["mask_bands"] = {}
        for k, b in enumerate(MASK_BANDS):
            row = dict(fallbacks(clips, contact, gaps=(), band=k).get("mask") or {})
            row.pop("mahalanobis", None)
            report["mask_bands"][str(b)] = row
    report["calibrated"] = calibrated(clips, contact, report["fallbacks"])
    for row in report["fallbacks"].values():
        if isinstance(row, dict):
            row.pop("mahalanobis", None)
    print("heights ...", file=sys.stderr, flush=True)
    report["heights"] = heights(clips, contact, temporal)
    text = json.dumps(report, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    print(text)
    return 0
