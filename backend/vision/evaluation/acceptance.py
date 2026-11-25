"""Choose the calibration acceptance rule from experiment, and test it.

Input: hybrid benchmark reports (``hybrid_benchmark``) whose frames carry
the validation features (``validation.acceptance.features_of``) and every
annotated marking's error under the hybrid calibration, the same turned end
for end, and the ceiling (the model fitted to the annotations).

**Which frames can judge a calibration.** SoccerNet annotations are clicked
by hand and some are inconsistent (misnamed markings, points off the
paint). A marking is used to judge a calibration only when the ceiling fits
it to within ``JUDGE_PX``: the annotation agrees with the pitch model. A
frame needs at least ``MIN_JUDGED`` such markings to be judged at all;
frames that cannot be judged are counted and reported separately (and were
inspected by eye, see the write-up), never silently treated as right.

**Wrong.** A calibration is wrong when some judged marking is more than
``TOLERANCE_PX`` from where the calibration puts it, at 960 px wide. Two
variants: *geometry* allows the pitch turned end for end (as SoccerNet's
own benchmark does: some views cannot tell the ends apart), *strict* does
not.

**Choosing.** Every rule in a grid of thresholds on the validation features
is scored on the selection split. The rule kept accepts the most frames
while the one-sided 95% Clopper-Pearson upper bound on its share of wrong
acceptances stays at or under the target; among rules within
``PARSIMONY`` of that coverage, the one with the fewest checks wins. The
held-out split is scored once with the chosen rule.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta

from backend.vision.calibration.validation.acceptance import AcceptanceRule, passes

TOLERANCE_PX = 10.0
JUDGE_PX = 5.0
MIN_JUDGED = 2
#: Rules accepting at least this share of the best coverage count as equal,
#: and the simplest of them is kept.
PARSIMONY = 0.98

GRID: dict[str, list[Any]] = {
    "confidences": [("high",), ("high", "medium")],
    "max_uncertainty_px": [None, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0],
    "max_landmark_px": [None, 3.0, 5.0, 8.0, 12.0, 20.0],
    "max_line_p90_px": [None, 0.75, 1.0, 1.5, 2.0, 3.0],
    "min_explained_share": [None, 0.3, 0.4, 0.5, 0.6, 0.7],
    "min_coverage": [None, 0.4, 0.5, 0.6, 0.7, 0.8],
    "camera_beside_pitch": [False, True],
}


def upper_bound(wrong: int, n: int, confidence: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound on a rate."""
    if n == 0:
        return 1.0
    if wrong >= n:
        return 1.0
    return float(beta.ppf(confidence, wrong + 1, n - wrong))


def interval(wrong: int, n: int) -> tuple[float, float]:
    """Two-sided 95% Clopper-Pearson interval."""
    if n == 0:
        return 0.0, 1.0
    low = 0.0 if wrong == 0 else float(beta.ppf(0.025, wrong, n - wrong + 1))
    high = 1.0 if wrong == n else float(beta.ppf(0.975, wrong + 1, n - wrong))
    return low, high


@dataclass(frozen=True)
class Frame:
    name: str
    #: The automatic calibration found something.
    calibrated: bool
    features: dict[str, Any]
    #: ``None`` when the annotations cannot judge the frame.
    judged: int
    wrong_geometry: bool | None
    wrong_strict: bool | None
    worst_geometry_px: float | None


def judge(record: dict) -> Frame:
    """Whether one benchmark frame's automatic calibration is wrong."""
    calibrated = record["status"] == "ok" and record.get("validation") is not None
    errors = record.get("marking_errors_px") or {}
    ceiling = errors.get("ceiling") or {}
    judged = [m for m, e in ceiling.items() if e <= JUDGE_PX]
    if not calibrated or len(judged) < MIN_JUDGED or "hybrid" not in errors:
        return Frame(record["name"], calibrated, record.get("validation") or {}, len(judged), None, None, None)
    strict = max(errors["hybrid"].get(m, 1e9) for m in judged)
    turned = max(errors["hybrid_turned"].get(m, 1e9) for m in judged)
    geometry = min(strict, turned)
    return Frame(record["name"], True, record["validation"], len(judged), geometry > TOLERANCE_PX,
                 strict > TOLERANCE_PX, geometry)


def load(path: Path) -> tuple[str, list[Frame]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    return report["split"], [judge(r) for r in report["frames"]]


def evaluate(rule: AcceptanceRule, frames: list[Frame], split: str) -> dict[str, Any]:
    """How the rule's decisions turn out on one split."""
    out: dict[str, Any] = {"split": split, "frames": len(frames), "rule": rule.as_dict(),
                           "tolerance_px": TOLERANCE_PX, "judge_px": JUDGE_PX}
    failed = [f for f in frames if not f.calibrated]
    buckets = {"accepted": [], "needs_review": []}
    for f in frames:
        if f.calibrated:
            buckets["accepted" if passes(f.features, rule) else "needs_review"].append(f)
    out["failed"] = len(failed)
    for name, group in buckets.items():
        judged = [f for f in group if f.wrong_geometry is not None]
        wrong = [f for f in judged if f.wrong_geometry]
        strict = [f for f in judged if f.wrong_strict]
        low, high = interval(len(wrong), len(judged))
        s_low, s_high = interval(len(strict), len(judged))
        out[name] = {
            "frames": len(group),
            "share_of_frames": len(group) / max(len(frames), 1),
            "judged": len(judged),
            "unjudged": len(group) - len(judged),
            "wrong": len(wrong),
            "wrong_rate": len(wrong) / max(len(judged), 1),
            "wrong_rate_95": [low, high],
            "wrong_rate_upper_95": upper_bound(len(wrong), len(judged)),
            "wrong_strict": len(strict),
            "wrong_strict_rate": len(strict) / max(len(judged), 1),
            "wrong_strict_rate_95": [s_low, s_high],
            "wrong_frames": sorted(f.name for f in wrong),
            "wrong_end_only_frames": sorted(f.name for f in strict if not f.wrong_geometry),
            "unjudged_frames": sorted(f.name for f in group if f.wrong_geometry is None),
        }
    return out


def _matrix(frames: list[Frame]) -> dict[str, np.ndarray]:
    """Features as arrays, ``nan`` where missing."""

    def col(key: str) -> np.ndarray:
        return np.array([np.nan if f.features.get(key) is None else float(f.features[key]) for f in frames])

    return {
        "confidence": np.array([f.features.get("confidence") or "" for f in frames]),
        "uncertainty_px": col("uncertainty_px"),
        "landmark_max_px": col("landmark_max_px"),
        "line_p90_px": col("line_p90_px"),
        "explained_share": col("explained_share"),
        "coverage": col("coverage"),
        "camera_beside_pitch": np.array([bool(f.features.get("camera_beside_pitch")) for f in frames]),
    }


def _mask(rule: dict[str, Any], m: dict[str, np.ndarray]) -> np.ndarray:
    """The frames a rule accepts (vectorised :func:`passes`; a missing
    feature fails its check, as there)."""
    ok = np.isin(m["confidence"], rule["confidences"])
    for key, feature, kind in (("max_uncertainty_px", "uncertainty_px", "max"),
                               ("max_landmark_px", "landmark_max_px", "max"),
                               ("max_line_p90_px", "line_p90_px", "max"),
                               ("min_explained_share", "explained_share", "min"),
                               ("min_coverage", "coverage", "min")):
        t = rule[key]
        if t is None:
            continue
        v = m[feature]
        with np.errstate(invalid="ignore"):
            ok &= (v <= t) if kind == "max" else (v >= t)
    if rule["camera_beside_pitch"]:
        ok &= m["camera_beside_pitch"]
    return ok


def choose(frames: list[Frame], target: float, strict: bool = False) -> tuple[AcceptanceRule, list[dict]]:
    """The rule accepting the most frames with the 95% upper bound on its
    wrong share at or under ``target``; and the best coverage reachable at
    each of several targets (the trade-off curve)."""
    usable = [f for f in frames if f.calibrated]
    m = _matrix(usable)
    judged = np.array([f.wrong_geometry is not None for f in usable])
    wrong = np.array([bool(f.wrong_strict if strict else f.wrong_geometry) for f in usable]) & judged
    keys = list(GRID)
    results = []
    for values in itertools.product(*(GRID[k] for k in keys)):
        rule = dict(zip(keys, values))
        acc = _mask(rule, m)
        n, k = int((acc & judged).sum()), int((acc & wrong).sum())
        checks = sum(rule[x] is not None for x in keys if x.startswith(("max_", "min_"))) + rule["camera_beside_pitch"]
        results.append((rule, int(acc.sum()), n, k, checks))
    bounds = {id(r[0]): upper_bound(r[3], r[2]) for r in results}

    def best(alpha: float) -> tuple[dict, int, int, int, int] | None:
        ok = [r for r in results if bounds[id(r[0])] <= alpha]
        if not ok:
            return None
        top = max(r[1] for r in ok)
        near = [r for r in ok if r[1] >= PARSIMONY * top]
        return min(near, key=lambda r: (r[4], -r[1], bounds[id(r[0])]))

    curve = []
    for alpha in (0.005, 0.01, 0.02, 0.03, 0.05, 0.1):
        r = best(alpha)
        curve.append({"target": alpha, "accepted": 0 if r is None else r[1],
                      "accepted_share": 0.0 if r is None else r[1] / len(frames),
                      "judged": 0 if r is None else r[2], "wrong": 0 if r is None else r[3],
                      "rule": None if r is None else AcceptanceRule(**{**r[0], "confidences": tuple(r[0]["confidences"])}).as_dict()})
    chosen = best(target)
    if chosen is None:
        raise ValueError(f"No rule keeps the upper bound under {target:.1%} on this split.")
    rule = AcceptanceRule(**{**chosen[0], "confidences": tuple(chosen[0]["confidences"])})
    return rule, curve


def univariate(frames: list[Frame]) -> dict[str, dict[str, float]]:
    """For each feature, the wrong share among judged calibrated frames
    below and above its median: which features separate right from wrong."""
    usable = [f for f in frames if f.calibrated and f.wrong_geometry is not None]
    m = _matrix(usable)
    wrong = np.array([f.wrong_geometry for f in usable])
    out = {}
    for key in ("uncertainty_px", "landmark_max_px", "line_p90_px", "explained_share", "coverage"):
        v = m[key]
        ok = np.isfinite(v)
        if ok.sum() < 10:
            continue
        cut = float(np.median(v[ok]))
        out[key] = {"median": cut, "missing": int((~ok).sum()),
                    "wrong_below": float(wrong[ok & (v <= cut)].mean()),
                    "wrong_above": float(wrong[ok & (v > cut)].mean()),
                    "wrong_missing": float(wrong[~ok].mean()) if (~ok).any() else None}
    return out
