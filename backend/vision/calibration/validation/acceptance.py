"""When a calibration may be accepted without a person checking it.

The rule's thresholds are not chosen by hand. They come from the experiment
in ``docs/experiments/calibration-validation.md``
(``python -m backend.vision.evaluation acceptance``): on SoccerNet frames the
network never trained on, every candidate rule was scored against the
annotations, and the rule kept is the one that accepts the most frames
while the 95% upper bound on its share of wrong acceptances stays under the
target. It was then run once on the held-out test matches, which give the
reliability figures reported with each decision (``RELIABILITY``).

The rule decides only for automatic calibrations without corrections, the
case the experiment measured. With corrections, or for a manual
calibration, its checks are shown as advice and the user decides.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING, Any

import numpy as np

from .measure import REFERENCE_WIDTH, Mapping, Measurements
from .models import Acceptance, Check, Reliability

if TYPE_CHECKING:
    from ..hybrid_calibration.models import HybridCalibration


@dataclass(frozen=True)
class AcceptanceRule:
    """Thresholds of the acceptance rule. ``None`` leaves a check out.
    Pixel values are at 960 px wide."""

    #: Automatic confidence levels that may be accepted.
    confidences: tuple[str, ...] = ("high",)
    #: The fit's own uncertainty (90th percentile over the visible pitch).
    max_uncertainty_px: float | None = None
    #: Network landmarks against the calibration: the largest error.
    max_landmark_px: float | None = None
    #: Named line points against their marking: 90th percentile.
    max_line_p90_px: float | None = None
    #: Share of detected paint that lies on some predicted marking.
    min_explained_share: float | None = None
    #: Share of predicted paint in view that is really there.
    min_coverage: float | None = None
    #: The camera must be beside the pitch (between the goal lines, beyond
    #: the near touchline), where the two ends of the pitch cannot be
    #: confused.
    camera_beside_pitch: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}

    @staticmethod
    def from_dict(data: dict[str, Any]) -> AcceptanceRule:
        names = {f.name for f in fields(AcceptanceRule)}
        clean = {k: (tuple(v) if isinstance(v, list) else v) for k, v in data.items() if k in names}
        return AcceptanceRule(**clean)


#: The rule chosen by the experiment (see the module docstring): on the
#: semantic network's validation matches, the rule accepting the most frames
#: with the 95% upper bound on its wrong share at or under 2%. It accepted
#: 41% of those frames, 4 of 473 judged ones wrong (0.85%), each by one
#: marking a little over the 10 px tolerance.
DEFAULT_RULE = AcceptanceRule(confidences=("high",), max_uncertainty_px=1.25, max_landmark_px=12.0)
#: The upper bound on the wrong share the rule was chosen for.
TARGET_WRONG_RATE = 0.02

#: Reliability of each decision of ``DEFAULT_RULE`` on the held-out test
#: matches, scored once with the rule frozen
#: (``data/reports/validation-acceptance.json``): judged frames, and those
#: off by more than 10 px on some marking, with either end allowed. The
#: accepted share came out at 2.1%, above the 0.85% seen on the selection
#: matches; 29 of its 30 wrong frames miss by 10-17.5 px.
RELIABILITY: dict[str, Reliability] = {
    "accepted": Reliability(frames=1443, wrong=30, wrong_rate=0.0208, wrong_rate_low=0.0141,
                            wrong_rate_high=0.0295, tolerance_px=10.0, split="test"),
    "needs_review": Reliability(frames=1280, wrong=240, wrong_rate=0.1875, wrong_rate_low=0.1665,
                                wrong_rate_high=0.2100, tolerance_px=10.0, split="test"),
}


def _scaled(value: float | None, scale: float) -> float | None:
    return None if value is None else value / scale


def features_of(m: Measurements, automatic: HybridCalibration | None, mapping: Mapping) -> dict[str, Any]:
    """The values the rule looks at, pixel values at 960 px wide. The
    benchmark records exactly these, so the experiment and the app see the
    same numbers."""
    s = mapping.width / REFERENCE_WIDTH
    out: dict[str, Any] = {
        "landmark_count": m.landmark_stats.count,
        "landmark_median_px": _scaled(m.landmark_stats.median_px, s),
        "landmark_p90_px": _scaled(m.landmark_stats.p90_px, s),
        "landmark_max_px": _scaled(m.landmark_stats.max_px, s),
        "line_count": m.line_stats.count,
        "line_markings": len(m.lines),
        "line_rms_px": _scaled(m.line_stats.rms_px, s),
        "line_p90_px": _scaled(m.line_stats.p90_px, s),
        "line_max_px": _scaled(m.line_stats.max_px, s),
        "any_line_median_px": _scaled(m.any_line_stats.median_px, s),
        "explained_share": m.explained_share,
        "coverage": m.predicted_coverage,
        "click_count": m.click_stats.count,
        "click_max_px": _scaled(m.click_stats.max_px, s),
    }
    cam = mapping.camera
    beside = None
    if cam is not None and cam.status == "ok" and cam.pose is not None:
        x, _, z = cam.pose.position_m
        beside = bool(0 <= x <= mapping.dimensions.length and z > mapping.dimensions.width)
    out["camera_beside_pitch"] = beside
    out["camera_rating"] = None if cam is None or cam.quality is None else cam.quality.rating
    if automatic is not None and automatic.quality is not None:
        q = automatic.quality
        out.update({
            "confidence": automatic.confidence,
            "uncertainty_px": _scaled(q.uncertainty_p90_px, s),
            "markings_seen": q.markings_seen,
            "keypoint_agreement": q.keypoint_agreement,
            "line_agreement": q.line_agreement,
            "keypoints_contradicting": q.keypoints_contradicting,
            "names_from": automatic.names_from,
            "ends": automatic.ends,
        })
    else:
        out.update({"confidence": None if automatic is None else automatic.confidence, "uncertainty_px": None})
    return out


#: Per check: the feature, how it compares, its label, the reason given when
#: it fails, and the reason when there is nothing to measure (a missing
#: value fails the rule: the experiment could not vouch for such frames).
CHECKS: dict[str, tuple[str, str, str, str, str]] = {
    "max_uncertainty_px": ("uncertainty_px", "max", "Fit uncertainty (px, 90% of the pitch)",
                           "The visible markings leave the calibration loose.",
                           "The calibration's uncertainty could not be measured."),
    "max_landmark_px": ("landmark_max_px", "max", "Worst detected landmark (px)",
                        "A landmark the network found is too far from where the calibration puts it.",
                        "The network found no landmark to check the calibration against."),
    "max_line_p90_px": ("line_p90_px", "max", "Named line points, 90th percentile (px)",
                        "The detected lines do not sit closely enough on the predicted markings.",
                        "No named line was found to check the calibration against."),
    "min_explained_share": ("explained_share", "min", "Detected paint on a predicted marking",
                            "Too much of the detected paint is not on any predicted marking.",
                            "No paint was detected to check the calibration against."),
    "min_coverage": ("coverage", "min", "Predicted markings found in the image",
                     "Too many predicted markings are not painted where the calibration puts them.",
                     "No paint was detected to check the calibration against."),
}


def checks(features: dict[str, Any], rule: AcceptanceRule, width: int) -> list[Check]:
    """Every check the rule makes. Pixel thresholds come out in source pixels."""
    s = width / REFERENCE_WIDTH
    out = []
    for name, (feature, kind, label, _, _) in CHECKS.items():
        threshold = getattr(rule, name)
        if threshold is None:
            continue
        value = features.get(feature)
        px = name.endswith("_px")
        if value is None or not np.isfinite(value):
            passed = False
        else:
            passed = value <= threshold if kind == "max" else value >= threshold
        out.append(Check(id=name, label=label, kind=kind, passed=bool(passed),
                         value=None if value is None else float(value) * (s if px else 1.0),
                         threshold=float(threshold) * (s if px else 1.0)))
    return out


def passes(features: dict[str, Any], rule: AcceptanceRule) -> bool:
    """True when the rule accepts these features (all checks pass)."""
    if features.get("confidence") not in rule.confidences:
        return False
    if rule.camera_beside_pitch and not features.get("camera_beside_pitch"):
        return False
    return all(c.passed for c in checks(features, rule, int(REFERENCE_WIDTH)))


def decide(features: dict[str, Any], rule: AcceptanceRule | None = None, *, by_rule: bool,
           width: int = int(REFERENCE_WIDTH)) -> Acceptance:
    """Accept, or ask for review, and say why. ``by_rule`` is False when a
    person placed points: then the checks only advise."""
    rule = rule or DEFAULT_RULE
    found = checks(features, rule, width)
    if not by_rule:
        # Advice: only what could be measured (a manual fit has no
        # uncertainty, and without the model no landmarks).
        found = [c for c in found if c.value is not None]
    reasons = [CHECKS[c.id][3] if c.value is not None else CHECKS[c.id][4] for c in found if not c.passed]
    if by_rule:
        if features.get("confidence") not in rule.confidences:
            reasons.insert(0, f"The automatic calibration's own confidence is {features.get('confidence')}; "
                              f"only {' or '.join(rule.confidences)} can be accepted without a check.")
        if rule.camera_beside_pitch and not features.get("camera_beside_pitch"):
            reasons.append("The camera is not beside the pitch, so the two ends of the pitch may be the wrong "
                           "way round.")
        accepted = not reasons
        decision = "accepted" if accepted else "needs_review"
        return Acceptance(decision=decision, basis="rule", checks=found, reasons=reasons,
                          reliability=RELIABILITY.get(decision))
    return Acceptance(decision="needs_review", basis="user", checks=found, reasons=reasons)
