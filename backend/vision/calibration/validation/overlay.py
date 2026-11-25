"""The debug image of a validated calibration.

Drawn over the dimmed frame, back to front:

- the world grid every 5 m, labelled every 10 m (blue-grey);
- detected field lines, the classical segments (cyan);
- predicted field lines, the template through the calibration (white);
- residuals from detected line points to their predicted marking,
  coloured green to red by length (only those over a pixel, to stay
  legible), and detected paint far from every marking (magenta dots);
- known pitch landmarks where the calibration puts them (yellow rings);
- detected landmarks (green crosses) and clicks (red), each joined to where
  the calibration puts it;
- a panel with the decision and the reprojection errors.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..pitch_model import landmarks
from .measure import Mapping, predicted_markings
from .models import CalibrationValidation, ResidualStats

GRID = (150, 120, 90)
DETECTED = (255, 220, 0)
PREDICTED = (255, 255, 255)
LANDMARK = (0, 230, 255)
NETWORK = (60, 220, 60)
UNEXPLAINED = (255, 0, 255)
CLICK = (40, 40, 255)
DECISION = {"accepted": (60, 200, 60), "needs_review": (0, 190, 255), "failed": (60, 60, 255)}
DECISION_TEXT = {"accepted": "ACCEPTED automatically", "needs_review": "NEEDS REVIEW", "failed": "FAILED - calibrate manually"}
SHIFT = 4
ONE = 1 << SHIFT


def _p(points) -> np.ndarray:
    return np.round(np.asarray(points, dtype=np.float64) * ONE).astype(np.int32).reshape(-1, 1, 2)


def _pt(u: float, v: float) -> tuple[int, int]:
    return round(u * ONE), round(v * ONE)


def _heat(error: float, scale: float) -> tuple[int, int, int]:
    """Green at 0 px through yellow to red at 6 px (at 960 wide)."""
    t = float(np.clip(error / (6.0 * scale), 0, 1))
    return (0, int(255 * min(1, 2 * (1 - t))), int(255 * min(1, 2 * t)))


def _fmt(s: ResidualStats) -> str:
    if not s.count:
        return "none"
    return f"n={s.count} median {s.median_px:.1f} p90 {s.p90_px:.1f} max {s.max_px:.1f} px"


def _text(out: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]], unit: float) -> None:
    scale = 0.45 * unit
    step = round(18 * unit)
    width = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] for t, _ in lines) + round(16 * unit)
    height = step * len(lines) + round(10 * unit)
    panel = out[:height, :width]
    panel[:] = (panel * 0.35).astype(np.uint8)
    for i, (text, colour) in enumerate(lines):
        cv2.putText(out, text, (round(8 * unit), step * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, scale, colour,
                    max(1, round(unit)), cv2.LINE_AA)


def draw_validation(bgr: np.ndarray, mapping: Mapping | None, validation: CalibrationValidation,
                    dim: float = 0.55) -> np.ndarray:
    """The frame with every validation layer drawn over it."""
    out = (bgr.astype(np.float32) * dim).astype(np.uint8)
    unit = bgr.shape[1] / 960
    thin = max(1, round(unit))
    ov = validation.overlay
    for line in ov.world_grid:
        for poly in line.polylines:
            cv2.polylines(out, [_p(poly)], False, GRID, thin, cv2.LINE_AA, shift=SHIFT)
    for label in ov.grid_labels:
        cv2.putText(out, f"{label.x:g},{label.z:g}", (round(label.u + 3 * unit), round(label.v - 3 * unit)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32 * unit, GRID, thin, cv2.LINE_AA)
    for u1, v1, u2, v2 in ov.detected_segments:
        cv2.line(out, _pt(u1, v1), _pt(u2, v2), DETECTED, thin, cv2.LINE_AA, shift=SHIFT)
    if mapping is not None:
        for lines in predicted_markings(mapping).values():
            for poly in lines:
                cv2.polylines(out, [_p(poly)], False, PREDICTED, thin, cv2.LINE_AA, shift=SHIFT)
        lm = landmarks(mapping.dimensions)
        image = mapping.to_image(np.array([(m.x, m.z) for m in lm]))
        for u, v in image:
            if np.isfinite(u) and 0 <= u <= mapping.width and 0 <= v <= mapping.height:
                cv2.circle(out, _pt(u, v), round(4 * unit * ONE), LANDMARK, thin, cv2.LINE_AA, shift=SHIFT)
    for r in ov.line_residuals:
        if r.error_px >= 1.0 * unit:
            cv2.line(out, _pt(r.u, r.v), _pt(r.to_u, r.to_v), _heat(r.error_px, unit), thin, cv2.LINE_AA,
                     shift=SHIFT)
    for u, v in ov.unexplained_points:
        cv2.circle(out, _pt(u, v), round(1.5 * unit * ONE), UNEXPLAINED, -1, cv2.LINE_AA, shift=SHIFT)
    for r in validation.landmarks:
        colour = NETWORK if r.source == "network" else CLICK
        if r.predicted_u is not None and r.predicted_v is not None:
            cv2.line(out, _pt(r.u, r.v), _pt(r.predicted_u, r.predicted_v), colour, thin, cv2.LINE_AA, shift=SHIFT)
        if r.source == "network":
            cv2.drawMarker(out, (round(r.u), round(r.v)), colour, cv2.MARKER_TILTED_CROSS, round(10 * unit),
                           max(1, round(1.5 * unit)))
        else:
            cv2.circle(out, _pt(r.u, r.v), round(3 * unit * ONE), colour, -1, cv2.LINE_AA, shift=SHIFT)

    a = validation.acceptance
    lines = [(DECISION_TEXT[a.decision] + (" (advice: a person placed points)" if a.basis == "user" else ""),
              DECISION[a.decision])]
    grey = (220, 220, 220)
    lines.append((f"checked against: {validation.evidence.replace('_', ' ')}", grey))
    lines.append((f"landmarks: {_fmt(validation.landmark_stats)}", NETWORK))
    lines.append((f"named lines: {_fmt(validation.line_stats)}", grey))
    if validation.explained_share is not None:
        lines.append((f"detected paint on a marking: {100 * validation.explained_share:.0f}%   "
                      f"predicted paint found: {100 * (validation.predicted_coverage or 0):.0f}%", DETECTED))
    if validation.click_stats.count:
        lines.append((f"your points: {_fmt(validation.click_stats)}", CLICK))
    if validation.uncertainty_p90_px is not None:
        lines.append((f"fit uncertainty p90 {validation.uncertainty_p90_px:.1f} px", grey))
    if a.reliability is not None:
        r = a.reliability
        lines.append((f"held-out: {100 * r.wrong_rate:.1f}% wrong ({100 * r.wrong_rate_low:.1f}-"
                      f"{100 * r.wrong_rate_high:.1f}%), {r.frames} frames", grey))
    for reason in a.reasons[:3]:
        lines.append((f"- {reason}", DECISION["needs_review"]))
    _text(out, lines, unit)
    return out
