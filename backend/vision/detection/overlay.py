"""The debug image of a frame's detections.

Each detection is drawn in its class colour over the frame: its mask, if
any, as a translucent fill; its box; and a label with its class and score,
and the network's own class when the kit check changed it ("referee 0.77
<player"). A panel lists the counts per class, the detector, what the kit
check changed and any warnings.
Detections below their class's display threshold are drawn dashed and
faint when ``show_below`` is set, else left out.
"""

from __future__ import annotations

import cv2
import numpy as np

from .classes import DETECTION_CLASSES
from .masks import decode
from .models import Detection, FrameDetections

#: BGR colours per class.
COLOURS: dict[str, tuple[int, int, int]] = {
    "player": (60, 200, 60),
    "goalkeeper": (0, 200, 255),
    "referee": (40, 40, 240),
    "other_person": (200, 120, 200),
    "person": (255, 200, 0),
    "ball": (255, 255, 255),
}


def shown(result: FrameDetections, detection: Detection) -> bool:
    """Whether a detection clears its class's measured display threshold
    (every kept detection does when none was measured). A role the user
    corrected is always shown."""
    if detection.source == "corrected":
        return True
    thresholds = result.detector.thresholds or {}
    return detection.confidence >= thresholds.get(detection.class_name, 0.0)


def _dashed_rect(out: np.ndarray, p0: tuple[int, int], p1: tuple[int, int], colour, thickness: int) -> None:
    (x0, y0), (x1, y1) = p0, p1
    step = 6
    for a, b, fixed, horizontal in ((x0, x1, y0, True), (x0, x1, y1, True), (y0, y1, x0, False), (y0, y1, x1, False)):
        for s in range(a, b, 2 * step):
            e = min(s + step, b)
            if horizontal:
                cv2.line(out, (s, fixed), (e, fixed), colour, thickness, cv2.LINE_AA)
            else:
                cv2.line(out, (fixed, s), (fixed, e), colour, thickness, cv2.LINE_AA)


def draw(image_bgr: np.ndarray, result: FrameDetections, show_below: bool = True,
         masks: bool = True) -> np.ndarray:
    """The frame (BGR) with the detections drawn over it."""
    out = image_bgr.copy()
    height, width = out.shape[:2]
    unit = max(width, height) / 1280
    thickness = max(1, round(1.5 * unit))
    font = 0.4 * unit

    visible = [(d, shown(result, d)) for d in result.detections]
    visible = [(d, ok) for d, ok in visible if ok or show_below]

    if masks:
        tint = out.copy()
        for d, ok in visible:
            if d.mask is not None and ok:
                tint[decode(d.mask)] = COLOURS[d.class_name]
        out = cv2.addWeighted(tint, 0.35, out, 0.65, 0)

    # Faint ones first so confident ones are drawn on top.
    for d, ok in sorted(visible, key=lambda item: (item[1], item[0].confidence)):
        colour = COLOURS[d.class_name] if ok else tuple(int(c * 0.6) for c in COLOURS[d.class_name])
        p0 = (int(round(d.box.x_min)), int(round(d.box.y_min)))
        p1 = (int(round(d.box.x_max)), int(round(d.box.y_max)))
        if ok:
            cv2.rectangle(out, p0, p1, colour, thickness, cv2.LINE_AA)
        else:
            _dashed_rect(out, p0, p1, colour, max(1, thickness - 1))
            continue
        label = f"{d.class_name} {d.confidence:.2f}"
        if d.source == "corrected":
            label += " (corrected)"
        elif d.network_class is not None:
            label += f" <{d.network_class}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, 1)
        ty = p0[1] - 3 if p0[1] - th - 4 > 0 else p1[1] + th + 3
        cv2.rectangle(out, (p0[0], ty - th - 2), (p0[0] + tw + 2, ty + base - 1), (0, 0, 0), -1)
        cv2.putText(out, label, (p0[0] + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, font, colour, 1, cv2.LINE_AA)

    _panel(out, result, unit)
    return out


def _panel(out: np.ndarray, result: FrameDetections, unit: float) -> None:
    counts = {c: 0 for c in DETECTION_CLASSES}
    below = 0
    for d in result.detections:
        if shown(result, d):
            counts[d.class_name] += 1
        else:
            below += 1
    lines: list[tuple[str, tuple[int, int, int]]] = []
    if result.detector.models:
        model = result.detector.models[0]
        lines.append((f"{model.architecture} ({model.trained_on}) on {result.detector.device}, "
                      f"{result.elapsed_s:.2f} s", (230, 230, 230)))
    else:
        lines.append(("Nobody was looked for: everyone is placed by hand", (230, 230, 230)))
    for cls in DETECTION_CLASSES:
        if cls in result.detector.classes or counts[cls]:
            lines.append((f"{cls}: {counts[cls]}", COLOURS[cls]))
    if result.kit_check is not None:
        k = result.kit_check
        lines.append((f"kit check ({', '.join(k.rules)}): {k.changed} of {k.people} roles changed, "
                      f"{k.kit_groups} team kit(s) found", (230, 230, 230)))
    threshold_note = "measured thresholds" if result.detector.thresholds else "no measured thresholds"
    lines.append((f"below threshold (dashed): {below}; kept >= {result.detector.keep_threshold:.2f}, "
                  f"{threshold_note}", (170, 170, 170)))
    for warning in result.warnings:
        lines.append((warning, (0, 190, 255)))

    scale = 0.42 * unit
    line_h = int(16 * unit)
    widths = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] for t, _ in lines]
    w = min(out.shape[1] - 8, max(widths) + int(12 * unit))
    h = line_h * len(lines) + int(8 * unit)
    region = out[4:4 + h, 4:4 + w]
    region[:] = (region * 0.35).astype(np.uint8)
    for k, (text, colour) in enumerate(lines):
        cv2.putText(out, text, (10, 4 + int(4 * unit) + line_h * (k + 1) - int(4 * unit)),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def png(image_bgr: np.ndarray, result: FrameDetections, **kwargs) -> bytes:
    ok, data = cv2.imencode(".png", draw(image_bgr, result, **kwargs))
    if not ok:
        raise RuntimeError("Could not encode the detection debug image.")
    return data.tobytes()
