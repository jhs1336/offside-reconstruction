"""The second pass over finished tracks (``tracking.refine``): pieces of one
person are joined by their looks, and the pipeline keeps the first ID."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from backend.vision.detection import BoundingBox, Detection, DetectorInfo, FrameDetections, ImageInfo, ModelInfo
from backend.vision.tracking import BYTETRACK, FrameTime, track_frames
from backend.vision.tracking.refine import APP_REFINE, Refiner, RefineSettings

HIDDEN = range(10, 45)  # 1.4 s unseen: longer than the tracker keeps a lost track


class HidingDetector:
    """Two people walking apart; the first is not detected in ``HIDDEN``."""

    def __init__(self) -> None:
        self.calls = 0

    def detect(self, image_rgb: np.ndarray, pitch=None) -> FrameDetections:
        f = self.calls
        self.calls += 1
        people = []
        if f not in HIDDEN:
            people.append((100 + f, "det_000"))
        people.append((500 - f, "det_001"))
        detections = [Detection(id=d, class_name="player", confidence=0.9, model_label="player",
                                box=BoundingBox(x_min=x, y_min=100, x_max=x + 30, y_max=180)) for x, d in people]
        info = DetectorInfo(name="fake", package="none", package_version=None, device="cpu",
                            models=[ModelInfo(role="detection", architecture="Fake", weights="none",
                                              trained_on="test", input_size=(360, 640), labels=["player"])],
                            keep_threshold=0.15, classes=["player"])
        return FrameDetections(created_at=datetime.now(timezone.utc),
                               image=ImageInfo(width=640, height=360, pixel_sha256="0" * 64), detector=info,
                               detections=detections, elapsed_s=0.0)


def frames(count: int):
    image = np.zeros((360, 640, 3), np.uint8)
    for i in range(count):
        yield FrameTime(frame_index=i, pts=40 * i, time_s=i / 25), image


def looks(image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Left half of the picture: one person's looks; right half: the other's."""
    out = np.where((boxes[:, :1] < 320), [[1.0, 0.0]], [[0.0, 1.0]])
    return out.astype(np.float32)


def test_the_second_pass_joins_a_track_broken_by_a_long_occlusion() -> None:
    plain = track_frames(frames(60), HidingDetector(), BYTETRACK)
    assert len(plain.tracks) == 3 and plain.tracker.refine is None
    refined = track_frames(frames(60), HidingDetector(), BYTETRACK, refine=APP_REFINE, embed=looks, embed_every=2)
    assert len(refined.tracks) == 2 and refined.tracker.refine["embed_every"] == 2
    first = next(o.track_id for o in refined.observations if o.frame_index == 0 and o.detection.id == "det_000")
    after = {o.track_id for o in refined.observations if o.frame_index >= 45 and o.detection.id == "det_000"}
    assert after == {first}
    track = next(t for t in refined.tracks if t.track_id == first)
    assert track.missing_frames == len(HIDDEN)


def test_pieces_that_look_different_are_not_joined() -> None:
    boxes = [np.array([[100.0 + f, 100, 130 + f, 180]]) for f in range(40)]
    a = [np.array([[1.0, 0.0]])] * 20 + [np.array([[0.0, 1.0]])] * 20
    tracks = [[(f, 0) for f in range(0, 15)], [(f, 0) for f in range(25, 40)]]
    joined = Refiner(boxes, [np.array([[1.0, 0.0]])] * 40, None, None, 25.0, RefineSettings()).run(tracks)
    assert len(joined) == 1
    apart = Refiner(boxes, a, None, None, 25.0, RefineSettings()).run(tracks)
    assert len(apart) == 2
    # Nor across a cut.
    assert len(Refiner(boxes, [np.array([[1.0, 0.0]])] * 40, None, None, 25.0, RefineSettings(),
                       cuts=[20]).run(tracks)) == 2
