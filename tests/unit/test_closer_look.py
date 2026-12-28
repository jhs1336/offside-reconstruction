"""The people only a closer look at the frame's parts shows."""

from __future__ import annotations

from datetime import datetime, timezone

from backend.api.detection_corrections import carry_over, set_role
from backend.vision.detection import BoundingBox, Detection, DetectorInfo, FrameDetections, ImageInfo
from backend.vision.detection.closer import CloserLook, only_closer, parts_of

W, H, LOOK, FROM = 1920, 1080, CloserLook(), {"player": 0.31, "referee": 0.5}
PART = (0, 0, 1280, 720)


def one(x: float, y: float = 300, score: float = 0.8, cls: str = "player", wide: float = 40) -> Detection:
    return Detection(id="", class_name=cls, confidence=score, model_label=cls, box=BoundingBox(x_min=x, y_min=y, x_max=x + wide, y_max=y + 100))


def new(found, seen, part=PART) -> list[Detection]:
    return only_closer(found, [(part, seen)], W, H, LOOK, FROM)


def test_the_parts_cover_the_frame_and_overlap() -> None:
    parts = parts_of(W, H, LOOK)
    assert parts == [(0, 0, 1280, 720), (640, 0, 1920, 720), (0, 360, 1280, 1080), (640, 360, 1920, 1080)]
    assert {(x1 - x0, y1 - y0) for x0, y0, x1, y1 in parts_of(1279, 719, LOOK)} == {(853, 479)}


def test_two_people_where_one_was_shown_are_two() -> None:
    first = one(500)
    assert new([first], [one(502)]) == []
    (other,) = new([first], [one(501), one(514)])  # they overlap by half
    assert other.box.x_min == 514 and other.closer_look
    assert new([], [one(500), one(503)])[0].box.x_min == 500 and len(new([], [one(500), one(503)])) == 1


def test_who_is_cut_by_a_part_or_seen_too_faintly_is_left_out() -> None:
    assert new([], [one(1245)]) == [] and new([], [one(300, 620)]) == []
    assert len(new([], [one(0), one(300, 0)])) == 2  # the frame's own edges cut nobody
    assert new([], [one(300, score=0.35)]) == [] and new([], [one(300, score=0.45, cls="referee")]) == []
    assert new([], [one(300, cls="ball")]) == []


def test_someone_shown_too_faintly_is_still_missing() -> None:
    assert [d.box.x_min for d in new([one(500, score=0.2)], [one(503)])] == [503]


def result(detections: list[Detection], closer: list[Detection]) -> FrameDetections:
    return FrameDetections(
        created_at=datetime.now(timezone.utc), image=ImageInfo(width=W, height=H, pixel_sha256="x"), elapsed_s=0,
        detector=DetectorInfo(name="x", package="x", package_version=None, device="cpu", models=[], keep_threshold=0.15,
                              thresholds=FROM, classes=["player"]),
        detections=[d.model_copy(update={"id": f"det_{i:03d}"}) for i, d in enumerate(detections)],
        closer=[d.model_copy(update={"id": f"det_{i:03d}", "closer_look": True}) for i, d in enumerate(closer, start=len(detections))])


def test_they_join_the_detections_when_the_user_says_who_they_are_and_leave_them_again() -> None:
    before = result([one(500)], [one(514), one(900)])
    assert set_role(before, "det_001", None) == before
    after = set_role(before, "det_001", "player")
    assert [(d.id, d.source) for d in after.detections] == [("det_000", "automatic"), ("det_001", "corrected")]
    assert [d.id for d in after.closer] == ["det_002"]
    # Another role, and back: still the user's, until it is taken back.
    again = set_role(set_role(after, "det_001", "referee"), "det_001", "player")
    assert again.detections[1].source == "corrected" and again.detections[1].class_name == "player"
    back = set_role(again, "det_001", None)
    assert len(back.detections) == 1 and {d.id for d in back.closer} == {"det_001", "det_002"}
    assert all(d.source == "automatic" for d in back.closer)
    # Found again, they are who the user said.
    kept, lost = carry_over(after, result([one(501)], [one(901), one(515)]))
    assert lost == 0 and [(d.box.x_min, d.source) for d in kept.detections] == [(501, "automatic"), (515, "corrected")]
    assert [d.box.x_min for d in kept.closer] == [901]
