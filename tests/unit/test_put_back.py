"""Players merged into whoever they stand behind: kept, matched with the tracks,
and described by what is seen of them only. Two people in much the same box."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from backend.api.detection_corrections import as_found, carry_over, set_role
from backend.api.put_back import Found, join, merged_people, on_tracks, own_masks, who_is_who
from backend.vision.detection import BoundingBox, Detection, DetectorInfo, FrameDetections, ImageInfo
from backend.vision.detection.behind import own_points
from backend.vision.detection.detector import attach_visible
from backend.vision.detection.duplicates import merge_and_keep, merge_duplicates
from backend.vision.detection.masks import encode
from backend.vision.pose.association import Person, associate
from backend.vision.teams.colours import describe
from backend.vision.tracking.corrections import assignment
from backend.vision.tracking.missing import CLEAR_MARGIN, Merged, Sighting, find_merged
from backend.vision.tracking.models import PlayerTracking, TrackedFrame, TrackerInfo, TrackObservation

W, H, FRAME, FROM = 400, 300, 50, {"player": 0.31}
#: Whoever is in front, whoever is behind them, and the box drawn round both.
FRONT, BEHIND = (100.0, 110.0, 140.0, 210.0), (112.0, 96.0, 150.0, 190.0)
BOTH = (100.0, 96.0, 142.0, 210.0)


def mask_of(*boxes, less=()):
    m = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in boxes:
        m[int(y0):int(y1), int(x0):int(x1)] = True
    for x0, y0, x1, y1 in less:
        m[int(y0):int(y1), int(x0):int(x1)] = False
    return m


def person(box, score: float = 0.85, key: str = "", mask=None, cls: str = "player", **more) -> Detection:
    return Detection(id=key, class_name=cls, confidence=score, model_label=cls, class_scores={cls: score},
                     box=BoundingBox(**dict(zip(("x_min", "y_min", "x_max", "y_max"), box))),
                     mask=encode(mask) if mask is not None else None, **more)


def walk(box, *, without=(), at=None) -> list[Sighting]:
    """Someone standing still, but for the frames in ``at``."""
    return [Sighting(f, (at or {}).get(f, box), {"player": 0.8}) for f in range(101) if f not in without]


def tracks(gap=range(48, 52)) -> dict[int, list[Sighting]]:
    return {1: walk(FRONT, at={FRAME: BOTH}), 2: walk(BEHIND, without=gap), 3: walk((300, 100, 340, 200))}


def merged(boxes, tracked=None, shown=(BOTH, (300, 100, 340, 200))) -> list[Merged]:
    return find_merged(tracks() if tracked is None else tracked, FRAME, np.array(shown), np.array(boxes, float).reshape(-1, 4), W, H)


# --- what the detector merged ----------------------------------------------------------


def test_what_is_merged_is_kept_apart_as_it_was() -> None:
    found = [person(BOTH), person(BEHIND, 0.4), person((300, 100, 340, 200))]
    kept, rest = merge_and_keep(found, 0.5)
    assert [d.box.x_min for d in kept] == [100, 300] and kept[0].merged_duplicates == 1
    assert rest == [found[1]] and merge_duplicates(found, 0.5) == kept
    assert merge_and_keep(found[:1]) == (found[:1], []) and merge_and_keep([]) == ([], [])


def test_the_mask_of_what_is_seen_of_someone_behind_is_theirs() -> None:
    # They are seen from the head to where the other one begins.
    seen = person((112, 96, 152, 130), 0.6, mask=mask_of((112, 96, 152, 130)))
    front = person(FRONT, mask=mask_of(FRONT))
    shown = [person(BOTH).model_copy(update={"mask": front.mask})]
    (got,) = attach_visible([person(BEHIND)], shown, [front, seen])
    assert got.mask == seen.mask and got.mask_source == "matched_segmentation"
    # Not the front one's own mask, that one found again, one that starts lower down, or a faint one.
    again = person((101, 110, 140, 209), 0.5, mask=mask_of((101, 110, 140, 209)))
    legs = person((112, 150, 150, 190), 0.6, mask=mask_of((112, 150, 150, 190)))
    faint = seen.model_copy(update={"confidence": 0.1})
    assert attach_visible([person(BEHIND)], shown, [front, again, legs, faint])[0].mask is None
    assert attach_visible([], shown, [front, seen]) == []


# --- who the tracks have in them -------------------------------------------------------


def test_a_merged_box_is_the_one_the_tracks_miss() -> None:
    (m,) = merged([BEHIND])
    assert (m.box, m.shown, m.track_id, m.other_id, m.gap_s) == (0, 0, 2, 1, pytest.approx(5 / 25))
    assert m.margin >= CLEAR_MARGIN and np.allclose(m.other_box, FRONT)


def test_the_same_person_found_twice_stays_merged() -> None:
    alone = {1: walk(FRONT, at={FRAME: BOTH}), 3: walk((300, 100, 340, 200))}
    assert merged([BEHIND], alone) == []
    # Only as many come back as are missing, and the box that fits best.
    (m,) = merged([(300, 101, 340, 201), (106, 96, 146, 200), BEHIND])
    assert m.box == 2
    assert merged([]) == [] and merged([BEHIND], shown=np.zeros((0, 4))) == []


def test_whichever_track_took_the_shown_box() -> None:
    swapped = {1: walk(FRONT, without=range(48, 52)), 2: walk(BEHIND, at={FRAME: BOTH}), 3: walk((300, 100, 340, 200))}
    (m,) = merged([BEHIND], swapped)
    assert (m.track_id, m.other_id) == (2, 1)


def test_two_boxes_nobody_could_tell_apart_are_not_clear() -> None:
    same = (101.0, 110.0, 141.0, 210.0)
    (m,) = merged([same], {1: walk(FRONT), 2: walk(same, without=range(48, 52))}, shown=[FRONT])
    assert m.margin < CLEAR_MARGIN


# --- in the records --------------------------------------------------------------------


def result(detections, rest=()) -> FrameDetections:
    everyone = [d.model_copy(update={"id": f"det_{i:03d}"}) for i, d in enumerate([*detections, *rest])]
    return FrameDetections(
        created_at=datetime.now(timezone.utc), image=ImageInfo(width=W, height=H, pixel_sha256="x"), elapsed_s=0,
        detector=DetectorInfo(name="x", package="x", package_version=None, device="cpu", models=[], keep_threshold=0.15,
                              thresholds=FROM, classes=["player"]),
        detections=everyone[:len(detections)], merged=everyone[len(detections):])


def tracking(found: FrameDetections) -> PlayerTracking:
    """What the tracker makes of it: the box round both is on the track of whoever is behind."""
    both, far = found.detections[:2]
    rows = []
    for f in range(40, 61):
        here = [(2, both), (3, far)] if f == FRAME else [(1, person(FRONT, key="det_000")), (2, person(BEHIND, key="det_001")), (3, person((300, 100, 340, 200), key="det_002"))]
        rows += [TrackObservation(track_id=t, frame_index=f, pts=f, time_s=f / 25, detection=d) for t, d in here]
    return PlayerTracking(created_at=datetime.now(timezone.utc), tracker=TrackerInfo(name="botsort", settings={}), detector=found.detector,
                          width=W, height=H, frames=[TrackedFrame(frame_index=f, pts=f, time_s=f / 25, detections=2, tracked=2, camera_motion=False, reset=False) for f in range(40, 61)],
                          tracks=[], observations=rows, elapsed_s=0)


def found_in(r: FrameDetections, t: PlayerTracking) -> Found:
    (one,) = merged_people(r, t, FRAME)
    return one


def test_both_end_up_on_their_own_track_and_only_once() -> None:
    r = result([person(BOTH), person((300, 100, 340, 200))], [person(BEHIND, 0.4)])
    t = tracking(r)
    f = found_in(r, t)
    assert (f.person.id, f.into.id, f.sure, f.clear) == ("det_002", "det_000", True, True)
    after = join(r, f)
    assert [(d.id, d.put_back, d.source) for d in after.detections] == [
        ("det_000", None, "automatic"), ("det_001", None, "automatic"), ("det_002", "tracks", "automatic")]
    assert after.merged == [] and merged_people(after, t, FRAME) == []
    fixed = on_tracks(t, FRAME, who_is_who(after, t, FRAME))
    here = {d: k for (frame, d), k in assignment(fixed).items() if frame == FRAME}
    assert here == {"det_000": 1, "det_001": 3, "det_002": 2} and fixed.frames[FRAME - 40].tracked == 3
    # Again changes nothing, and taken out they leave the tracks.
    assert assignment(on_tracks(fixed, FRAME, who_is_who(after, fixed, FRAME))) == assignment(fixed)
    assert "det_002" not in {d for frame, d in assignment(on_tracks(fixed, FRAME, [])) if frame == FRAME}


def test_unclear_who_is_who_says_nothing_about_the_tracks() -> None:
    r = result([person(BOTH), person((300, 100, 340, 200))], [person(BEHIND, 0.4)])
    t = tracking(r)
    f = found_in(r, t)
    unclear = Found(f.person, f.into, Merged(0, 0, 2, 1, FRONT, 0.1, 0.05))
    assert on_tracks(t, FRAME, [unclear]) is t


def test_each_gets_their_own_mask() -> None:
    front, seen = mask_of(FRONT), mask_of((112, 96, 150, 130))
    a, b = person(BEHIND, mask=front), person(BOTH, mask=seen)
    p, into = own_masks(a, b, FRONT)
    assert p.mask == encode(seen) and into.mask == encode(front)
    assert own_masks(p, into, FRONT) == (p, into)
    alone = person(BEHIND)
    assert own_masks(alone, b, FRONT) == (alone, b)  # one mask, mostly over both of them, stays where it is
    assert own_masks(a, person(BOTH), FRONT)[0] is a


def test_the_user_brings_in_someone_merged_and_takes_them_out_again() -> None:
    before = result([person(BOTH)], [person(BEHIND, 0.2), person(BOTH, 0.3)])
    after = set_role(before, "det_001", "player")
    assert [(d.id, d.put_back, d.source) for d in after.detections] == [("det_000", None, "automatic"), ("det_001", "user", "corrected")]
    assert [d.id for d in after.merged] == ["det_002"]
    again = set_role(set_role(after, "det_001", "goalkeeper"), "det_001", "player")
    assert again.detections[1].source == "corrected"
    for back in (set_role(again, "det_001", None), as_found(again)):
        assert len(back.detections) == 1 and {d.id for d in back.merged} == {"det_001", "det_002"}
        assert all(d.put_back is None and d.source == "automatic" for d in back.merged)
    kept, lost = carry_over(after, before)
    assert lost == 0 and [d.id for d in kept.detections] == ["det_000", "det_001"]


# --- what is seen of them --------------------------------------------------------------


def test_the_joints_on_whoever_is_in_front_are_not_theirs() -> None:
    front, behind = person(FRONT, key="a"), person(BEHIND, key="b", put_back="tracks")  # 94 px tall: nearer than 4.7 is the same
    theirs = [[120, 115, 0.9], [118, 170, 0.9], [118, 205, 0.9], [130, 205, 0.9], [0, 0, 0]]
    own = [[130, 100, 0.9], [119, 172, 0.8], [140, 186, 0.6], [131, 203, 0.8], [0, 0, 0]]
    points = np.array([theirs, own], float)
    kept = own_points(points, [front, behind])
    # The head, and a boot of their own between the other's legs, stay; a knee and a foot are the other's.
    assert kept[1, :, 2].tolist() == [0.9, 0.0, 0.6, 0.0, 0.0] and (kept[0] == points[0]).all()
    # A leg is one thing. A joint the network does not have is not one in common.
    assert own_points(points, [front, behind], [(1, 2)])[1, :, 2].tolist() == [0.9, 0.0, 0.0, 0.0, 0.0]
    assert own_points(points, [front, behind], [(0, 4)])[1, :, 2].tolist() == [0.9, 0.0, 0.6, 0.0, 0.0]
    # Nobody else is looked at, nor is whoever is in front.
    assert own_points(points, [front, behind.model_copy(update={"put_back": None})]) is points
    assert (own_points(points, [front.model_copy(update={"put_back": "tracks"}), behind])[0] == points[0]).all()


def test_someone_partly_seen_is_judged_by_what_is_seen() -> None:
    seen = mask_of((112, 96, 150, 130))
    lm = np.full((1, 26, 3), np.nan)
    lm[0, :6] = [(130, 98, 0.9), (128, 100, 0.9), (124, 110, 0.9), (136, 110, 0.9), (136, 126, 0.9), (126, 124, 0.9)]
    assert associate(lm, [Person(np.array(BEHIND), seen)], 0.5)[0].status == "doubtful"
    assert associate(lm, [Person(np.array(BEHIND), seen, partly=True)], 0.5)[0].status == "clear"
    # Their own knees are where the other one is: hidden, not borrowed.
    lm[0, 16:18] = [(122, 165, 0.6), (132, 165, 0.6)]
    other = Person(np.array(FRONT), mask_of(FRONT, less=[(112, 96, 150, 130)]))
    assert associate(np.repeat(lm, 2, axis=0), [Person(np.array(BEHIND), seen, partly=True), other], 0.5)[0].on_person == 1.0
    assert associate(np.repeat(lm, 2, axis=0), [Person(np.array(BEHIND), seen), other], 0.5)[0].on_person < 1.0


def test_their_shirt_is_not_that_of_whoever_is_in_front() -> None:
    image = np.full((H, W, 3), (60, 140, 50), np.uint8)
    image[mask_of(BEHIND)] = (220, 200, 40)
    image[mask_of(FRONT)] = (30, 40, 200)
    seen = mask_of((112, 96, 150, 130), less=[FRONT]) | mask_of((141, 96, 150, 130))
    box = [BEHIND]
    whole = describe(image, box, [seen])
    own = describe(image, box, [seen], partly=[True])
    assert not whole.masked[0] and own.masked[0] and own.valid[0]  # their shorts are out of sight
    yellow, blue = own.swatches[0], whole.swatches[0]
    assert yellow[0] > yellow[2] and blue[2] > blue[0]
    assert not describe(image, box, [None], partly=[True]).valid[0]
