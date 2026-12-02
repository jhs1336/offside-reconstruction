"""Correcting by hand which track a detection is on: the assignment
changes (swap from a frame on, one frame, a new track, untracked people),
and the teams and keypoints follow the detections."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from backend.api.ground_position_models import PoseModelInfo, TrackPose, TrackPoseRecord
from backend.api.team_corrections import rekey_tracks
from backend.api.track_corrections import rekey_poses
from backend.vision.detection import BoundingBox, Detection, DetectorInfo, ModelInfo
from backend.vision.teams import TrackColours
from backend.vision.tracking import PlayerTracking, TrackedFrame, TrackerInfo, TrackObservation
from backend.vision.tracking.corrections import CorrectionError, apply, assignment, rebuild
from backend.vision.tracking.models import FrameDetection
from backend.vision.tracking.pipeline import summarise

from test_teams import match, paint


def _info() -> DetectorInfo:
    return DetectorInfo(name="fake", package="none", package_version=None, device="cpu",
                        models=[ModelInfo(role="detection", architecture="Fake", weights="none", trained_on="test",
                                          input_size=(360, 1100), labels=["player"])],
                        keep_threshold=0.15, classes=["player"])


def box(x: float) -> BoundingBox:
    return BoundingBox(x_min=x, y_min=100, x_max=x + 30, y_max=180)


def tracking_of(frames: list[list[Detection]], ids: list[list[int | None]]) -> PlayerTracking:
    """Each frame's people and their track IDs (``None``: on no track)."""
    observations, untracked = [], []
    for f, (people, track_ids) in enumerate(zip(frames, ids)):
        for d, t in zip(people, track_ids):
            if t is None:
                untracked.append(FrameDetection(frame_index=f, pts=f, time_s=f / 25, detection=d))
            else:
                observations.append(TrackObservation(track_id=t, frame_index=f, pts=f, time_s=f / 25, detection=d))
    observations.sort(key=lambda o: (o.frame_index, o.track_id))
    by_track: dict[int, list] = {}
    for o in observations:
        by_track.setdefault(o.track_id, []).append(o)
    tracks = [summarise(t, rows, rows[-1].frame_index - rows[0].frame_index + 1) for t, rows in sorted(by_track.items())]
    frames_info = [TrackedFrame(frame_index=f, pts=f, time_s=f / 25, detections=len(p),
                                tracked=sum(t is not None for t in i), camera_motion=True)
                   for f, (p, i) in enumerate(zip(frames, ids))]
    return PlayerTracking(created_at=datetime.now(timezone.utc), tracker=TrackerInfo(name="botsort", settings={}),
                          detector=_info(), width=1100, height=360, frames=frames_info, tracks=tracks,
                          observations=observations, untracked=untracked, elapsed_s=0)


def two_players(frames: int = 10, stray_at: int | None = 3) -> PlayerTracking:
    people = []
    ids = []
    for f in range(frames):
        here = [Detection(id="det_000", class_name="player", confidence=0.9, model_label="p", box=box(100 + f)),
                Detection(id="det_001", class_name="player", confidence=0.8, model_label="p", box=box(300 - f))]
        track_ids: list[int | None] = [1, 2]
        if f == stray_at:
            here.append(Detection(id="det_002", class_name="player", confidence=0.3, model_label="p", box=box(500)))
            track_ids.append(None)
        people.append(here)
        ids.append(track_ids)
    return tracking_of(people, ids)


def ids_of(tracking: PlayerTracking, detection_id: str) -> list[int | None]:
    """The track of ``detection_id`` in each frame (``None``: untracked)."""
    a = assignment(tracking)
    return [a.get((f.frame_index, detection_id)) for f in tracking.frames]


def test_assign_from_a_frame_on_swaps_the_rest_of_both_tracks() -> None:
    tracking = two_players()
    fixed = rebuild(tracking, apply(assignment(tracking), (5, "det_000"), "assign", 2, "forward"))
    assert ids_of(fixed, "det_000") == [1] * 5 + [2] * 5
    assert ids_of(fixed, "det_001") == [2] * 5 + [1] * 5
    assert [t.observations for t in fixed.tracks] == [10, 10]
    assert len(fixed.observations) == 20 and len(fixed.untracked) == 1
    # Swapping back restores the tracker's own assignment.
    again = apply(assignment(fixed), (5, "det_000"), "assign", 1, "forward")
    assert again == assignment(tracking)


def test_assign_in_one_frame_swaps_only_that_frame() -> None:
    tracking = two_players()
    fixed = rebuild(tracking, apply(assignment(tracking), (5, "det_000"), "assign", 2, "frame"))
    assert ids_of(fixed, "det_000") == [1] * 5 + [2] + [1] * 4
    assert ids_of(fixed, "det_001") == [2] * 5 + [1] + [2] * 4


def test_an_untracked_detection_takes_the_tracks_place_in_its_frame() -> None:
    tracking = two_players()
    assert [u.detection.id for u in tracking.untracked] == ["det_002"]
    fixed = rebuild(tracking, apply(assignment(tracking), (3, "det_002"), "assign", 1, "forward"))
    assert ids_of(fixed, "det_002")[3] == 1
    assert ids_of(fixed, "det_000") == [1, 1, 1, None, 1, 1, 1, 1, 1, 1]
    assert [(u.frame_index, u.detection.id) for u in fixed.untracked] == [(3, "det_000")]
    assert fixed.frames[3].tracked == 2


def test_a_new_track_takes_the_rest_of_its_track_and_remove_leaves_a_gap() -> None:
    tracking = two_players()
    split = rebuild(tracking, apply(assignment(tracking), (6, "det_000"), "new", 7, "forward"))
    assert ids_of(split, "det_000") == [1] * 6 + [7] * 4
    by_id = {t.track_id: t for t in split.tracks}
    assert (by_id[1].last_frame_index, by_id[7].first_frame_index, by_id[7].observations) == (5, 6, 4)
    gap = rebuild(tracking, apply(assignment(tracking), (4, "det_001"), "remove", None, "frame"))
    track = next(t for t in gap.tracks if t.track_id == 2)
    assert track.observations == 9 and track.missing_frames == 1
    gone = rebuild(tracking, apply(assignment(tracking), (4, "det_001"), "remove", None, "forward"))
    assert next(t for t in gone.tracks if t.track_id == 2).last_frame_index == 3


def test_corrections_that_cannot_be_made_or_change_nothing() -> None:
    a = assignment(two_players())
    with pytest.raises(CorrectionError):
        apply(a, (5, "det_000"), "assign", 9, "forward")
    with pytest.raises(CorrectionError):
        apply(a, (5, "det_000"), "new", 2, "forward")
    assert apply(a, (5, "det_000"), "assign", 1, "forward") == a
    assert apply(a, (3, "det_002"), "remove", None, "forward") == a


def test_teams_follow_the_detections_after_a_swap_is_undone() -> None:
    people = match()
    image = paint(people)
    detections = [d for d, _ in people]
    colours = TrackColours()
    before, after = list(range(1, 9)), [5, 2, 3, 4, 1, 6, 7, 8]  # tracks 1 and 5 swap people at frame 30
    for f in range(60):
        colours.observe(f, image, detections)
    swapped = tracking_of([detections] * 60, [before] * 30 + [after] * 30)
    teams = colours.classify_tracks(swapped, {"5": None}, fps=25.0)
    red, blue = teams.member("2").team, teams.member("6").team
    assert [s.team for s in teams.member("1").segments] == [red, blue]
    # Track 1 holds b0 from frame 30; put b0 back on track 5 from there on.
    fixed = rebuild(swapped, apply(assignment(swapped), (30, "b0"), "assign", 5, "forward"))
    assert ids_of(fixed, "r0") == [1] * 60 and ids_of(fixed, "b0") == [5] * 60
    rekeyed = rekey_tracks(teams, swapped, fixed)
    one = rekeyed.member("1")
    assert one.team == red and [s.team for s in one.segments] == [red] and not one.uncertain
    five = rekeyed.member("5")
    assert five.automatic_team == blue and five.source == "corrected" and five.team is None
    assert rekeyed.member("2") == teams.member("2")


def test_keypoints_follow_their_detection_to_its_new_track_or_off_tracks() -> None:
    tracking = two_players()
    record = TrackPoseRecord(
        incident_id="inc", created_at=datetime.now(timezone.utc), tracks_created_at=datetime.now(timezone.utc),
        pose_model=PoseModelInfo.model_construct(), every=1,
        poses=[TrackPose(track_id=o.track_id, frame_index=o.frame_index, points=[(float(o.frame_index), 0.0, 1.0)])
               for o in tracking.observations])  # an old record: no detection IDs
    swapped = rebuild(tracking, apply(assignment(tracking), (5, "det_000"), "assign", 2, "forward"))
    moved = rekey_poses(record, tracking, swapped)
    at = {(p.track_id, p.frame_index): p for p in moved.poses}
    assert at[(2, 7)].detection_id == "det_000" and at[(1, 7)].detection_id == "det_001"
    assert len(moved.poses) == 20 and not moved.untracked
    removed = rebuild(swapped, apply(assignment(swapped), (7, "det_000"), "remove", None, "frame"))
    off = rekey_poses(moved, swapped, removed)
    assert [(u.frame_index, u.detection_id) for u in off.untracked] == [(7, "det_000")]
    back = rekey_poses(off, removed, swapped)
    assert len(back.poses) == 20 and not back.untracked
