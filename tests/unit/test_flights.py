"""Jumps read from gravity: found through hidden feet, told from someone else's
keypoints and from a drifting camera, and kept as doubt when they are not sure."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from backend.api.selection import maybe_in_the_air
from backend.vision.calibration.camera_model.camera import look_at
from backend.vision.ground_positions.flights import GRAVITY, covered, jitter, over_someone
from backend.vision.ground_positions.networks import RTMPOSE, NETWORKS
from backend.vision.ground_positions.projection import GroundProjector
from backend.vision.ground_positions.skeleton import FOOT_POINTS, INDEX, KEYPOINTS
from backend.vision.ground_positions.track import TrackInput, locate_track, locate_tracks, to_models

FPS = 25
NET = NETWORKS[RTMPOSE]
FEET = [INDEX[n] for names in FOOT_POINTS.values() for n in names]


def _camera(tilt: float = 0.0):
    return look_at(np.array([52.5, 16.0, 95.0]), np.array([52.5, tilt, 34.0]), 3400.0, 1920, 1080)


def _person(camera, place, up=0.0, seen=0.9, noise=0.0, rng=None):
    """Keypoints and box of someone standing over ``place``, everything ``up`` m."""
    points = np.zeros((len(KEYPOINTS), 3))
    at = {"L_Hip": (-0.12, 0.85), "R_Hip": (0.12, 0.85), "L_Shoulder": (-0.18, 1.4), "R_Shoulder": (0.18, 1.4), "Nose": (0.0, 1.65)}
    for side, across in (("left", -0.12), ("right", 0.12)):
        at |= {n: (across, NET.contact.flat_height_m[n]) for n in FOOT_POINTS[side]}
    for name, (across, height) in at.items():
        points[INDEX[name], :2] = camera.project(np.array([[place[0] + across, height + up, place[1]]]))[0][0]
        points[INDEX[name], 2] = seen
    if noise:
        points[:, :2] += rng.normal(0, noise, (len(points), 2)) * (points[:, 2:] > 0)
    used = points[points[:, 2] > 0, :2]
    box = np.array([*(used.min(axis=0) - [6, 8]), *(used.max(axis=0) + [6, 4])])
    return points, box


def _track(ups, places=None, track_id=1, cameras=None, noise=0.8, seed=0, mixed=False):
    rng, out = np.random.default_rng(seed), []
    for i, up in enumerate(ups):
        camera = cameras[i] if cameras is not None else _camera()
        place = places[i] if places is not None else np.array([48.0 + 0.08 * i, 36.0])
        points, box = _person(camera, place, up, noise=noise, rng=rng)
        out.append(TrackInput(track_id, i, i / FPS, box, points, GroundProjector.of_camera(_camera()), key=f"{track_id}_{i}",
                              hidden=np.zeros(len(points), bool), mixed=mixed))
    return out


def _jump(height, at=1.2, frames=60):
    half = np.sqrt(2 * height / GRAVITY)
    t = np.arange(frames) / FPS
    return np.maximum(height - GRAVITY / 2 * (t - at) ** 2, 0.0) * (np.abs(t - at) < half)


def _locate(track):
    return locate_track(track, NET.contact, NET.temporal)


@pytest.mark.parametrize("height", [0.35, 0.5, 0.7])
def test_a_jump_is_found_and_the_place_under_it_kept(height):
    r = _locate(_track(_jump(height)))
    assert len(r.flights) == 1 and r.chance[30] > 0.95 and r.airborne[30]
    assert r.flights[0].rise_m == pytest.approx(height, abs=0.12)
    assert r.pitch[30] == pytest.approx([48.0 + 0.08 * 30, 36.0], abs=0.3)
    # Read off the pitch the feet are metres further away.
    assert np.linalg.norm(r.shift[30]) == pytest.approx(height * 61 / 16, rel=0.3)
    assert r.low[30] == pytest.approx(height, abs=0.1)


def test_a_jump_is_found_though_the_feet_are_not_seen():
    track = _track(_jump(0.5))
    for o in track[18:44]:
        o.points[FEET, 2] = 0.0
    r = _locate(track)
    assert len(r.flights) == 1 and r.airborne[30] and r.low[30] > 0.35


def test_running_and_crouching_are_no_jumps():
    # A sprint away from the camera and back, 7 m/s with hard turns, and a crouch.
    t = np.arange(75) / FPS
    places = np.column_stack([48.0 + 2 * t, 36.0 - 3.5 * np.sin(2 * t)])
    assert not _locate(_track(np.zeros(75), places)).flights
    crouch = _track(np.zeros(60))
    for i, o in enumerate(crouch):
        low = 0.35 * np.exp(-((i - 30) / 6) ** 2)
        for name in ("L_Hip", "R_Hip", "L_Shoulder", "R_Shoulder"):
            o.points[INDEX[name], 1] += low * 55  # about 55 px a metre
    assert not _locate(crouch).flights


def test_someone_elses_points_for_a_few_frames_are_no_jump():
    # Over another player, the network gives this one the other's body, 1.6 m
    # behind: it steps there in one frame, stays, and steps back.
    track = _track(np.zeros(60), mixed=True)
    theirs = _track(np.zeros(60), [np.array([48.0 + 0.08 * i, 34.4]) for i in range(60)], mixed=True)
    for i in range(26, 34):
        track[i] = replace(track[i], points=theirs[i].points)
    r = _locate(track)
    assert not r.flights and r.chance.max() < 0.5


def test_what_everyone_in_view_does_is_the_cameras():
    # The camera looks a little further down for a third of a second, unknown to
    # its calibration: all six people seem to rise.
    ups = _jump(0.4)
    cameras = [_camera(-u) for u in ups]
    people = [_track(np.zeros(60), [np.array([44.0 + 2.5 * k + 0.05 * i, 33.0 + k]) for i in range(60)], k, cameras, seed=k)
              for k in range(6)]
    alone = _locate(people[2])
    assert alone.flights  # by itself it does look like a jump
    together = locate_tracks([o for p in people for o in p], NET.contact, NET.temporal)
    assert not any(r.flights for r in together.values())
    # One who really jumps among people who stand is still found.
    still = [_track(np.zeros(60), [np.array([44.0 + 2.5 * k + 0.05 * i, 33.0 + k]) for i in range(60)], k, seed=k) for k in range(5)]
    found = locate_tracks([o for p in [*still, _track(_jump(0.5), track_id=9)] for o in p], NET.contact, NET.temporal)
    assert [k for k, r in found.items() if r.flights] == [9]


def test_a_jump_that_is_not_sure_widens_where_they_stand():
    r = _locate(_track(_jump(0.27), noise=1.6, seed=4))
    i = int(np.argmin(np.abs(r.chance - 0.5)))
    assert 0.02 < r.chance[i] < 0.98
    worst = float(np.sqrt(np.linalg.eigvalsh(r.cov[i]).max()))
    p, shift = r.chance[i], np.linalg.norm(r.shift[i])
    assert worst >= np.sqrt(p * (1 - p)) * shift
    position = next(q.position for q in to_models({1: r})[0] if q.frame_index == i)
    assert position.airborne_probability == pytest.approx(p, abs=1e-3)
    assert position.airborne_shift_m == pytest.approx(tuple(r.shift[i]))


def test_the_incident_frames_place_takes_the_same_doubt():
    r = _locate(_track(_jump(0.27), noise=1.6, seed=4))
    i = int(np.argmin(np.abs(r.chance - 0.5)))
    tracked = next(q.position for q in to_models({1: r})[0] if q.frame_index == i)
    covariance, worst = maybe_in_the_air(((0.01, 0.0), (0.0, 0.01)), tracked)
    assert worst > 0.1 and covariance[1][1] > covariance[0][0]  # along the view


def test_who_covers_whom():
    boxes = np.array([[100, 100, 150, 220], [130, 110, 180, 240], [400, 100, 450, 220]], float)
    points = np.zeros((3, len(KEYPOINTS), 3))
    for k, box in enumerate(boxes):
        points[k, :, :2] = [(box[0] + box[2]) / 2 + 12, (box[1] + box[3]) / 2]
    # The second stands nearer the camera, over the first: it hides the first's points.
    hidden = covered(boxes, points)
    assert hidden[0].all() and not hidden[1].any() and not hidden[2].any()
    points[1, :, 0] = 140  # its own points are over the first's box: either may be given the other's
    assert over_someone(boxes, points).tolist() == [True, True, False]


def test_jitter_is_small_on_a_smooth_path_and_large_between_two_people():
    t = np.arange(30) / FPS
    smooth = 60 + 3 * t + 4 * t ** 2
    assert np.nanmax(jitter(t, smooth)) < 0.02
    assert np.nanmin(jitter(t, smooth + 2.0 * (np.arange(30) % 2))[5:25]) > 0.8
