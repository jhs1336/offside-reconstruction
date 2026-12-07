"""Whether a world scene hangs together: each rule of
``backend.vision.world.coherence`` on a hand-made scene."""

from __future__ import annotations

from backend.vision.calibration.models import PitchDimensions
from backend.vision.world.coherence import check_scene
from backend.vision.world.models import (
    GroundProjection,
    RootAlignment,
    WorldBody,
    WorldFoot,
    WorldJoint,
    WorldObject,
    WorldScene,
)


def _person(key, x, z, *, airborne=None, feet=None, stature=None, offset=None, joints=()):
    body = None
    if stature is not None:
        body = WorldBody(approach="hybrid", mesh=key, source_frame="body_model", to_world=None, stature_m=stature)
    foot_list = [WorldFoot(side=s, position_m=(x, h, z), height_m=h, on_ground=h < 0.05)
                 for s, h in zip(("left", "right"), feet or ())]
    return WorldObject(
        key=key, kind="person", image=(0.0, 0.0), source_frame="image", method="feet" if body is None else "body",
        alignment=RootAlignment(root="feet" if body else "ground_contact", before_m=(x, 0.0, z),
                                target_pitch_m=(x, z), offset_m=offset, mode="kept" if body else "exact"),
        position_m=(x, min(feet) if feet else 0.0, z), pitch_m=(x, z), height_m=0.0, body=body,
        ground=GroundProjection(pitch_m=(x, z), image=None, method="feet", airborne=airborne),
        feet=foot_list, pose=[WorldJoint(name=n, position_m=p) for n, p in joints])


def _ball(height):
    return WorldObject(key="ball", kind="ball", image=(0.0, 0.0), source_frame="image", method="ground_plane",
                       alignment=RootAlignment(root="centre", before_m=(50.0, height, 30.0), target_pitch_m=None,
                                               offset_m=None, mode="exact"),
                       position_m=(50.0, height, 30.0), pitch_m=(50.0, 30.0), height_m=height)


def _scene(*objects):
    return WorldScene(dimensions=PitchDimensions(), projection="camera", objects=list(objects))


def _kinds(scene):
    return {(c.kind, tuple(c.keys)) for c in check_scene(scene)}


def test_a_plausible_scene_has_no_checks() -> None:
    scene = _scene(_person("a", 30, 30, feet=(0.0, 0.12), stature=1.8, offset=0.2),
                   _person("b", 31, 30), _ball(0.11))
    assert check_scene(scene) == []


def test_people_inside_each_other() -> None:
    assert ("overlap", ("a", "b")) in _kinds(_scene(_person("a", 30, 30), _person("b", 30.2, 30)))
    # One of them in the air (a header over someone): not an overlap.
    assert _kinds(_scene(_person("a", 30, 30, airborne=True), _person("b", 30.2, 30))) == set()


def test_off_the_pitch() -> None:
    assert ("off_pitch", ("a",)) in _kinds(_scene(_person("a", -7.5, 30)))
    # An assistant referee on the touchline is not.
    assert _kinds(_scene(_person("a", 40, 69.5))) == set()


def test_body_rules() -> None:
    sunk = _person("a", 30, 30, feet=(0.0, 0.0), stature=1.8, joints=[("left_toe", (30, -0.12, 30))])
    floating = _person("b", 40, 30, feet=(0.5, 0.6), stature=1.8)
    jumping = _person("c", 50, 30, feet=(0.5, 0.6), stature=1.8, airborne=True)
    tiny = _person("d", 60, 30, feet=(0.0, 0.0), stature=1.2)
    elsewhere = _person("e", 70, 30, feet=(0.0, 0.0), stature=1.8, offset=2.5)
    kinds = _kinds(_scene(sunk, floating, jumping, tiny, elsewhere))
    assert kinds == {("below_ground", ("a",)), ("floating", ("b",)), ("stature", ("d",)), ("body_offset", ("e",))}


def test_ball_and_warnings_first() -> None:
    checks = check_scene(_scene(_ball(15.0), _person("a", 30, 30), _person("b", 30.1, 30)))
    assert [c.kind for c in checks] == ["overlap", "ball_height"]
    assert all(c.severity == "warning" for c in checks)
