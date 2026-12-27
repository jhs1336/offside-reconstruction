"""Who touched the ball, and with what: players' feet and heads at a break.

A break in the ball's path (``trajectory``) is a touch when a player's
foot, head or body is at the contact point at that moment; a bounce, a
deflection off the post or a tracking error has nobody there. For every
person seen in the frames either side of the contact time, the pose
network's keypoints (``ground_positions.skeleton``: ankles, malleoli,
heel and toes of each foot; nose, eyes and ears for the head) give:

- **distance**: from the contact point to the nearest keypoint of each
  part (left foot, right foot, head), and to the box for the rest of the
  body, in **body heights** (the person's box height), so that it does not
  depend on the zoom; a ball touching a foot is about 0.06 body heights
  (its radius) from the foot's points, plus their error;
- **foot motion**: how far that foot moved over the frame before the
  contact (camera's motion removed, body heights per frame), and whether
  it moved the way the ball went (cosine with the ball's new velocity):
  a kick swings the foot towards where the ball goes; a ball rolling past
  a standing player does not;
- the **frame** in which a foot was nearest the detected ball (when it
  was detected around the contact): a second estimate of the contact
  frame, independent of the trajectory fit.

The person with the nearest part is the one who most likely touched the
ball. What is a touch is not decided here: ``scoring`` weighs these
numbers with the trajectory's.

Keypoints below ``min_confidence`` are not used; a foot in contact is
often blurred or hidden by the ball, so the threshold is lower than for
ground positions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..ground_positions.skeleton import FOOT_POINTS, INDEX

Part = str  # "left_foot" | "right_foot" | "head" | "body"

HEAD_POINTS = ("Nose", "L_Eye", "R_Eye", "L_Ear", "R_Ear")
PART_POINTS: dict[Part, tuple[int, ...]] = {
    "left_foot": tuple(INDEX[n] for n in FOOT_POINTS["left"]),
    "right_foot": tuple(INDEX[n] for n in FOOT_POINTS["right"]),
    "head": tuple(INDEX[n] for n in HEAD_POINTS),
}


@dataclass(frozen=True)
class InteractionSettings:
    min_confidence: float = 0.3
    #: Frames either side of the contact time searched for people.
    frames: int = 1
    #: Frames either side searched for the frame where a foot was nearest
    #: the detected ball.
    closest_frames: int = 3
    #: A person farther than this (body heights) from the contact point is
    #: not considered.
    max_distance: float = 1.0
    #: The box is grown by this share of its height for the body's distance,
    #: which is then counted this many body heights farther than it is.
    box_margin: float = 0.05
    body_penalty: float = 0.15


@dataclass
class PersonPose:
    """One person in one frame: their track (``None``: untracked), box
    ``x_min, y_min, x_max, y_max`` and keypoints ``(52, 3)`` (u, v, conf)."""

    track_id: int | None
    box: np.ndarray
    pose: np.ndarray | None
    #: The detector's role for them and its score, and their clothes'
    #: colours (``teams.colours``; ``None``: not looked at), for ``linking``.
    class_name: str = "person"
    score: float = 1.0
    look: np.ndarray | None = None
    swatch: np.ndarray | None = None


@dataclass
class Interaction:
    #: The person nearest the contact point (``None``: nobody near).
    track_id: int | None = None
    box: tuple[float, float, float, float] | None = None
    #: The frame they were found nearest in.
    frame: int | None = None
    part: Part | None = None
    #: Their nearest part's distance (body heights; ``inf``: nobody).
    distance: float = float("inf")
    distance_px: float = float("inf")
    #: The next nearest person's distance (body heights): small when two
    #: players are both at the ball (a tackle, a shielding player).
    second_distance: float = float("inf")
    #: The nearest foot's speed over the frame before contact (body
    #: heights per frame; NaN unknown) and its agreement with the ball's
    #: new direction (cosine, -1 to 1; NaN unknown).
    foot_speed: float = float("nan")
    foot_agreement: float = float("nan")
    #: Whether the contact point lies inside their box.
    inside_box: bool = False
    #: People within ``max_distance``.
    people_near: int = 0
    #: The frame in which a foot was nearest the detected ball, and that
    #: distance (body heights); ``None`` without detections there.
    closest_frame: int | None = None
    closest_distance: float = float("inf")
    body_height_px: float | None = None
    details: dict = field(default_factory=dict)

    def features(self) -> dict[str, float]:
        finite = lambda v, cap: float(min(v, cap)) if np.isfinite(v) else cap  # noqa: E731
        return {
            "distance": finite(self.distance, 2.0),
            "second_distance": finite(self.second_distance, 2.0),
            "foot_speed": self.foot_speed if np.isfinite(self.foot_speed) else 0.0,
            "foot_speed_known": float(np.isfinite(self.foot_speed)),
            "foot_agreement": self.foot_agreement if np.isfinite(self.foot_agreement) else 0.0,
            "inside_box": float(self.inside_box),
            "people_near": float(self.people_near),
            "is_foot": float(self.part in ("left_foot", "right_foot")),
            "is_head": float(self.part == "head"),
            "found": float(self.track_id is not None or np.isfinite(self.distance)),
        }


def _height(box: np.ndarray) -> float:
    return max(float(box[3] - box[1]), 1.0)


def part_distances(person: PersonPose, point: np.ndarray, s: InteractionSettings) -> dict[Part, float]:
    """Distance (pixels) from ``point`` to each part's nearest confident
    keypoint, and to the (slightly grown) box for ``body``."""
    out: dict[Part, float] = {}
    if person.pose is not None:
        for part, idx in PART_POINTS.items():
            pts = person.pose[list(idx)]
            ok = pts[:, 2] >= s.min_confidence
            if ok.any():
                out[part] = float(np.min(np.hypot(pts[ok, 0] - point[0], pts[ok, 1] - point[1])))
    x0, y0, x1, y1 = person.box
    m = s.box_margin * _height(person.box)
    dx = max(x0 - m - point[0], 0.0, point[0] - x1 - m)
    dy = max(y0 - m - point[1], 0.0, point[1] - y1 - m)
    out["body"] = float(np.hypot(dx, dy))
    return out


def _nearest_part(distances: dict[Part, float], height: float, s: InteractionSettings) -> tuple[Part, float]:
    """The part nearest the point and its distance (pixels). The box holds
    the feet and head too, so the rest of the body counts only when it is
    nearer than every named part by ``body_penalty`` body heights (a ball
    on the chest or thigh; or one passing in front of the player)."""
    named = {p: d for p, d in distances.items() if p != "body"}
    body = distances["body"] + s.body_penalty * height
    if named:
        part = min(named, key=named.get)
        if named[part] <= body:
            return part, named[part]
    return "body", body


def _match(previous: list[PersonPose], person: PersonPose) -> PersonPose | None:
    """The same person in the previous frame: by track ID, else by box overlap."""
    if person.track_id is not None:
        for p in previous:
            if p.track_id == person.track_id:
                return p
    best, best_iou = None, 0.3
    for p in previous:
        a, b = p.box, person.box
        iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = iw * ih
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        iou = inter / union if union > 0 else 0.0
        if iou > best_iou:
            best, best_iou = p, iou
    return best


def _foot_motion(person: PersonPose, previous: PersonPose | None, part: Part, warp: np.ndarray | None,
                 direction: np.ndarray, s: InteractionSettings) -> tuple[float, float]:
    """The foot's displacement from the previous frame (camera's motion
    removed), in body heights, and its cosine with ``direction``."""
    if previous is None or person.pose is None or previous.pose is None or part not in ("left_foot", "right_foot"):
        return float("nan"), float("nan")
    idx = list(PART_POINTS[part])
    now, before = person.pose[idx], previous.pose[idx]
    ok = (now[:, 2] >= s.min_confidence) & (before[:, 2] >= s.min_confidence)
    if not ok.any():
        return float("nan"), float("nan")
    a = before[ok, :2]
    if warp is not None:
        a = a @ np.asarray(warp)[:, :2].T + np.asarray(warp)[:, 2]
    move = (now[ok, :2] - a).mean(axis=0)
    speed = float(np.hypot(*move)) / _height(person.box)
    norm = float(np.hypot(*direction))
    if norm < 1e-6 or np.hypot(*move) < 1e-6:
        return speed, float("nan")
    return speed, float(np.dot(move, direction) / (np.hypot(*move) * norm))


def interact(time: float, point: tuple[float, float], velocity_out: tuple[float, float],
             people: dict[int, list[PersonPose]], warps: dict[int, np.ndarray | None] | None = None,
             ball: dict[int, tuple[float, float]] | None = None,
             settings: InteractionSettings | None = None) -> Interaction:
    """The person and part nearest a contact at ``time`` (frames) at
    ``point`` (pixels of the frame nearest ``time``), with the ball leaving
    at ``velocity_out``. ``people``: frame -> people in it; ``warps``:
    frame -> camera's motion from the previous frame; ``ball``: frame ->
    the detected ball's centre (detections only)."""
    s = settings or InteractionSettings()
    warps = warps or {}
    contact = np.asarray(point, float)
    direction = np.asarray(velocity_out, float)
    centre = int(np.floor(time + 0.5))
    frames = [f for f in range(centre - s.frames, centre + s.frames + 1) if f in people]
    best = Interaction()
    per_person: dict[object, float] = {}
    for f in frames:
        for i, person in enumerate(people[f]):
            h = _height(person.box)
            distances = part_distances(person, contact, s)
            part, d_px = _nearest_part(distances, h, s)
            d = d_px / h
            if d > s.max_distance:
                continue
            key = person.track_id if person.track_id is not None else ("untracked", f, i)
            per_person[key] = min(per_person.get(key, np.inf), d)
            # Prefer the frames nearest the contact time on ties.
            if d < best.distance - 1e-9 or (abs(d - best.distance) <= 1e-9 and abs(f - time) < abs((best.frame or 0) - time)):
                speed, agreement = _foot_motion(person, _match(people.get(f - 1, []), person), part,
                                                warps.get(f), direction, s)
                x0, y0, x1, y1 = person.box
                best = Interaction(
                    track_id=person.track_id, box=(float(x0), float(y0), float(x1), float(y1)), frame=f, part=part,
                    distance=d, distance_px=d_px, foot_speed=speed, foot_agreement=agreement,
                    inside_box=bool(x0 <= contact[0] <= x1 and y0 <= contact[1] <= y1), body_height_px=h,
                    details={p: round(v / h, 3) for p, v in distances.items()})
    if np.isfinite(best.distance):
        nearest_key = min(per_person, key=per_person.get)
        others = [v for k, v in per_person.items() if k != nearest_key]
        best.second_distance = min(others) if others else float("inf")
        best.people_near = len(per_person)
    if ball:
        best.closest_frame, best.closest_distance = _closest_frame(centre, best, people, ball, s)
    return best


def _closest_frame(centre: int, best: Interaction, people: dict[int, list[PersonPose]],
                   ball: dict[int, tuple[float, float]], s: InteractionSettings) -> tuple[int | None, float]:
    """The frame near ``centre`` where the toucher's foot (or anyone's, when
    nobody was found) was nearest the detected ball."""
    out, out_d = None, float("inf")
    for f in range(centre - s.closest_frames, centre + s.closest_frames + 1):
        if f not in ball or f not in people:
            continue
        b = np.asarray(ball[f], float)
        for person in people[f]:
            if best.track_id is not None and person.track_id != best.track_id:
                continue
            distances = part_distances(person, b, s)
            feet = [distances[p] for p in ("left_foot", "right_foot", "head") if p in distances]
            if not feet:
                continue
            d = min(feet) / _height(person.box)
            if d < out_d - 1e-9:
                out, out_d = f, d
    return out, out_d
