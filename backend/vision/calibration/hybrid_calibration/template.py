"""Template markings as the fit sees them, and image distances to them.

Each ground line class of the semantic vocabulary becomes a primitive in
pitch metres: a straight edge between two points, or a circle (or arc of
one) with a centre, a radius and an angle range. Under a homography ``H``
(pitch to image) a straight edge maps to a straight image line and a circle
to a conic; :func:`distances` gives, for image points, the signed
perpendicular distance in pixels to the mapped primitive, the mapped
primitive's normal there, and whether the point lies within the primitive's
extent (between the edge's ends, or within the arc).

For circles the distance is first order: the radial error on the pitch
divided by how fast that radius changes per image pixel. It is exact on the
curve and accurate to well under a pixel within the few pixels the fit
works in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..models import PitchDimensions
from ..pitch_model import DEFAULT_PITCH, markings, penalty_arc_half_angle
from ..semantic_markings.classes import LINE_CLASSES


@dataclass(frozen=True)
class Primitive:
    class_id: str
    kind: str  # "line" or "circle"
    #: Straight edge: its two ends, pitch metres.
    a: tuple[float, float] = (0.0, 0.0)
    b: tuple[float, float] = (0.0, 0.0)
    #: Circle: centre, radius and the angle range ``[start, end]`` it covers
    #: (radians, measured from +x towards +z, ``end - start <= 2 pi``).
    centre: tuple[float, float] = (0.0, 0.0)
    radius: float = 0.0
    start: float = 0.0
    end: float = 2 * math.pi

    @property
    def length_m(self) -> float:
        if self.kind == "line":
            return math.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1])
        return self.radius * (self.end - self.start)

    def samples(self, step_m: float = 0.5) -> np.ndarray:
        """Points along the primitive, pitch metres."""
        n = max(2, int(math.ceil(self.length_m / step_m)) + 1)
        t = np.linspace(0.0, 1.0, n)
        if self.kind == "line":
            a, b = np.array(self.a), np.array(self.b)
            return a + t[:, None] * (b - a)
        angle = self.start + t * (self.end - self.start)
        return np.column_stack([self.centre[0] + self.radius * np.cos(angle),
                                self.centre[1] + self.radius * np.sin(angle)])


@lru_cache(maxsize=64)
def primitives(dims: PitchDimensions = DEFAULT_PITCH) -> dict[str, Primitive]:
    """Line class ID -> primitive, for every class painted on the ground."""
    out: dict[str, Primitive] = {}
    half = penalty_arc_half_angle(dims)
    polylines = {m.id: m.points for m in markings(dims)}
    for cls in LINE_CLASSES:
        if cls.marking_id is None:
            continue
        if cls.kind == "straight":
            a, b = polylines[cls.marking_id][cls.edge:cls.edge + 2]
            out[cls.id] = Primitive(cls.id, "line", a=tuple(a), b=tuple(b))
        elif cls.marking_id == "centre_circle":
            out[cls.id] = Primitive(cls.id, "circle", centre=(dims.length / 2, dims.width / 2),
                                    radius=dims.centre_circle_radius)
        else:
            left = cls.marking_id.endswith("left")
            spot = dims.penalty_spot_distance if left else dims.length - dims.penalty_spot_distance
            facing = 0.0 if left else math.pi
            out[cls.id] = Primitive(cls.id, "circle", centre=(spot, dims.width / 2),
                                    radius=dims.centre_circle_radius, start=facing - half, end=facing + half)
    return out


def _homogeneous(points: np.ndarray) -> np.ndarray:
    return np.column_stack([points, np.ones(len(points))])


def inverse(h: np.ndarray) -> np.ndarray | None:
    """``inv(h)``, or ``None`` when ``h`` is singular or not finite."""
    if not np.all(np.isfinite(h)):
        return None
    try:
        out = np.linalg.inv(h)
    except np.linalg.LinAlgError:
        return None
    return out if np.all(np.isfinite(out)) else None


def to_pitch(h: np.ndarray, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Image points to pitch metres through ``inv(h)``, and a mask of those
    in front of the camera (positive projective depth under ``h``). A
    singular ``h`` puts every point behind the camera."""
    h_inv = inverse(h)
    if h_inv is None:
        return np.full((len(image), 2), np.nan), np.zeros(len(image), dtype=bool)
    q = _homogeneous(image) @ h_inv.T
    with np.errstate(divide="ignore", invalid="ignore"):
        pitch = q[:, :2] / q[:, 2:3]
        depth = _homogeneous(pitch) @ h[2]
    return pitch, np.isfinite(depth) & (depth > 0)


def jacobians(h: np.ndarray, pitch: np.ndarray) -> np.ndarray:
    """``(n, 2, 2)`` derivative of the image position with respect to the
    pitch position, at each pitch point."""
    hom = _homogeneous(pitch) @ h.T
    w = hom[:, 2]
    u, v = hom[:, 0] / w, hom[:, 1] / w
    j = np.empty((len(pitch), 2, 2))
    j[:, 0, 0] = (h[0, 0] - u * h[2, 0]) / w
    j[:, 0, 1] = (h[0, 1] - u * h[2, 1]) / w
    j[:, 1, 0] = (h[1, 0] - v * h[2, 0]) / w
    j[:, 1, 1] = (h[1, 1] - v * h[2, 1]) / w
    return j


def _angle_inside(angle: np.ndarray, start: float, end: float, margin: float) -> np.ndarray:
    if end - start >= 2 * math.pi - 1e-9:
        return np.ones(angle.shape, dtype=bool)
    rel = np.mod(angle - (start - margin), 2 * math.pi)
    return rel <= (end - start) + 2 * margin


def distances(h: np.ndarray, prim: Primitive, image: np.ndarray, margin_m: float = 1.0,
              pitch: np.ndarray | None = None, front: np.ndarray | None = None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Signed distance (px), unit image normal ``(n, 2)`` and in-extent mask
    for image points against ``prim`` mapped by ``h`` (pitch to image).

    ``margin_m`` extends the extent past each end of an edge or arc.
    ``pitch``/``front`` may be passed when the points were already mapped
    with :func:`to_pitch`.
    """
    if pitch is None or front is None:
        pitch, front = to_pitch(h, image)
    n = len(image)
    if prim.kind == "line":
        a, b = np.array(prim.a), np.array(prim.b)
        line = np.cross([*a, 1.0], [*b, 1.0])
        h_inv = inverse(h)
        if h_inv is None:
            return np.full(n, np.inf), np.zeros((n, 2)), np.zeros(n, dtype=bool)
        l_img = h_inv.T @ line
        norm = math.hypot(l_img[0], l_img[1])
        if norm < 1e-15:
            return np.full(n, np.inf), np.zeros((n, 2)), np.zeros(n, dtype=bool)
        dist = (_homogeneous(image) @ l_img) / norm
        normal = np.broadcast_to(l_img[:2] / norm, (n, 2))
        d = b - a
        length2 = float(d @ d)
        with np.errstate(invalid="ignore"):
            t = ((pitch - a) @ d) / length2
        m = margin_m / math.sqrt(length2)
        inside = front & (t >= -m) & (t <= 1 + m)
        return dist, normal, inside
    c = np.array(prim.centre)
    delta = pitch - c
    rho = np.hypot(delta[:, 0], delta[:, 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        radial = delta / rho[:, None]
        j = jacobians(h, pitch)
        # Gradient of the pitch radius with respect to the image position:
        # J^-T times the radial unit vector.
        grad = np.linalg.solve(np.transpose(j, (0, 2, 1)), radial[..., None])[..., 0]
        gnorm = np.hypot(grad[:, 0], grad[:, 1])
        dist = (rho - prim.radius) / gnorm
        normal = grad / gnorm[:, None]
    angle = np.arctan2(delta[:, 1], delta[:, 0])
    inside = front & np.isfinite(dist) & _angle_inside(angle, prim.start, prim.end, margin_m / prim.radius)
    return dist, normal, inside


def project(h: np.ndarray, pitch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pitch points to image pixels, and a mask of those in front of the camera."""
    hom = _homogeneous(pitch) @ h.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return hom[:, :2] / hom[:, 2:3], hom[:, 2] > 0


@dataclass(frozen=True)
class TemplateBasis:
    """Template geometry as affine functions of the pitch length and width.

    Every template coordinate is ``value0 + dL * d_length + dW * d_width``
    (the markings scale with the pitch size only through the touchlines,
    goal lines, halfway line and centring), so the fit can treat length and
    width as parameters without rebuilding the template.
    """

    base: PitchDimensions
    line_ids: tuple[str, ...]
    #: Straight edges' end points ``a`` and ``b``: value and change per metre
    #: of length and of width, each ``(n, 2)``.
    a: tuple[np.ndarray, np.ndarray, np.ndarray]
    b: tuple[np.ndarray, np.ndarray, np.ndarray]
    circle_ids: tuple[str, ...]
    centre: tuple[np.ndarray, np.ndarray, np.ndarray]
    radius: np.ndarray
    landmark_ids: tuple[str, ...]
    landmark: tuple[np.ndarray, np.ndarray, np.ndarray]

    @staticmethod
    def _at(parts: tuple[np.ndarray, np.ndarray, np.ndarray], dl: float, dw: float) -> np.ndarray:
        return parts[0] + dl * parts[1] + dw * parts[2]

    def lines(self, dl: float = 0.0, dw: float = 0.0) -> np.ndarray:
        """``(n, 3)`` unit-norm homogeneous pitch lines of the straight edges."""
        a, b = self._at(self.a, dl, dw), self._at(self.b, dl, dw)
        out = np.cross(np.column_stack([a, np.ones(len(a))]), np.column_stack([b, np.ones(len(b))]))
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def centres(self, dl: float = 0.0, dw: float = 0.0) -> np.ndarray:
        return self._at(self.centre, dl, dw)

    def landmarks(self, dl: float = 0.0, dw: float = 0.0) -> np.ndarray:
        return self._at(self.landmark, dl, dw)

    def dimensions(self, dl: float = 0.0, dw: float = 0.0) -> PitchDimensions:
        if dl == 0 and dw == 0:
            return self.base
        return self.base.model_copy(update={"length": self.base.length + dl, "width": self.base.width + dw})


@lru_cache(maxsize=64)
def basis(dims: PitchDimensions = DEFAULT_PITCH) -> TemplateBasis:
    from ..pitch_model import landmark_map

    longer = dims.model_copy(update={"length": dims.length + 1.0})
    wider = dims.model_copy(update={"width": dims.width + 1.0})
    sets = [primitives(d) for d in (dims, longer, wider)]
    straight = tuple(k for k, p in sets[0].items() if p.kind == "line")
    round_ = tuple(k for k, p in sets[0].items() if p.kind == "circle")

    def parts(values: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return values[0], values[1] - values[0], values[2] - values[0]

    a = parts([np.array([s[k].a for k in straight]) for s in sets])
    b = parts([np.array([s[k].b for k in straight]) for s in sets])
    centre = parts([np.array([s[k].centre for k in round_]).reshape(-1, 2) for s in sets])
    maps = [landmark_map(d) for d in (dims, longer, wider)]
    ids = tuple(maps[0])
    landmark = parts([np.array([(m[i].x, m[i].z) for i in ids]) for m in maps])
    radius = np.array([sets[0][k].radius for k in round_])
    return TemplateBasis(dims, straight, a, b, round_, centre, radius, ids, landmark)
