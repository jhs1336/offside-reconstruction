"""A fitted skeleton as a mesh: a mannequin of rods and balls.

Approach B fits joints, not a body surface, so it is drawn as what it
measured: a rod for each bone and a ball at each joint, the head a ball
too. Every person's mannequin has the same vertices and triangles in the
same order (all 26 joints always have a position), so the meshes share
one triangle list in the glTF file (``glb.write_glb``) and the web viewer
draws them as it draws approach A's bodies.

**Uncertain pieces are thin.** A joint is *uncertain* when no frame of
the window saw it (``prior``), when it is more than ``UNCERTAIN_M`` from
where it is in a plausible alternative solution, or when its spread
relative to the pelvis is more than that. Its ball, and every rod that
reaches it, is drawn at ``THIN`` of its width: the mannequin shows the
shape where it was measured and only a wire where it is a guess.
"""

from __future__ import annotations

import numpy as np

from backend.vision.pose.landmarks import INDEX

UNCERTAIN_M = 0.15
THIN = 0.3
_SIDES = 10

#: ``(a, b, radius m)`` for a person 1.80 m tall; ``head`` is the head's centre.
RODS: tuple[tuple[str, str, float], ...] = (
    ("neck", "pelvis", 0.11), ("left_shoulder", "right_shoulder", 0.06), ("left_hip", "right_hip", 0.07),
    ("neck", "head", 0.045),
    *((f"{s}_{a}", f"{s}_{b}", r) for s in ("left", "right") for a, b, r in (
        ("shoulder", "elbow", 0.045), ("elbow", "wrist", 0.035), ("hip", "knee", 0.07), ("knee", "ankle", 0.05),
        ("ankle", "heel", 0.03), ("heel", "big_toe", 0.03), ("ankle", "big_toe", 0.03),
        ("heel", "small_toe", 0.025), ("big_toe", "small_toe", 0.02))),
)
HEAD_RADIUS = 0.1
#: Balls at the joints the rods meet (the face's points are inside the head).
BALLS: tuple[str, ...] = tuple(dict.fromkeys(n for a, b, _ in RODS for n in (a, b) if n != "head"))


def _unit_sphere(rings: int = 5, segments: int = 10) -> tuple[np.ndarray, np.ndarray]:
    verts = [(0.0, 1.0, 0.0)]
    for i in range(1, rings):
        phi = np.pi * i / rings
        for k in range(segments):
            th = 2 * np.pi * k / segments
            verts.append((np.sin(phi) * np.cos(th), np.cos(phi), np.sin(phi) * np.sin(th)))
    verts.append((0.0, -1.0, 0.0))
    faces = []
    last = len(verts) - 1
    for k in range(segments):
        faces.append((0, 1 + (k + 1) % segments, 1 + k))
    for i in range(rings - 2):
        a, b = 1 + i * segments, 1 + (i + 1) * segments
        for k in range(segments):
            k1 = (k + 1) % segments
            faces += [(a + k, a + k1, b + k), (a + k1, b + k1, b + k)]
    base = 1 + (rings - 2) * segments
    for k in range(segments):
        faces.append((base + k, base + (k + 1) % segments, last))
    return np.array(verts), np.array(faces, np.int64)


_SPHERE_V, _SPHERE_F = _unit_sphere()


def _ring_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.linalg.norm(axis)
    d = axis / n if n > 1e-9 else np.array([0.0, 1.0, 0.0])
    helper = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    u = np.cross(d, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(d, u)


def faces() -> np.ndarray:
    """The shared triangle list."""
    out, offset = [], 0
    for _ in RODS:
        for k in range(_SIDES):
            k1 = (k + 1) % _SIDES
            a0, a1, b0, b1 = offset + k, offset + k1, offset + _SIDES + k, offset + _SIDES + k1
            out += [(a0, b0, a1), (a1, b0, b1)]
        offset += 2 * _SIDES
    for _ in range(len(BALLS) + 1):
        out += (_SPHERE_F + offset).tolist()
        offset += len(_SPHERE_V)
    return np.array(out, np.int64)


def uncertain(evidence: list[str], ambiguity_m: np.ndarray, pose_sigma_m: np.ndarray) -> np.ndarray:
    """Per canonical joint: drawn thin (see the module docstring)."""
    sig = np.nan_to_num(np.asarray(pose_sigma_m, np.float64), nan=np.inf)
    return (np.array([e == "prior" for e in evidence]) | (np.asarray(ambiguity_m) > UNCERTAIN_M)
            | (sig > UNCERTAIN_M))


def vertices(joints: np.ndarray, thin: np.ndarray, stature_m: float) -> np.ndarray:
    """The mannequin's vertices ``(V, 3)`` for canonical joints ``(26, 3)``."""
    joints = np.asarray(joints, np.float64)
    scale = stature_m / 1.8
    head = (joints[INDEX["left_ear"]] + joints[INDEX["right_ear"]] + joints[INDEX["head_top"]]) / 3
    head_thin = bool(thin[INDEX["head_top"]] and thin[INDEX["left_ear"]] and thin[INDEX["right_ear"]])

    def point(n: str) -> tuple[np.ndarray, bool]:
        return (head, head_thin) if n == "head" else (joints[INDEX[n]], bool(thin[INDEX[n]]))

    out = []
    widest: dict[str, float] = {}
    angles = 2 * np.pi * np.arange(_SIDES) / _SIDES
    for a, b, r in RODS:
        pa, ta = point(a)
        pb, tb = point(b)
        rad = r * scale * (THIN if (ta or tb) else 1.0)
        for n, t in ((a, ta), (b, tb)):
            widest[n] = max(widest.get(n, 0.0), r * scale * (THIN if t else 1.0))
        u, w = _ring_basis(pb - pa)
        ring = rad * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * w)
        out += [pa + ring, pb + ring]
    for n in BALLS:
        out.append(joints[INDEX[n]] + _SPHERE_V * widest[n] * 1.05)
    out.append(head + _SPHERE_V * HEAD_RADIUS * scale * (THIN if head_thin else 1.0))
    return np.concatenate(out)


def vertex_parts():
    """Which joints each vertex of a mannequin belongs to (``parts.VertexParts``):
    a rod's rings are its two joints, a ball its joint, the head the head top
    and the ears."""
    from ..parts import VertexParts

    def index(n: str) -> int:
        return INDEX["head_top"] if n == "head" else INDEX[n]

    a, b, t = [], [], []
    for p, q, _ in RODS:
        for end in (0.0, 1.0):
            a += [index(p)] * _SIDES
            b += [index(q)] * _SIDES
            t += [end] * _SIDES
    for n in BALLS:
        a += [INDEX[n]] * len(_SPHERE_V)
        b += [INDEX[n]] * len(_SPHERE_V)
        t += [0.0] * len(_SPHERE_V)
    # The head ball: between the head top and the ears' middle (the left ear stands for both).
    a += [INDEX["head_top"]] * len(_SPHERE_V)
    b += [INDEX["left_ear"]] * len(_SPHERE_V)
    t += [0.5] * len(_SPHERE_V)
    return VertexParts(a=np.array(a), b=np.array(b), t=np.array(t, np.float64))
