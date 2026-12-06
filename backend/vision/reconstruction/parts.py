"""Which body part each vertex of a mesh belongs to, so a mesh can be
coloured by its landmarks' confidence (``confidence``).

A vertex belongs to a segment between two canonical landmarks, at a place
``t`` along it (0 at the first, 1 at the second), and takes
``(1 - t) * c_a + t * c_b`` of their confidences: a shin fades from a
confident knee to a hidden ankle.

- **Body model meshes** (approaches A and C): every MHR mesh has the same
  vertices, so the parts are found once, on the body model's mean body in
  its rest pose, where the limbs are apart (``sam3d.SamBodyEstimator.vertex_parts``):
  each vertex goes to the nearest segment of ``SEGMENTS``. Without the
  rest body (a stand-in model), the posed mesh itself is used.
- **Approach B's mannequin**: its rods and balls are built from known
  joints, so its parts are known (``geometric.mannequin.vertex_parts``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.vision.pose.landmarks import BONES, INDEX

#: The stick figure's bones, and the torso's sides (shoulder to hip), so
#: the flanks are the torso's, not the arms'.
SEGMENTS: tuple[tuple[str, str], ...] = (
    *BONES, ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"), ("left_shoulder", "right_shoulder"),
    ("left_hip", "right_hip"),
)


@dataclass(frozen=True)
class VertexParts:
    #: Per vertex: the segment's landmarks (canonical indices) and the place along it.
    a: np.ndarray
    b: np.ndarray
    t: np.ndarray

    def __len__(self) -> int:
        return len(self.a)


def nearest_segments(vertices: np.ndarray, landmarks: np.ndarray,
                     segments: tuple[tuple[str, str], ...] = SEGMENTS) -> VertexParts:
    """Each vertex ``(V, 3)`` to the nearest segment between canonical
    ``landmarks`` ``(26, 3)`` (segments with a missing end are left out)."""
    v = np.asarray(vertices, np.float64).reshape(-1, 3)
    lm = np.asarray(landmarks, np.float64)
    pairs = [(INDEX[p], INDEX[q]) for p, q in segments
             if np.isfinite(lm[INDEX[p]]).all() and np.isfinite(lm[INDEX[q]]).all()]
    if not pairs:
        raise ValueError("No segment has both landmarks.")
    ia = np.array([p for p, _ in pairs])
    ib = np.array([q for _, q in pairs])
    a, d = lm[ia], lm[ib] - lm[ia]
    length2 = np.maximum((d * d).sum(-1), 1e-12)
    best = np.full(len(v), np.inf)
    seg = np.zeros(len(v), np.int64)
    tt = np.zeros(len(v))
    # Segment by segment: (V, 3) at a time, not (V, S, 3).
    for k in range(len(pairs)):
        t = np.clip(((v - a[k]) @ d[k]) / length2[k], 0.0, 1.0)
        dist = np.linalg.norm(v - (a[k] + t[:, None] * d[k]), axis=1)
        closer = dist < best
        best[closer], seg[closer], tt[closer] = dist[closer], k, t[closer]
    return VertexParts(a=ia[seg], b=ib[seg], t=tt)


def vertex_confidence(parts: VertexParts, confidence: np.ndarray) -> np.ndarray:
    """Each vertex's confidence ``(V,)`` from its segment's landmarks
    (an end with none takes the other's; NaN when neither has one)."""
    c = np.asarray(confidence, np.float64)
    ca, cb = c[parts.a], c[parts.b]
    ca, cb = np.where(np.isfinite(ca), ca, cb), np.where(np.isfinite(cb), cb, ca)
    return (1 - parts.t) * ca + parts.t * cb
