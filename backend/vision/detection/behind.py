"""Someone standing behind another person, both in much the same box.

A pose network given the box of whoever is behind can put what it does not see of
them on whoever is in front: their leg becomes the other's leg, and with it their
foot, where they stand and their body. Such a joint lies right on the same joint of
the one in front (``borrowed``). Any other is the network's own for the one behind:
seen, as a boot between the other's legs, or guessed where it is hidden. Those stay,
so nothing is made of where the other's outline is.

Only people who were merged into someone and put back (``Detection.put_back``) are
looked at, in the frame (``own_points``) and along their track
(``api.ground_positions``). Nothing changes for anybody else.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .models import Detection

#: The same joint of two people this near each other (in heights of the box of the
#: one behind) is that of the one in front. The feet of 6,205 overlapping pairs of
#: players in the saved incidents were either within 0.04 or more than 0.08 apart.
SAME_JOINT = 0.05


def borrowed(points: np.ndarray, box: Sequence[float], others: Sequence[tuple[np.ndarray, Sequence[float]]],
             limbs: Sequence[Sequence[int]] = ()) -> np.ndarray:
    """``(K,)``: which of one person's ``(K, 3)`` ``points`` are of somebody in front of
    them. ``others``: everyone else's points and box; ``limbs``: the joints that go
    together, as when a part of a leg is the other's, all of it is."""
    out = np.zeros(len(points), bool)
    near = SAME_JOINT * (box[3] - box[1])
    for theirs, their_box in others:
        if their_box[3] > box[3]:  # they reach lower in the picture, so they are in front
            apart = np.linalg.norm(theirs[:, :2] - points[:, :2], axis=1)
            # A network that has no such joint leaves it empty, for both.
            out |= (np.nan_to_num(apart, nan=np.inf) < near) & (theirs[:, 2] > 0) & (points[:, 2] > 0)
    for limb in limbs:
        out[list(limb)] = out[list(limb)].any()
    return out


def own_points(points: np.ndarray, people: Sequence[Detection], limbs: Sequence[Sequence[int]] = ()) -> np.ndarray:
    """``(N, K, 3)`` ``points`` of ``people``, with confidence 0 where someone put
    back has one that is another person's."""
    if not any(d.put_back for d in people):
        return points
    out = np.array(points, copy=True)
    boxes = [d.box.as_list() for d in people]
    for i, d in enumerate(people):
        if d.put_back:
            rest = [(points[j], boxes[j]) for j in range(len(people)) if j != i]
            out[i, borrowed(points[i], boxes[i], rest, limbs), 2] = 0.0
    return out
