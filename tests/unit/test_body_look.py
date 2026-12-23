"""The file the web app dresses the bodies with (``evaluation.body_look``)."""

import numpy as np

from backend.vision.evaluation.body_look import MOVE_STEP, PATH, PLACE_STEP, axes, drape, nearest_neighbours
from backend.vision.offside.body_parts import MHR_VERTICES, mhr_eligible


def test_axes_follow_a_turned_body():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], float)
    n = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 1, 0]], float)
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
    nb = nearest_neighbours(v, faces)
    assert list(nb) == [1, 0, 0, 0]
    a = axes(v, n, nb)
    np.testing.assert_allclose(np.einsum("vki,vkj->vij", a, a), np.broadcast_to(np.eye(3), (4, 3, 3)), atol=1e-12)
    turn = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
    np.testing.assert_allclose(axes(v @ turn.T, n @ turn.T, nb), np.einsum("ij,vjk->vik", turn, a), atol=1e-12)


def test_a_shirt_hangs_smoothly_over_the_chest():
    x, y = (g.ravel() for g in np.meshgrid(np.linspace(-0.2, 0.2, 41), np.linspace(0.9, 1.5, 61)))
    flat = 0.12 - 1.5 * x**2
    mounds = 0.025 * np.exp(-(((np.abs(x) - 0.09) / 0.03) ** 2) - ((y - 1.3) / 0.03) ** 2)
    forwards = np.tile([0.0, 0.0, 1.0], (len(x), 1))
    chest = np.abs(np.abs(x) - 0.09) + np.abs(y - 1.3) < 0.01
    change = drape(np.stack([x, y, flat + mounds], 1), forwards)
    assert np.abs(mounds + change - np.median(change))[chest].max() < 0.006  # stood out by 25 mm
    # Nothing at the sides, the collar and the hips, nor on a back.
    assert np.abs(change[(np.abs(x) > 0.176) | (y < 0.98) | (y > 1.47)]).max() == 0
    assert np.abs(drape(np.stack([x, y, flat + mounds], 1), -forwards)).max() == 0


def test_stored_file_is_the_body_models():
    data = PATH.read_bytes()
    assert len(data) == 14 * MHR_VERTICES
    place = np.frombuffer(data, "<i2", 3 * MHR_VERTICES).reshape(-1, 3) * PLACE_STEP
    move = np.frombuffer(data, "<i2", 3 * MHR_VERTICES, 6 * MHR_VERTICES).reshape(-1, 3) * MOVE_STEP
    assert np.frombuffer(data, "<u2", MHR_VERTICES, 12 * MHR_VERTICES).max() < MHR_VERTICES
    assert 1.6 < np.ptp(place[:, 1]) < 1.8
    # The arms held away: everything offside calls an arm is out to the side.
    assert np.abs(place[~mhr_eligible(), 0]).min() > 0.15
    assert 0.02 < np.linalg.norm(move, axis=1).max() < 0.04
