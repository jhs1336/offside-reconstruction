"""What the web app needs to draw a reconstructed body as a footballer: a
small file made once from the body model (``apps/web/public/body-look.bin``).

    uv run --no-sync python -m backend.vision.evaluation body-look [--check]

Every mesh of approaches A and C has the body model's vertices in the same
order, so what a vertex is (shirt, sock, hair) and which way it moves when
the body gets leaner are properties of the model, not of a reconstruction.
Per vertex the file has:

- its place on the rest body (arms held away, metres): the app paints the
  kit by it, with edges as sharp as the screen;
- how it moves from the reconstructed body to the drawn one, in the
  vertex's own axes (:func:`axes`), so that it can be applied to a posed
  body: leaner by ``LEAN`` along the model's weight axis, then the front of
  the shirt hung over the chest (:func:`drape`);
- the neighbouring vertex those axes start from.

Only what is **drawn** uses it. The meshes the offside line is measured on
are left as they were reconstructed.

``--check`` works the file out again and compares it (exit code 1 when it
differs). Needs SAM 3D Body's weights already downloaded.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .arm_boundary import _rest_body

PATH = Path(__file__).resolve().parents[3] / "apps" / "web" / "public" / "body-look.bin"
#: Metres per step of the stored places and moves.
PLACE_STEP, MOVE_STEP = 1e-4, 1e-5
#: The first shape parameters of the average reconstructed player (means of
#: 270 stored bodies): the moves are worked out on that body.
TYPICAL = (-0.71, 0.27, -0.82, 0.36, 0.34, -0.57)
#: How much leaner, in units of the model's first shape parameter (its
#: weight: 6 kg/m2 of body mass index each, keypoints within 5 mm). The
#: average reconstructed player comes to 25.1, and to 22.4 with this;
#: professional footballers are about 23.
LEAN = 0.5


def nearest_neighbours(v: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Per vertex, the other end of its shortest edge."""
    e = np.concatenate([faces[:, p] for p in ([0, 1], [1, 2], [2, 0], [1, 0], [2, 1], [0, 2])])
    length = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    order = np.lexsort((e[:, 1], -length))  # the shortest written last
    out = np.zeros(len(v), np.int64)
    out[e[order, 0]] = e[order, 1]
    return out


def axes(v: np.ndarray, normals: np.ndarray, neighbour: np.ndarray) -> np.ndarray:
    """``(V, 3, 3)``, columns: towards the neighbour along the surface,
    square to it along the surface, and out of the body."""
    t = v[neighbour] - v
    t = t - normals * (t * normals).sum(1, keepdims=True)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    return np.stack([t, np.cross(normals, t), normals], axis=2)


def _between(x: np.ndarray, start: float, stop: float) -> np.ndarray:
    """0 at ``start``, 1 at ``stop`` (either way round), smooth at both."""
    t = np.clip((x - start) / (stop - start), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def drape(v: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """The front of the torso as a shirt shows it: one smooth surface in
    place of the chest's two mounds, the groove between them and the dip
    below, which on a clothed player look like breasts. Returns the change
    of depth ``(V,)`` (metres, forwards), nothing at the sides, the collar
    and the hips. The surface is a low polynomial fitted to the torso itself,
    so it goes in where the chest stands out and out where it falls in."""
    x, y, z = v.T
    share = (_between(np.abs(x), 0.175, 0.115) * _between(y, 0.98, 1.08) * _between(y, 1.47, 1.38)
             * _between(normals[:, 2], 0.0, 0.45))
    h = (y - 1.22) / 0.2
    w = (x / 0.15) ** 2
    terms = np.stack([np.ones_like(h), h, h * h, w, w * h, w * w], 1)
    root = np.sqrt(share)[:, None]
    fit, *_ = np.linalg.lstsq(terms * root, z * root[:, 0], rcond=None)
    return share * (terms @ fit - z)


def build() -> bytes:
    from ..reconstruction.glb import vertex_normals

    v, _, faces, _ = _rest_body()
    typical, *_ = _rest_body(TYPICAL)
    drawn, *_ = _rest_body((TYPICAL[0] - LEAN, *TYPICAL[1:]))
    drawn[:, 2] += drape(drawn, vertex_normals(drawn, faces))
    neighbour = nearest_neighbours(typical, faces)
    move = np.einsum("vji,vj->vi", axes(typical, vertex_normals(typical, faces), neighbour), drawn - typical)
    return b"".join([np.round(v / PLACE_STEP).astype("<i2").tobytes(), np.round(move / MOVE_STEP).astype("<i2").tobytes(),
                     neighbour.astype("<u2").tobytes()])


def main(args) -> int:
    data = build()
    if args.check:
        same = PATH.exists() and PATH.read_bytes() == data
        print(f"{PATH} {'matches' if same else 'differs from'} the body model.")
        return 0 if same else 1
    PATH.write_bytes(data)
    print(f"Wrote {PATH} ({len(data) // 1024} kB).")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("body-look", help="Make the file the web app dresses the reconstructed bodies with.")
    p.add_argument("--check", action="store_true", help="Compare the stored file instead of writing it.")
    p.set_defaults(func=main)
