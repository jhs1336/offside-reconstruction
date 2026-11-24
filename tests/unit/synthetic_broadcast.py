"""Synthetic broadcast footage with known cameras, for the camera-tracking tests.

Each frame is ray-cast through a :class:`~backend.vision.calibration.camera_model.camera.Camera`
(lens included): rays that reach the ground sample a grass texture with
mowing stripes, fine texture and the white pitch markings; rays above the
horizon sample a "crowd" texture on a sphere about the camera centre, which
a turning camera sees consistently. On top go players (rectangles that
move by themselves) and, optionally, a score box fixed to the screen, as
broadcasts have.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.calibration.pitch_model import DEFAULT_PITCH, markings

#: Texels per metre of the ground texture, and per degree of the crowd's.
GROUND_RES = 12.0
SKY_RES = 6.0
GROUND_MARGIN_M = 12.0


@dataclass
class World:
    ground: np.ndarray
    sky: np.ndarray


def _noise(shape: tuple[int, int], rng: np.random.Generator, blur: float) -> np.ndarray:
    n = rng.normal(0, 1, shape).astype(np.float32)
    return cv2.GaussianBlur(n, (0, 0), blur)


def make_world(seed: int = 0) -> World:
    rng = np.random.default_rng(seed)
    d = DEFAULT_PITCH
    gw = int((d.length + 2 * GROUND_MARGIN_M) * GROUND_RES)
    gh = int((d.width + 2 * GROUND_MARGIN_M) * GROUND_RES)
    xs = (np.arange(gw) / GROUND_RES) - GROUND_MARGIN_M
    stripes = ((np.floor(xs / 5.25) % 2) * 18.0)[None, :]
    tex = _noise((gh, gw), rng, 1.2) * 14.0 + _noise((gh, gw), rng, 6.0) * 10.0
    g = np.clip(110 + stripes + tex, 0, 255)
    ground = np.stack([g * 0.45, g, g * 0.35], axis=2).astype(np.uint8)
    for m in markings(d):
        pts = np.array([((x + GROUND_MARGIN_M) * GROUND_RES, (z + GROUND_MARGIN_M) * GROUND_RES)
                        for x, z in m.points], dtype=np.float64)
        cv2.polylines(ground, [np.round(pts * 4).astype(np.int32)], False, (235, 235, 235),
                      thickness=max(1, int(0.12 * GROUND_RES)), lineType=cv2.LINE_AA, shift=2)
    sw, sh = int(360 * SKY_RES), int(90 * SKY_RES)
    crowd = np.stack([_noise((sh, sw), rng, 1.0) * 60 + 120 + _noise((sh, sw), rng, 8) * 40 for _ in range(3)],
                     axis=2)
    sky = np.clip(crowd, 0, 255).astype(np.uint8)
    return World(ground, sky)


def render(world: World, cam: Camera, players: list[tuple[float, float]] = (), graphics: bool = False,
           seed: int = 0) -> np.ndarray:
    """One RGB frame through ``cam``. ``players`` are image positions (px)
    of their feet."""
    w, h = cam.width, cam.height
    us, vs = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    pix = np.column_stack([us.ravel(), vs.ravel()])
    rays = cam.rays(pix)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = -cam.centre[1] / rays[:, 1]
    ground = (s > 0) & np.isfinite(s)
    gx = cam.centre[0] + s * rays[:, 0]
    gz = cam.centre[2] + s * rays[:, 2]
    d = DEFAULT_PITCH
    # Beyond the grass, the stands: drawn from the crowd sphere.
    ground &= (gx > -GROUND_MARGIN_M) & (gx < d.length + GROUND_MARGIN_M)
    ground &= (gz > -GROUND_MARGIN_M) & (gz < d.width + GROUND_MARGIN_M)
    map_x = np.where(ground, (gx + GROUND_MARGIN_M) * GROUND_RES, -1).astype(np.float32)
    map_y = np.where(ground, (gz + GROUND_MARGIN_M) * GROUND_RES, -1).astype(np.float32)
    g = cv2.remap(world.ground, map_x.reshape(h, w), map_y.reshape(h, w), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=(60, 120, 50))
    az = np.degrees(np.arctan2(rays[:, 0], -rays[:, 2])) % 360
    el = np.degrees(np.arcsin(np.clip(rays[:, 1], -1, 1)))
    sx = (az * SKY_RES).astype(np.float32)
    sy = ((90 - np.clip(el + 45, 0, 89.9)) * SKY_RES).astype(np.float32)
    sk = cv2.remap(world.sky, sx.reshape(h, w), sy.reshape(h, w), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    img = np.where(ground.reshape(h, w, 1), g, sk)
    rng = np.random.default_rng(seed)  # the same kit colours every frame
    for (u, v) in players:
        ph = max(6, int(h * 0.07))
        pw = max(3, ph // 3)
        x0, y0 = int(u - pw / 2), int(v - ph)
        colour = tuple(int(c) for c in rng.integers(0, 255, 3))
        cv2.rectangle(img, (x0, y0), (x0 + pw, int(v)), colour, -1)
        cv2.rectangle(img, (x0 + 1, y0 + 2), (x0 + pw - 1, y0 + ph // 3), (240, 240, 240), -1)
    if graphics:
        cv2.rectangle(img, (int(0.03 * w), int(0.03 * h)), (int(0.25 * w), int(0.09 * h)), (20, 20, 90), -1)
        cv2.putText(img, "LEI 0-0 ARS 06:24", (int(0.035 * w), int(0.075 * h)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.0006 * w, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(img, (int(0.80 * w), int(0.04 * h)), (int(0.96 * w), int(0.08 * h)), (230, 230, 230), 2)
        cv2.putText(img, "SPORT", (int(0.82 * w), int(0.072 * h)), cv2.FONT_HERSHEY_SIMPLEX, 0.0007 * w,
                    (230, 230, 230), 1, cv2.LINE_AA)
    return img


def smooth(t: float) -> float:
    """0 to 1 with zero slope at both ends."""
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def broadcast_camera(centre: np.ndarray, pan_deg: float, tilt_deg: float, focal: float, width: int, height: int,
                     lens_k: float = 0.0, roll_deg: float = 0.0) -> Camera:
    """A camera at ``centre`` with the given pan (0 looking along -Z,
    positive towards +X) and tilt (down)."""
    p, t = math.radians(pan_deg), math.radians(tilt_deg)
    z = np.array([math.sin(p) * math.cos(t), -math.sin(t), -math.cos(p) * math.cos(t)])
    x = np.cross(z, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.vstack([x, y, z])
    if roll_deg:
        a = math.radians(roll_deg)
        spin = np.array([[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
        r = spin @ r
    return Camera(float(focal), r, np.asarray(centre, dtype=np.float64), width, height, lens_k)


CENTRE = np.array([52.5, 19.0, 108.0])


def panning_zoom(n: int, width: int = 640, height: int = 360, lens_k: float = 0.03) -> list[Camera]:
    """A camera that pans right and tilts while zooming in by 1.6 times."""
    out = []
    for i in range(n):
        u = smooth(i / max(n - 1, 1))
        out.append(broadcast_camera(CENTRE, -18 + 30 * u, 13 + 3 * math.sin(math.pi * u), 700 * (1 + 0.6 * u),
                                    width, height, lens_k))
    return out


def players_at(i: int, n_players: int = 8, width: int = 640, height: int = 360) -> list[tuple[float, float]]:
    """Players that run about the screen on their own."""
    rng = np.random.default_rng(42)
    base = rng.uniform([0.1 * width, 0.45 * height], [0.9 * width, 0.95 * height], (n_players, 2))
    vel = rng.uniform(-3, 3, (n_players, 2))
    return [(float(b[0] + v[0] * i), float(b[1] + v[1] * i * 0.3)) for b, v in zip(base, vel)]
