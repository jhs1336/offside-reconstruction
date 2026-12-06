"""One person over consecutive frames: what every temporal method is given
and what each gives back.

A ``PersonSequence`` is a person's frames along their track, in time
order: each frame's camera (the camera track's), box, 2D landmarks and
ground evidence (the tracked ground position). ``centre`` is the incident
frame. Frames may be missing (a gap in the track, a repeated video frame):
times, not indices, set the steps.

A method's answer for one person is a ``BodySequence``: the canonical
landmarks in the world per frame (NaN where the method has no point: a
lifted skeleton has no eyes or feet), and, when it has a mesh, the lowest
point and the height per frame. ``metrics`` compares methods on those.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.pose.landmarks import INDEX

from ..geometric.problem import GroundEvidence

#: Landmarks methods are compared on: the body's main joints (also the 17
#: joints of Human3.6M-style skeletons).
COMMON: tuple[int, ...] = tuple(INDEX[n] for n in (
    "pelvis", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"))
#: Bones between common landmarks (a rigid body keeps their lengths).
BONES: tuple[tuple[int, int], ...] = tuple((INDEX[a], INDEX[b]) for a, b in (
    ("left_shoulder", "left_elbow"), ("right_shoulder", "right_elbow"), ("left_elbow", "left_wrist"),
    ("right_elbow", "right_wrist"), ("left_hip", "left_knee"), ("right_hip", "right_knee"),
    ("left_knee", "left_ankle"), ("right_knee", "right_ankle"), ("left_shoulder", "right_shoulder"),
    ("left_hip", "right_hip"), ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip")))

#: Steps longer than this (s) are gaps: no velocity or acceleration across them.
MAX_STEP_S = 0.13


@dataclass(frozen=True)
class FrameInput:
    frame_index: int
    time_s: float
    camera: Camera
    #: ``x0, y0, x1, y1`` frame pixels.
    box: tuple[float, float, float, float]
    #: Canonical ``(26, 3)`` landmarks in frame pixels (NaN where missing), or ``None``.
    landmarks: np.ndarray | None
    ground: GroundEvidence | None = None

    @property
    def box_height(self) -> float:
        return float(self.box[3] - self.box[1])


@dataclass(frozen=True)
class PersonSequence:
    key: str
    class_name: str
    frames: tuple[FrameInput, ...]
    #: Index in ``frames`` of the incident frame.
    centre: int

    @property
    def times(self) -> np.ndarray:
        return np.array([f.time_s for f in self.frames], np.float64)

    def landmarks(self) -> np.ndarray:
        """``(T, 26, 3)``; NaN (confidence 0) where a frame has none."""
        out = np.full((len(self.frames), len(INDEX), 3), np.nan)
        out[..., 2] = 0.0
        for t, f in enumerate(self.frames):
            if f.landmarks is not None:
                out[t] = f.landmarks
        return out

    def planted(self) -> np.ndarray:
        """``(T, 2)`` booleans: each foot known to be planted (left, right)."""
        out = np.zeros((len(self.frames), 2), bool)
        for t, f in enumerate(self.frames):
            if f.ground is not None:
                out[t] = [bool(p) for p in f.ground.planted]
        return out

    def airborne(self) -> np.ndarray:
        """``(T,)``: the lower foot's height when known to be airborne, else NaN."""
        return np.array([np.nan if f.ground is None or f.ground.airborne_height_m is None
                         else f.ground.airborne_height_m for f in self.frames])


@dataclass
class BodySequence:
    """One method's reconstruction of one person over their frames."""

    method: str
    #: ``(T, 26, 3)`` world metres, NaN where the method has no point.
    keypoints: np.ndarray
    #: ``(T,)``: height of the lowest point above the pitch (a mesh's
    #: lowest vertex; a skeleton's lowest ankle less the ankle's height).
    lowest_m: np.ndarray
    #: ``(T,)``: standing height, or NaN where the method has none.
    stature_m: np.ndarray
    #: World vertices per frame (meshes only), for drawing and silhouettes.
    vertices: list[np.ndarray] | None = None
    notes: list[str] = field(default_factory=list)


def second_differences(times: np.ndarray) -> list[tuple[int, int, int, float, float]]:
    """Consecutive triples ``(i0, i1, i2, dt1, dt2)`` of a sorted time
    series: the steps over which an acceleration is taken. A step longer
    than ``MAX_STEP_S`` (a gap) breaks the series."""
    out = []
    for i in range(1, len(times) - 1):
        dt1, dt2 = times[i] - times[i - 1], times[i + 1] - times[i]
        if 0 < dt1 <= MAX_STEP_S and 0 < dt2 <= MAX_STEP_S:
            out.append((i - 1, i, i + 1, float(dt1), float(dt2)))
    return out


def first_differences(times: np.ndarray) -> list[tuple[int, int, float]]:
    out = []
    for i in range(len(times) - 1):
        dt = times[i + 1] - times[i]
        if 0 < dt <= MAX_STEP_S:
            out.append((i, i + 1, float(dt)))
    return out



def acceleration(x: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Second derivative of ``x`` ``(T, ...)`` at each interior frame with
    both neighbours (non-uniform steps), ``(K, ...)``."""
    rows = []
    for i0, i1, i2, dt1, dt2 in second_differences(times):
        rows.append(2.0 * ((x[i2] - x[i1]) / dt2 - (x[i1] - x[i0]) / dt1) / (dt1 + dt2))
    return np.array(rows) if rows else np.zeros((0, *x.shape[1:]))


def rts_smooth(times: np.ndarray, values: np.ndarray, accel_sigma: float | np.ndarray,
               measurement_sigma: float | np.ndarray) -> np.ndarray:
    """A constant-velocity Kalman filter run forwards and smoothed backwards
    (Rauch-Tung-Striebel), each column of ``values`` ``(T, D)`` on its own.
    ``accel_sigma`` is the white acceleration's spectral density (units per
    s², per root second), ``measurement_sigma`` each value's noise; NaN
    values are missing. Columns without any value stay NaN. Large steps
    (gaps) simply let the state wander more."""
    values = np.asarray(values, np.float64)
    T, D = values.shape
    q = np.broadcast_to(np.asarray(accel_sigma, np.float64) ** 2, (D,))
    r = np.broadcast_to(np.asarray(measurement_sigma, np.float64) ** 2, (D,))
    out = np.full((T, D), np.nan)
    has = np.isfinite(values).any(axis=0)
    if T == 0 or not has.any():
        return out
    first = np.array([values[np.isfinite(values[:, d]), d][0] if has[d] else 0.0 for d in range(D)])
    x = np.zeros((T, D, 2))
    P = np.zeros((T, D, 2, 2))
    xp = np.zeros((T, D, 2))
    Pp = np.zeros((T, D, 2, 2))
    xc = np.stack([first, np.zeros(D)], -1)
    Pc = np.tile(np.diag([1e6, 1e6]), (D, 1, 1)).astype(np.float64)
    Fs = [np.eye(2)]
    for t in range(T):
        if t > 0:
            dt = max(float(times[t] - times[t - 1]), 1e-6)
            F = np.array([[1.0, dt], [0.0, 1.0]])
            Q = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
            xc = xc @ F.T
            Pc = F @ Pc @ F.T + q[:, None, None] * Q
            Fs.append(F)
        xp[t], Pp[t] = xc, Pc
        z = values[t]
        ok = np.isfinite(z)
        if ok.any():
            S = Pc[ok, 0, 0] + r[ok]
            K = Pc[ok, :, 0] / S[:, None]
            innov = z[ok] - xc[ok, 0]
            xc = xc.copy()
            Pc = Pc.copy()
            xc[ok] = xc[ok] + K * innov[:, None]
            Pc[ok] = Pc[ok] - K[:, :, None] * Pc[ok, 0, :][:, None, :]
        x[t], P[t] = xc, Pc
    xs = x.copy()
    Ps = P.copy()
    for t in range(T - 2, -1, -1):
        F = Fs[t + 1]
        Pinv = np.linalg.inv(Pp[t + 1] + np.eye(2) * 1e-12)
        C = P[t] @ F.T @ Pinv
        xs[t] = x[t] + np.einsum("dij,dj->di", C, xs[t + 1] - xp[t + 1])
        Ps[t] = P[t] + C @ (Ps[t + 1] - Pp[t + 1]) @ np.transpose(C, (0, 2, 1))
    out[:, has] = xs[:, has, 0]
    return out


def smooth_cutoff(times: np.ndarray, values: np.ndarray, cutoff_hz: float) -> np.ndarray:
    """``rts_smooth`` set by its cut-off frequency: for a constant-velocity
    model the smoother passes motion below about ``cutoff_hz`` and removes
    noise above it (its gain falls as ``1 / (1 + (f / cutoff)^4)``). With
    every value equally noisy only the ratio of the spreads matters:
    ``q / (r dt) = (2 pi cutoff)^4``, ``dt`` the median step."""
    times = np.asarray(times, np.float64)
    steps = np.diff(times)
    dt = float(np.median(steps[steps > 0])) if (steps > 0).any() else 0.04
    w = 2.0 * np.pi * cutoff_hz
    return rts_smooth(times, values, w * w * np.sqrt(dt), 1.0)
