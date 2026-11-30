"""Along a track: hidden feet filled in, lifted feet and jumps found.

One frame cannot tell a foot on the pitch from one in the air: either way
the foot is a pixel, and taking it to be on the pitch puts a lifted foot
too far from the camera, by its height times the camera's distance over
its height. A track can, because a person's ground position moves
smoothly and only ever *away* from the camera when feet leave the ground.

**Ground path.** For each frame, the foot nearer the camera (on the pitch,
as one frame takes it) is the better guess of a planted foot. A local
straight-line fit to those points over ``path_half_s`` either side, which
gives little weight to points beyond it away from the camera (lifted
feet), is the path the person's support follows.

**Foot heights.** Each seen foot's height is where its ray passes over
the path (``GroundProjector.height_above``: at the path's depth). A foot
more than ``lifted_m`` up is lifted: its horizontal position is then its
ray at the path's depth, not where its ray meets the pitch, and its world
position (``FootPosition.world_m``) is that point at its height.

**Jumps.** A person is airborne in a run of frames in which every seen
foot is at least ``airborne_m`` up, lasting at least ``airborne_min_s``,
with at least one frame showing both feet. Frames where other people
overlap the lower half of the box (``crowded_max``) are no evidence either
way: the feet found there may be someone else's. In the air nothing pushes a
person sideways, so their horizontal ground projection moves in a straight
line at constant speed from where they took off to where they landed: it
is interpolated between the path's last point before the jump and its
first after it, and the feet's heights are measured over that line. Only
with the full camera: a homography alone has no heights to trust.

**Hidden feet.** A frame without feet takes the ground position
interpolated between the nearest frames with feet before and after
(``max_gap_s`` apart at most); its error grows with the gap as measured
(``gap_sigma``). Near the ends of a track the position is carried on at
the track's velocity for ``max_extrapolate_s`` (an error model assumed,
not measured). Whichever of that and the frame's own fallback (hips,
mask, box) is surer is kept.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

GRAVITY = 9.81


@dataclass(frozen=True)
class TemporalSettings:
    max_gap_s: float = 1.0
    max_extrapolate_s: float = 0.4
    #: Error of filling a gap, beyond the frames' own: ``gap_sigma`` times
    #: the square root of the gap's length in seconds at its middle (m),
    #: less towards its ends. Fitted on GSR ``valid`` (0.13 m at 0.44 s,
    #: 0.20 m at 1 s, RMS).
    gap_sigma: float = 0.2
    #: Velocity for extrapolation is fitted over this long at the track's end.
    velocity_window_s: float = 0.4
    #: Half-width of the ground path's local fit.
    path_half_s: float = 0.5
    #: A point beyond the path away from the camera by more than this many
    #: of its own sigmas is given little weight in the path (a lifted foot).
    path_outlier_sigma: float = 1.5
    #: A foot this far up is lifted (m).
    lifted_m: float = 0.15
    #: Every seen foot this far up, for this long: airborne.
    airborne_m: float = 0.2
    airborne_min_s: float = 0.16
    #: A jump starts and ends where the lower foot is back below this (m):
    #: the run above ``airborne_m`` is grown outward to it, so that take-off
    #: and landing are the last and first frames on the ground.
    airborne_edge_m: float = 0.06
    #: In the air the whole body rises, not just the feet: the hips and
    #: shoulders must be this far above their usual height in the track (m).
    body_rise_m: float = 0.3
    #: Frames where other people cover more than this share of the lower
    #: half of the box are no evidence of a jump (1: no limit).
    crowded_max: float = 1.0
    #: A jump's lower foot cannot rise much above what a ballistic flight of
    #: its length lifts the body (``g T^2 / 8``) plus a tuck of the legs.
    tuck_m: float = 0.35

    def info(self) -> dict:
        return asdict(self)


DEFAULT_TEMPORAL = TemporalSettings()


# --- filling gaps ----------------------------------------------------------------


def fill_gaps(times: np.ndarray, points: np.ndarray, variances: np.ndarray,
              settings: TemporalSettings = DEFAULT_TEMPORAL) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each frame without a point (``nan``), the point interpolated
    between the nearest frames with one, or extrapolated near the ends.

    Returns ``(points, variances, kind)`` for every frame; ``kind`` is 0
    where the frame had its own point, 1 interpolated, 2 extrapolated and
    -1 where nothing could be filled (``nan``). ``variances`` are per axis
    (m^2)."""
    times = np.asarray(times, np.float64)
    points = np.asarray(points, np.float64)
    variances = np.asarray(variances, np.float64)
    n = len(times)
    have = np.isfinite(points).all(axis=1)
    out = points.copy()
    var = np.where(have, variances, np.nan)
    kind = np.where(have, 0, -1)
    idx = np.flatnonzero(have)
    if idx.size == 0:
        return out, var, kind
    k2 = settings.gap_sigma ** 2
    for i in np.flatnonzero(~have):
        before = idx[idx < i]
        after = idx[idx > i]
        t = times[i]
        if before.size and after.size:
            i0, i1 = before[-1], after[0]
            t0, t1 = times[i0], times[i1]
            if t1 - t0 <= settings.max_gap_s:
                w = (t - t0) / (t1 - t0)
                out[i] = (1 - w) * points[i0] + w * points[i1]
                var[i] = (1 - w) ** 2 * variances[i0] + w ** 2 * variances[i1] + k2 * 4 * (t - t0) * (t1 - t) / (t1 - t0)
                kind[i] = 1
                continue
        side = before if before.size and (not after.size or t - times[before[-1]] <= times[after[0]] - t) else after
        if not side.size:
            continue
        near = side[-1] if side is before else side[0]
        dt = abs(t - times[near])
        if dt > settings.max_extrapolate_s:
            continue
        window = side[np.abs(times[side] - times[near]) <= settings.velocity_window_s]
        velocity = np.zeros(2)
        if window.size >= 3:
            tw = times[window] - times[near]
            velocity = np.array([np.polyfit(tw, points[window, j], 1)[0] for j in range(2)])
        out[i] = points[near] + velocity * (t - times[near])
        var[i] = variances[near] + 4 * k2 * dt + (0.5 * dt) ** 2
        kind[i] = 2
    return out, var, kind


# --- the ground path ---------------------------------------------------------------


def ground_path(times: np.ndarray, points: np.ndarray, sigmas: np.ndarray, away: np.ndarray,
                settings: TemporalSettings = DEFAULT_TEMPORAL) -> np.ndarray:
    """A smooth path through ``points`` (``nan`` where none) that leans on
    the points nearest the camera. ``away`` holds, per frame, the unit
    pitch direction away from the camera; ``sigmas`` each point's error."""
    times = np.asarray(times, np.float64)
    have = np.isfinite(points).all(axis=1)
    out = np.full_like(points, np.nan)
    if have.sum() < 2:
        out[have] = points[have]
        return out
    t, p, s, d = times[have], points[have], np.maximum(sigmas[have], 1e-3), away[have]
    weight = np.ones(len(t))
    fitted = p.copy()
    for _ in range(4):
        for k in range(len(t)):
            near = np.abs(t - t[k]) <= settings.path_half_s
            w = weight[near] / s[near] ** 2
            if near.sum() >= 3:
                dt = t[near] - t[k]
                a = np.column_stack([np.ones(near.sum()), dt]) * np.sqrt(w)[:, None]
                coef, *_ = np.linalg.lstsq(a, p[near] * np.sqrt(w)[:, None], rcond=None)
                fitted[k] = coef[0]
            else:
                fitted[k] = (p[near] * w[:, None]).sum(axis=0) / w.sum()
        outward = np.einsum("ij,ij->i", p - fitted, d) / s
        weight = np.where(outward > settings.path_outlier_sigma, 0.05, 1.0)
    out[have] = fitted
    # Frames without feet take the path interpolated in time.
    for j in range(2):
        out[~have, j] = np.interp(times[~have], t, fitted[:, j])
    return out


def away_from_camera(points: np.ndarray, camera_ground: np.ndarray | None) -> np.ndarray:
    """Unit pitch directions from the point under the camera to ``points``."""
    if camera_ground is None:
        return np.full_like(points, np.nan)
    d = points - camera_ground
    n = np.linalg.norm(d, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return d / n


# --- jumps ---------------------------------------------------------------------------


def airborne_spans(times: np.ndarray, low: np.ndarray, both: np.ndarray,
                   settings: TemporalSettings = DEFAULT_TEMPORAL, rise: np.ndarray | None = None
                   ) -> list[tuple[int, int]]:
    """Runs of frames ``(first, last)`` (inclusive) in the air: ``low`` is the
    lowest seen foot's height per frame (``nan`` with no foot seen) and
    ``both`` whether both feet were seen. Frames without feet inside a run
    join it; a run must touch a grounded frame on each side, so that the
    take-off and landing are known. ``rise``, when given, is how far the
    body (hips, shoulders) is above its usual height per frame: a frame is
    up only if the body rose ``body_rise_m`` too (feet found wrongly, on
    someone else or in a blur, do not lift the body)."""
    times = np.asarray(times, np.float64)
    up = np.where(np.isfinite(low), low >= settings.airborne_m, False)
    if rise is not None and settings.body_rise_m > 0:
        up &= np.where(np.isfinite(rise), rise >= settings.body_rise_m, False)
    ground = np.isfinite(low) & (low < settings.airborne_edge_m)
    spans = []
    i, n = 0, len(times)
    step = float(np.median(np.diff(times))) if n > 1 else 0.0
    while i < n:
        if not up[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and (up[j + 1] or (not np.isfinite(low[j + 1]) and j + 2 < n and up[j + 2])):
            j += 1
        core = (i, j)
        # Grow out to the frames where the feet are (nearly) back down.
        while i > 0 and (not np.isfinite(low[i - 1]) or low[i - 1] >= settings.airborne_edge_m) and i - 1 > 0:
            i -= 1
        while j + 1 < n - 1 and (not np.isfinite(low[j + 1]) or low[j + 1] >= settings.airborne_edge_m):
            j += 1
        before = np.flatnonzero(ground[:i])
        after = np.flatnonzero(ground[j + 1:])
        if before.size and after.size:
            t0, t1 = times[before[-1]], times[j + 1 + after[0]]
            flight = t1 - t0
            peak = np.nanmax(low[core[0]:core[1] + 1])
            if (times[core[1]] - times[core[0]] + step >= settings.airborne_min_s - 1e-9
                    and both[core[0]:core[1] + 1].any()
                    and peak <= GRAVITY * flight ** 2 / 8 + settings.tuck_m):
                spans.append((i, j))
        i = j + 1
    return spans
