"""From breaks in the ball's path and the players around them to touches.

Each break (``trajectory.TrajectoryEvent``) with the people nearest it
(``interaction.Interaction``) becomes a **touch** with:

- a **confidence** that it was a player's touch: a logistic model over
  the trajectory's and the interaction's numbers (``TouchModel``). Its
  weights are fitted on the hand-labelled ``valid`` clips
  (``evaluation pass-detection --fit``) and kept in ``touch_model.json``
  beside this module, with what they were fitted on; without that file
  (or with only the trajectory) a hand-set model is used, which has not
  been measured;
- a **kind**: ``pass`` when the ball leaves fast enough to be played on
  (a pass, a shot, a cross, a clearance) and ``touch`` otherwise (a
  dribble, a first touch that controls it);
- the **contact frame**, by the frame rule: the trajectory's (where the
  two paths meet); the frame where the toucher's foot was nearest the
  detected ball, or the two combined; or ``spotter``, the ball-action
  spotter's peak (``passes.spotter``) when there is one within
  ``SPOTTER_RADIUS`` frames, else the trajectory's. The scan uses the
  trajectory's: on the first labels it was the most often exact.

With the spotter, a touch also gets its evidence (``SpotterEvidence``: how
likely an action is there, and which), three more features, and its
**action** (PASS, CROSS, DRIVE...), which also decides the kind when the
spotter is sure enough. A spotter peak with no break near it becomes a
touch of its own (``spotter_touch``), with a low confidence: few were
contacts on the first labels.

Every touch is kept, however low its confidence: the app hides those
below ``DEFAULT_THRESHOLD`` until asked, because missing the touch that
matters is worse than showing one too many.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np

from .interaction import Interaction
from .refine import Refinement
from .spotter import PASS_ACTIONS, TOUCH_ACTIONS, SpotterEvidence
from .trajectory import TrajectoryEvent

MODEL_PATH = Path(__file__).with_name("touch_model.json")

#: Below this confidence a touch is hidden by default.
DEFAULT_THRESHOLD = 0.3
#: A ball leaving at least this fast (m/s, through its apparent size) is a
#: pass; without a size, this many pixels per frame.
PASS_SPEED_MS = 7.0
PASS_SPEED_PX = 6.0

FrameRule = Literal["trajectory", "interaction", "combined", "spotter"]
#: ``refined``: stage 2's most likely frame (``passes.refine``).
FrameSource = Literal["trajectory", "interaction", "spotter", "refined"]
TouchKind = Literal["pass", "touch"]
#: The spotter's peak gives the frame within this many frames of a break,
#: when its "any action" score is at least ``SPOTTER_FRAME_MIN``.
SPOTTER_RADIUS = 3
SPOTTER_FRAME_MIN = 0.2
#: The spotter's action decides a touch's kind (and is reported) from
#: this probability.
ACTION_MIN = 0.2

TRAJECTORY_FEATURES = ("log_gain", "log_f", "delta_v_log", "angle", "speed_out_log", "residual_log", "gap_max",
                       "kick", "onset")
INTERACTION_FEATURES = ("distance", "second_distance", "foot_speed", "foot_speed_known", "foot_agreement",
                        "inside_box", "is_foot", "is_head", "found")
SPOTTER_FEATURES = ("spotter_action", "spotter_pass", "spotter_offset")


def spotter_features(evidence: SpotterEvidence | None) -> dict[str, float]:
    if evidence is None:
        return {"spotter_action": 0.0, "spotter_pass": 0.0, "spotter_offset": 1.0}
    return {"spotter_action": evidence.action, "spotter_pass": evidence.pass_prob,
            "spotter_offset": min(abs(evidence.offset), SPOTTER_RADIUS) / SPOTTER_RADIUS}


def feature_vector(event: TrajectoryEvent, interaction: Interaction | None,
                   names: tuple[str, ...], spotter: SpotterEvidence | None = None) -> np.ndarray:
    t = event.features()
    i = interaction.features() if interaction is not None else Interaction().features()
    values = {
        "log_gain": np.log1p(t["gain"]),
        "log_f": np.log1p(t["f_stat"]),
        "delta_v_log": np.log1p(t["delta_v"]),
        "angle": t["angle_deg"] / 180.0,
        "speed_out_log": np.log1p(t["speed_out"]),
        "residual_log": np.log1p(t["residual_px"]),
        "gap_max": min(max(t["gap_before"], t["gap_after"]), 10.0) / 10.0,
        "kick": t["kick"],
        "onset": t["onset"],
        **i,
        **spotter_features(spotter),
    }
    return np.array([float(values[n]) for n in names])


@dataclass
class TouchModel:
    """Logistic regression on standardised features."""

    features: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float
    #: Where the weights come from (fitted on what, when; or hand-set).
    provenance: dict = field(default_factory=dict)
    #: The same of a touch the spotter found with no break near it, from
    #: ``ALONE_FEATURES`` (``None``: ``SPOTTER_ALONE_WEIGHT``).
    alone: TouchModel | None = None

    def probability(self, x: np.ndarray) -> np.ndarray:
        z = ((np.atleast_2d(x) - self.mean) / self.scale) @ self.weights + self.bias
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def to_json(self) -> dict:
        return {"features": list(self.features), "mean": self.mean.tolist(), "scale": self.scale.tolist(),
                "weights": self.weights.tolist(), "bias": self.bias, "provenance": self.provenance,
                **({"alone": self.alone.to_json()} if self.alone is not None else {})}

    @classmethod
    def from_json(cls, data: dict) -> TouchModel:
        return cls(tuple(data["features"]), np.array(data["mean"], float), np.array(data["scale"], float),
                   np.array(data["weights"], float), float(data["bias"]), dict(data.get("provenance") or {}),
                   cls.from_json(data["alone"]) if data.get("alone") else None)


def fit_model(x: np.ndarray, y: np.ndarray, names: tuple[str, ...], l2: float = 1.0, provenance: dict | None = None,
              iterations: int = 50) -> TouchModel:
    """Logistic regression by Newton's method with an L2 penalty on the
    weights (not the bias), on standardised features."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-9] = 1.0
    z = (x - mean) / scale
    a = np.hstack([z, np.ones((len(z), 1))])
    w = np.zeros(a.shape[1])
    penalty = np.eye(a.shape[1]) * l2
    penalty[-1, -1] = 0.0
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-np.clip(a @ w, -30, 30)))
        gradient = a.T @ (p - y) + penalty @ w
        hessian = (a * (p * (1 - p))[:, None]).T @ a + penalty
        step = np.linalg.solve(hessian + np.eye(len(w)) * 1e-9, gradient)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return TouchModel(names, mean, scale, w[:-1], float(w[-1]),
                      {**(provenance or {}), "fitted_at": datetime.now(timezone.utc).isoformat(), "samples": int(len(y)),
                       "positives": int(y.sum()), "l2": l2})


def model_names(with_interaction: bool, with_spotter: bool = False) -> tuple[str, ...]:
    return (TRAJECTORY_FEATURES + (INTERACTION_FEATURES if with_interaction else ())
            + (SPOTTER_FEATURES if with_spotter else ()))


def model_key(with_interaction: bool, with_spotter: bool = False) -> str:
    """The model's entry in ``touch_model.json``."""
    return ("with_interaction" if with_interaction else "trajectory_only") + ("+spotter" if with_spotter else "")


def hand_model(with_interaction: bool, with_spotter: bool = False) -> TouchModel:
    """Unmeasured weights: a clear break is likely a touch, more so with a
    foot or head at it, and more so (and with more weight) where the
    spotter sees an action."""
    names = model_names(with_interaction, with_spotter)
    raw = {"log_gain": 1.5, "log_f": 0.5, "delta_v_log": 1.0, "kick": 0.3, "residual_log": -0.5, "onset": 5.0,
           "distance": -4.0, "found": 1.0, "is_foot": 0.5, "foot_speed": 2.0, "foot_agreement": 0.5,
           "spotter_action": 8.0, "spotter_pass": 1.0, "spotter_offset": -0.5}
    centre = {"log_gain": 3.0, "log_f": 2.5, "delta_v_log": 1.5, "distance": 0.3, "spotter_action": 0.35}
    weights = np.array([raw.get(n, 0.0) for n in names])
    mean = np.array([centre.get(n, 0.0) for n in names])
    return TouchModel(names, mean, np.ones(len(names)), weights, -0.5, {"source": "hand-set, not measured"})


_LOADED: dict[str, TouchModel] = {}


def default_model(with_interaction: bool = True, path: Path = MODEL_PATH, with_spotter: bool = False) -> TouchModel:
    """The fitted model in ``touch_model.json`` (its entry for these
    inputs, ``model_key``), else the hand-set one."""
    key = f"{path}:{with_interaction}:{with_spotter}"
    if key not in _LOADED:
        model = None
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            entry = data.get(model_key(with_interaction, with_spotter))
            if entry:
                model = TouchModel.from_json(entry)
        _LOADED[key] = model or hand_model(with_interaction, with_spotter)
    return _LOADED[key]


@dataclass
class Touch:
    time: float
    frame: int
    #: Where the ball was (``None`` for a spotter touch with no ball seen).
    point: tuple[float, float] | None
    confidence: float
    kind: TouchKind
    #: Who touched it and with what, when someone was near.
    track_id: int | None
    box: tuple[float, float, float, float] | None
    part: str | None
    #: Which estimate gave ``frame``.
    frame_source: FrameSource
    #: The break in the ball's path (``None``: found by the spotter alone).
    event: TrajectoryEvent | None
    interaction: Interaction | None
    spotter: SpotterEvidence | None = None
    #: The spotter's action, when it is sure enough (``ACTION_MIN``).
    action: str | None = None
    #: Stage 2 (``passes.refine``): every frame of the window around the
    #: candidate with its probability, and stage 1's own frame.
    refinement: Refinement | None = None
    stage1_frame: int | None = None


def action_of(spotter: SpotterEvidence | None) -> str | None:
    return spotter.best if spotter is not None and spotter.best_prob >= ACTION_MIN else None


def touch_kind(event: TrajectoryEvent | None, spotter: SpotterEvidence | None = None) -> TouchKind:
    """``pass`` when the spotter's action sends the ball away, ``touch``
    when it keeps it (a dribble, a block); otherwise by how fast the ball
    left."""
    action = action_of(spotter)
    if action in PASS_ACTIONS:
        return "pass"
    if action in TOUCH_ACTIONS or event is None:
        return "touch"
    if event.speed_out_ms is not None:
        return "pass" if event.speed_out_ms >= PASS_SPEED_MS else "touch"
    return "pass" if event.speed_out >= PASS_SPEED_PX else "touch"


def contact_frame(event: TrajectoryEvent, interaction: Interaction | None, rule: FrameRule = "trajectory",
                  near: float = 0.15, spotter: SpotterEvidence | None = None,
                  fallback: FrameRule = "trajectory") -> tuple[int, FrameSource]:
    """The contact frame by ``rule``: the trajectory's; the frame where
    the toucher's foot was nearest the detected ball (when it was within
    ``near`` body heights, else the trajectory's); ``combined``: that
    frame when it is within one frame of the trajectory's; or ``spotter``:
    the spotter's peak when there is one within ``SPOTTER_RADIUS`` frames
    of the trajectory's (``spotter`` is the evidence around
    ``event.frame``), else by ``fallback``."""
    if rule == "spotter":
        if (spotter is not None and spotter.peak and spotter.action >= SPOTTER_FRAME_MIN
                and abs(spotter.offset) <= SPOTTER_RADIUS):
            return event.frame + spotter.offset, "spotter"
        rule = fallback
    closest = interaction.closest_frame if interaction is not None else None
    usable = closest is not None and interaction.closest_distance <= near
    if rule == "interaction" and usable:
        return int(closest), "interaction"
    if rule == "combined" and usable and abs(closest - event.frame) <= 1:
        return int(closest), "interaction"
    return event.frame, "trajectory"


def score(event: TrajectoryEvent, interaction: Interaction | None, model: TouchModel | None = None,
          rule: FrameRule = "trajectory", spotter: SpotterEvidence | None = None,
          fallback: FrameRule = "trajectory") -> Touch:
    model = model or default_model(interaction is not None, with_spotter=spotter is not None)
    confidence = float(model.probability(feature_vector(event, interaction, model.features, spotter))[0])
    frame, source = contact_frame(event, interaction, rule, spotter=spotter, fallback=fallback)
    found = interaction is not None and np.isfinite(interaction.distance)
    return Touch(time=event.time, frame=frame, point=event.point, confidence=round(confidence, 4),
                 kind=touch_kind(event, spotter), track_id=interaction.track_id if found else None,
                 box=interaction.box if found else None, part=interaction.part if found else None,
                 frame_source=source, event=event, interaction=interaction, spotter=spotter,
                 action=action_of(spotter))


#: A spotter touch's confidence is its "any action" score times this: on
#: the first three labelled clips only 1 of 6 was a contact, so they are
#: hidden by default (below ``DEFAULT_THRESHOLD``), but kept.
SPOTTER_ALONE_WEIGHT = 0.25
ALONE_FEATURES = ("spotter_action", "spotter_pass")


def spotter_touch(frame: int, spotter: SpotterEvidence, point: tuple[float, float] | None,
                  interaction: Interaction | None, model: TouchModel | None = None) -> Touch:
    """A touch the spotter found with no break in the ball's path near it
    (the ball hidden, or not detected). ``model``: how likely it is one
    (``TouchModel.alone``); without it, the spotter's "any action" score
    scaled by ``SPOTTER_ALONE_WEIGHT``."""
    found = interaction is not None and np.isfinite(interaction.distance)
    seen = spotter_features(spotter)
    confidence = (spotter.action * SPOTTER_ALONE_WEIGHT if model is None
                  else float(model.probability(np.array([seen[n] for n in model.features]))[0]))
    return Touch(time=float(frame), frame=frame, point=point,
                 confidence=round(confidence, 4),
                 kind=touch_kind(None, spotter), track_id=interaction.track_id if found else None,
                 box=interaction.box if found else None, part=interaction.part if found else None,
                 frame_source="spotter", event=None, interaction=interaction, spotter=spotter,
                 action=action_of(spotter))
