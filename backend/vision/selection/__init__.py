"""Offside selection: which people of the incident frame, and which ball
position, the offside workflow uses.

- ``models``: the people and ball on the pitch (each one object of the 3D
  scene, under one key) and the selection: attacking team and direction,
  passer, attackers, potentially relevant defenders, ball;
- ``suggest``: the system's suggestion from where everyone stands;
- ``compose``: the suggestion with the user's corrections on top.

Placing the people and ball (detections, teams, ground positions and the
calibration) and storing the corrections is the API's
(``backend/api/selection.py``).
"""

from .compose import Corrections, compose
from .models import (
    BALL_RADIUS_M,
    AttackChoice,
    AttackDirection,
    ConfirmedHow,
    OffsideRole,
    OffsideSelection,
    PlacementMethod,
    ReceiverChance,
    ReceiverSuggestion,
    SceneBall,
    SceneCamera,
    ScenePerson,
    SelectionMember,
    SelectionSettings,
    SuggestionLine,
)
from .suggest import ELIGIBLE_CLASSES, Fixed, Suggestion, depth_of, suggest

__all__ = [
    "BALL_RADIUS_M",
    "ELIGIBLE_CLASSES",
    "AttackChoice",
    "AttackDirection",
    "Corrections",
    "Fixed",
    "ConfirmedHow",
    "OffsideRole",
    "OffsideSelection",
    "PlacementMethod",
    "ReceiverChance",
    "ReceiverSuggestion",
    "SceneBall",
    "SceneCamera",
    "ScenePerson",
    "SelectionMember",
    "SelectionSettings",
    "Suggestion",
    "SuggestionLine",
    "compose",
    "depth_of",
    "suggest",
]
