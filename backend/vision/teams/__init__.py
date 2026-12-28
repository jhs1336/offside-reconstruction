"""Team classification: which team each player is on, from clothing colour.

Detection (``backend.vision.detection``) says who is a player; this says
whose. A first, simple method:

- ``colours``: a colour histogram of each player's shirt and shorts, with
  the grass (measured per frame) and, as far as the box allows, the
  background left out; a segmentation mask, when the detection has one,
  limits it to the person's own pixels;
- ``kmeans`` / ``classify``: the players' histograms clustered into two
  kits with k-means, and each player given the nearer kit's team, with a
  margin saying how clear-cut that was;
- ``assign``: the roles around it (goalkeepers and officials get no team
  from colour), the user's corrections (fixed in their team while the
  kits are fitted), one frame's detections (``classify_frame``) or tracks
  (``TrackColours``: kits fitted on every observation, then ``appearance``
  and ``steady``);
- ``appearance``: what the two teams look like in this clip, learnt from the
  observations whose colours are surest, with the tracker's embeddings;
- ``steady``: a person's team held along their track, unless the track
  changes person;
- ``along``: one frame's teams settled by the people's tracks;
- ``models``: the result, ``TeamClassification``.

Measured on SoccerNet GSR in docs/experiments/team-classification.md.

Command line: ``python -m backend.vision.teams IMAGE...``.
"""

from .along import TrackTeam, chance_of, numbered_otherwise, settle_teams, sure_at, team_at
from .appearance import DEFAULT_APPEARANCE, AppearanceSettings, appearance_lean, own_examples
from .assign import (
    DEFAULT_PEOPLE,
    OFFICIAL_ROLES,
    TEAM_ROLES,
    Candidate,
    PeopleSettings,
    TrackColours,
    classify,
    classify_frame,
    colour_lean,
    corrections_of,
    frame_candidates,
    observation_odds,
    refit,
    with_corrections,
)
from .classify import DEFAULT_TEAMS, TeamFit, TeamSettings, chance_by_margin, fit_teams
from .colours import DEFAULT_COLOURS, ClothingColours, ColourSettings, GrassColour, describe, grass_colour
from .kmeans import KMeansResult, kmeans
from .models import (
    TEAM_LABELS,
    FrameOdds,
    NoTeamReason,
    TeamClassification,
    TeamId,
    TeamKit,
    TeamMember,
    TeamMethod,
    TeamSegment,
)
from .steady import DEFAULT_STEADY, SURE_ODDS, SteadySettings, chance_right, steady

__all__ = [
    "DEFAULT_APPEARANCE",
    "DEFAULT_COLOURS",
    "DEFAULT_PEOPLE",
    "DEFAULT_STEADY",
    "DEFAULT_TEAMS",
    "OFFICIAL_ROLES",
    "SURE_ODDS",
    "TEAM_LABELS",
    "TEAM_ROLES",
    "AppearanceSettings",
    "Candidate",
    "ClothingColours",
    "ColourSettings",
    "FrameOdds",
    "GrassColour",
    "KMeansResult",
    "NoTeamReason",
    "PeopleSettings",
    "SteadySettings",
    "TeamClassification",
    "TeamFit",
    "TeamId",
    "TeamKit",
    "TeamMember",
    "TeamMethod",
    "TeamSegment",
    "TeamSettings",
    "TrackColours",
    "TrackTeam",
    "appearance_lean",
    "chance_by_margin",
    "chance_of",
    "chance_right",
    "classify",
    "classify_frame",
    "colour_lean",
    "corrections_of",
    "describe",
    "fit_teams",
    "frame_candidates",
    "grass_colour",
    "kmeans",
    "numbered_otherwise",
    "observation_odds",
    "own_examples",
    "refit",
    "settle_teams",
    "steady",
    "sure_at",
    "team_at",
    "with_corrections",
]
