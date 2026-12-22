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
  (``TrackColours``: kits fitted on every observation, each observation's
  team averaged along its track over a second either side);
- ``along``: one frame's close calls settled by the people's tracks;
- ``models``: the result, ``TeamClassification``.

Measured on SoccerNet GSR in docs/experiments/team-classification.md.
Clothing segmentation and learned appearance embeddings are the next
step; they would replace ``colours`` and keep the rest.

Command line: ``python -m backend.vision.teams IMAGE...``.
"""

from .along import TrackTeam, settle_close_calls
from .assign import (
    DEFAULT_PEOPLE,
    OFFICIAL_ROLES,
    TEAM_ROLES,
    Candidate,
    PeopleSettings,
    TrackColours,
    classify,
    classify_frame,
    corrections_of,
    frame_candidates,
    refit,
    with_corrections,
)
from .classify import DEFAULT_TEAMS, TeamFit, TeamSettings, fit_teams
from .colours import DEFAULT_COLOURS, ClothingColours, ColourSettings, GrassColour, describe, grass_colour
from .kmeans import KMeansResult, kmeans
from .models import (
    TEAM_LABELS,
    NoTeamReason,
    TeamClassification,
    TeamId,
    TeamKit,
    TeamMember,
    TeamMethod,
    TeamSegment,
)

__all__ = [
    "DEFAULT_COLOURS",
    "DEFAULT_PEOPLE",
    "DEFAULT_TEAMS",
    "OFFICIAL_ROLES",
    "TEAM_LABELS",
    "TEAM_ROLES",
    "Candidate",
    "ClothingColours",
    "ColourSettings",
    "GrassColour",
    "KMeansResult",
    "NoTeamReason",
    "PeopleSettings",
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
    "classify",
    "classify_frame",
    "corrections_of",
    "describe",
    "fit_teams",
    "frame_candidates",
    "grass_colour",
    "kmeans",
    "refit",
    "settle_close_calls",
    "with_corrections",
]
