"""Teams for the people of one frame, or for tracks.

``classify`` turns **candidates** (one per detection:
role, score, clothing-colour feature) into a ``TeamClassification``:

- **players** (and plain "person" detections, from a detector without
  roles) are clustered into two kits; only those scoring at least
  ``fit_confidence`` and hidden at most ``fit_max_covered`` behind another
  person shape the kits, and every player with a feature gets the nearer
  kit's team;
- **goalkeepers** wear a kit neither team wears, so get no team from
  colour (on GSR, neither the nearer kit nor the nearer team's position
  picks a goalkeeper's team reliably: docs/experiments/team-classification.md);
- **referees and other people** get no team;
- **corrections** (``corrections``: key to team 0 or 1, or ``None`` for
  no team) override all of that, and the corrected players stay fixed in
  their team while the kits are fitted, so they guide the rest.

``frame_candidates`` describes one frame's detections.

``TrackColours`` collects colours while tracking, and ``classify_tracks``
puts the tracks in teams:

- the two kits are fitted once on every described observation, so the
  team numbers hold through the tracked window;
- the observations whose colours are surest then teach what the two teams
  look like in this clip (``appearance``), with the embeddings the tracker
  made (``look``); without them, the colours are used alone;
- each observation is given the odds of its team from its whole track, in
  which a switch to another person is possible but seldom (``steady``). One
  team for the whole track would be best if tracks never switched people,
  but the tracker's main error is a switch between two overlapping players
  of different teams (docs/experiments/team-classification.md);
- each track's team is the team of most of its frames, and its
  ``segments`` show any change of team along it;
- a track set by hand has that team in every frame. It teaches the others
  nothing: tried on annotated matches, one correction more often made
  others worse than better.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import cv2
import numpy as np

from ..detection.classes import DetectionClass
from ..detection.masks import decode as decode_mask
from ..detection.models import BoundingBox, Detection
from ..detection.roles import covered_share
from .appearance import DEFAULT_APPEARANCE, AppearanceSettings, appearance_lean, own_examples
from .classify import DEFAULT_TEAMS, FREE, NO_TEAM, TeamFit, TeamSettings, fit_teams
from .colours import DEFAULT_COLOURS, ColourSettings, describe, grass_colour, hex_colour
from .models import TEAM_LABELS, FrameOdds, TeamClassification, TeamKit, TeamMember, TeamMethod, TeamSegment
from .steady import DEFAULT_STEADY, SURE_ODDS, SteadySettings, chance_right, steady

#: Roles clustered into teams. ``person`` is a detector without roles.
TEAM_ROLES: tuple[str, ...] = ("player", "person")
#: Roles that never get a team automatically.
OFFICIAL_ROLES: tuple[str, ...] = ("referee", "other_person")


@dataclass(frozen=True)
class PeopleSettings:
    #: Players at least this confident, and at most this hidden behind
    #: another person (share of their box), shape the kits.
    fit_confidence: float = 0.3
    fit_max_covered: float = 0.3
    #: Use detections' segmentation masks for the clothing pixels.
    use_masks: bool = True


DEFAULT_PEOPLE = PeopleSettings()


@dataclass(frozen=True)
class Candidate:
    """One person (or track) to put in a team."""

    key: str
    class_name: DetectionClass
    confidence: float
    feature: np.ndarray | None
    swatch: np.ndarray | None = None
    #: Largest share of the box hidden behind another person's box.
    covered: float = 0.0
    #: How much the candidate counts when fitting (a track: frames averaged).
    weight: float = 1.0
    box: BoundingBox | None = None
    observations: int | None = None
    masked: bool = False


def classify(candidates: Sequence[Candidate], corrections: Mapping[str, int | None] | None = None,
             previous: Mapping[str, int | None] | None = None, team_settings: TeamSettings = DEFAULT_TEAMS,
             colour_settings: ColourSettings = DEFAULT_COLOURS,
             people: PeopleSettings = DEFAULT_PEOPLE) -> TeamClassification:
    """See the module doc. ``previous`` (key to team) keeps team A as team A
    when a classification is redone."""
    start = time.perf_counter()
    corrections = dict(corrections or {})
    previous = dict(previous or {})
    n = len(candidates)
    size = next((len(c.feature) for c in candidates if c.feature is not None), 1)
    x = np.zeros((n, size))
    valid = np.zeros(n, bool)
    for i, c in enumerate(candidates):
        if c.feature is not None:
            x[i] = c.feature
            valid[i] = True
    role = np.array([c.class_name in TEAM_ROLES for c in candidates], bool)
    confidence = np.array([c.confidence for c in candidates], np.float64)
    covered = np.array([c.covered for c in candidates], np.float64)
    usable = role & (confidence >= people.fit_confidence) & (covered <= people.fit_max_covered)
    # Only corrected players shape the kits: a goalkeeper put in a team
    # by hand still wears another kit.
    fixed = np.array([FREE if c.key not in corrections else NO_TEAM if corrections[c.key] is None or not role[i]
                      else int(corrections[c.key]) for i, c in enumerate(candidates)], np.int64)
    prev = np.array([-1 if previous.get(c.key) is None else int(previous[c.key]) for c in candidates], np.int64)
    weights = np.array([c.weight for c in candidates], np.float64)
    fit = fit_teams(x, valid, usable, role, fixed, prev, weights, team_settings)

    members = []
    for i, c in enumerate(candidates):
        reason = None
        automatic = int(fit.nearest[i]) if fit.centres is not None and valid[i] and role[i] else None
        if c.class_name == "goalkeeper":
            reason, automatic = "goalkeeper", None
        elif c.class_name in OFFICIAL_ROLES or not role[i]:
            reason, automatic = "not_player", None
        elif not valid[i]:
            reason = "no_colour"
        elif fit.centres is None:
            reason = "too_few"
        elif fit.outlier[i]:
            reason, automatic = "outlier", None
        corrected = c.key in corrections
        team = corrections[c.key] if corrected else automatic
        margin = None if automatic is None or not np.isfinite(fit.margin[i]) else float(np.clip(fit.margin[i], 0, 1))
        uncertain = (not corrected and automatic is not None
                     and (fit.one_kit or (margin is not None and margin < team_settings.uncertain_margin)))
        members.append(TeamMember(
            key=c.key, class_name=c.class_name, team=team, source="corrected" if corrected else "automatic",
            automatic_team=automatic, reason=reason if team is None or corrected else None,
            margin=None if margin is None else round(margin, 4), uncertain=bool(uncertain),
            distances=(None if not valid[i] or fit.centres is None
                       else (round(float(fit.distances[i, 0]), 4), round(float(fit.distances[i, 1]), 4))),
            fitted=bool(fit.fitted[i]), colour=None if c.swatch is None else hex_colour(c.swatch),
            feature=None if c.feature is None else [round(float(v), 5) for v in c.feature],
            box=c.box, observations=c.observations, confidence=round(float(c.confidence), 4)))

    teams = []
    if fit.centres is not None:
        for t in (0, 1):
            fitted = [candidates[i].swatch for i in range(n)
                      if fit.fitted[i] and fit.teams[i] == t and candidates[i].swatch is not None]
            teams.append(TeamKit(team=t, label=TEAM_LABELS[t],
                                 colour=hex_colour(np.median(np.array(fitted), axis=0)) if fitted else None,
                                 members=sum(1 for m in members if m.team == t), fitted=len(fitted)))
    warnings = _warnings(fit.centres is None, fit.one_kit, members, "players")
    return TeamClassification(
        created_at=datetime.now(timezone.utc),
        method=TeamMethod(colour_settings=_plain(asdict(colour_settings)), team_settings=_plain(asdict(team_settings)),
                          masked=sum(1 for c in candidates if c.masked)),
        teams=teams, members=members,
        separation=None if fit.separation is None else round(fit.separation, 4), one_kit=bool(fit.one_kit),
        warnings=warnings, elapsed_s=round(time.perf_counter() - start, 4))


def refit(result: TeamClassification, corrections: Mapping[str, int | None],
          team_settings: TeamSettings = DEFAULT_TEAMS, people: PeopleSettings = DEFAULT_PEOPLE) -> TeamClassification:
    """The classification redone from its stored features with these
    corrections (all of them: a member left out is automatic again)."""
    candidates = [Candidate(key=m.key, class_name=m.class_name, confidence=m.confidence or 0.0,
                            feature=None if m.feature is None else np.array(m.feature),
                            swatch=None if m.colour is None else _rgb(m.colour),
                            covered=0.0 if m.fitted or m.class_name not in TEAM_ROLES else 1.0,
                            weight=float(m.observations or 1), box=m.box, observations=m.observations)
                  for m in result.members]
    # Members that did not shape the kits before (hidden, or not confident)
    # are kept out again through ``covered``; colour settings are unchanged.
    colour = ColourSettings(**{k: tuple(v) if isinstance(v, list) else v
                               for k, v in result.method.colour_settings.items()})
    redone = classify(candidates, corrections, {m.key: m.automatic_team for m in result.members}, team_settings,
                      colour, people)
    return redone.model_copy(update={"method": redone.method.model_copy(update={"masked": result.method.masked})})


def corrections_of(result: TeamClassification) -> dict[str, int | None]:
    return {m.key: m.team for m in result.members if m.source == "corrected"}


def _rgb(colour: str) -> np.ndarray:
    return np.array([int(colour[k:k + 2], 16) for k in (1, 3, 5)], np.float64)


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    return value


# --- one frame ---------------------------------------------------------------


def frame_candidates(image_rgb: np.ndarray, detections: Sequence[Detection],
                     colour_settings: ColourSettings = DEFAULT_COLOURS,
                     people: PeopleSettings = DEFAULT_PEOPLE) -> list[Candidate]:
    """One candidate per person among ``detections`` (the ball is left out)."""
    persons = [d for d in detections if d.class_name != "ball"]
    if not persons:
        return []
    boxes = np.array([d.box.as_list() for d in persons], np.float64)
    masks = None
    if people.use_masks and any(d.mask is not None for d in persons):
        masks = [_mask(d, image_rgb.shape[:2]) for d in persons]
    colours = describe(image_rgb, boxes, masks, colour_settings, partly=[d.put_back is not None for d in persons])
    covered = covered_share(boxes, np.array([d.confidence >= people.fit_confidence for d in persons]))
    return [Candidate(key=d.id, class_name=d.class_name, confidence=d.confidence,
                      feature=colours.features[i] if colours.valid[i] else None,
                      swatch=colours.swatches[i] if colours.valid[i] else None, covered=float(covered[i]),
                      box=d.box, masked=bool(colours.masked[i]))
            for i, d in enumerate(persons)]


def _mask(detection: Detection, shape: tuple[int, int]) -> np.ndarray | None:
    if detection.mask is None or tuple(detection.mask.size) != tuple(shape):
        return None
    try:
        return decode_mask(detection.mask)
    except ValueError:
        return None


def classify_frame(image_rgb: np.ndarray, detections: Sequence[Detection],
                   corrections: Mapping[str, int | None] | None = None,
                   previous: Mapping[str, int | None] | None = None, team_settings: TeamSettings = DEFAULT_TEAMS,
                   colour_settings: ColourSettings = DEFAULT_COLOURS,
                   people: PeopleSettings = DEFAULT_PEOPLE) -> TeamClassification:
    start = time.perf_counter()
    result = classify(frame_candidates(image_rgb, detections, colour_settings, people), corrections, previous,
                      team_settings, colour_settings, people)
    return result.model_copy(update={"elapsed_s": round(time.perf_counter() - start, 4)})


# --- tracks ------------------------------------------------------------------


def colour_lean(fit: TeamFit) -> np.ndarray:
    """How much nearer each person's colours are to team 0's kit (1: on it,
    -1: on team 1's; 0: as near to both, or no colours or kits)."""
    if fit.centres is None:
        return np.zeros(len(fit.teams))
    d = np.nan_to_num(fit.distances)
    return (d[:, 1] - d[:, 0]) / np.maximum(d.sum(1), 1e-9)


def observation_odds(lean: np.ndarray, clear: np.ndarray, track: np.ndarray, covered: np.ndarray, time_s: np.ndarray,
                     embeddings: np.ndarray | None = None, known: np.ndarray | None = None,
                     appearance: AppearanceSettings = DEFAULT_APPEARANCE,
                     along: SteadySettings = DEFAULT_STEADY) -> np.ndarray:
    """Log-odds of team 0 for every observation of every track. ``lean``:
    ``colour_lean``; ``clear``: a confident player, who may teach;
    ``embeddings``: how each looks, where ``known``."""
    if embeddings is not None and known is not None and known.any():
        examples = own_examples(lean, clear & (covered <= appearance.max_covered), appearance)
        lean = lean + appearance.weight * appearance_lean(embeddings, known, examples, track, appearance)
    out = np.zeros(len(lean))
    for t in np.unique(track):
        rows = np.flatnonzero(track == t)
        rows = rows[np.argsort(time_s[rows], kind="stable")]
        out[rows] = steady(lean[rows], covered[rows], time_s[rows], along)
    return out


@dataclass
class TrackColours:
    """Collects every tracked person's clothing colours while tracking
    (``observe`` is called with each frame's image and people) and how they
    look (``look``, with the tracker's embeddings, where it made them), then
    puts the tracks in teams. ``every``: describe every Nth frame only."""

    colour_settings: ColourSettings = DEFAULT_COLOURS
    people: PeopleSettings = DEFAULT_PEOPLE
    every: int = 1
    _seen: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, float]] = field(default_factory=dict)
    _looks: dict[tuple[int, str], np.ndarray] = field(default_factory=dict)
    _frames: int = 0

    def look(self, frame_index: int, people: Sequence[Detection], embeddings: np.ndarray) -> None:
        for d, e in zip(people, embeddings):
            self._looks[(frame_index, d.id)] = np.asarray(e, np.float32)

    def observe(self, frame_index: int, image_rgb: np.ndarray, people: Sequence[Detection]) -> None:
        self._frames += 1
        if (self._frames - 1) % max(1, self.every) or not people:
            return
        boxes = np.array([d.box.as_list() for d in people], np.float64)
        hsv = cv2.cvtColor(np.ascontiguousarray(image_rgb), cv2.COLOR_RGB2HSV)
        colours = describe(image_rgb, boxes, None, self.colour_settings, hsv, grass_colour(hsv, self.colour_settings))
        covered = covered_share(boxes, np.array([d.confidence >= self.people.fit_confidence for d in people]))
        for i, d in enumerate(people):
            if colours.valid[i]:
                self._seen[(frame_index, d.id)] = (colours.features[i], colours.swatches[i], float(covered[i]))

    def classify_tracks(self, tracking, corrections: Mapping[str, int | None] | None = None,
                        previous: Mapping[str, int | None] | None = None, fps: float = 25.0,
                        team_settings: TeamSettings = DEFAULT_TEAMS) -> TeamClassification:
        """The tracks of ``tracking`` (``tracking.PlayerTracking``) in two
        teams; see the module doc. ``corrections`` and ``previous`` are keyed
        by track ID as text."""
        start = time.perf_counter()
        corrections = dict(corrections or {})
        previous = dict(previous or {})
        roles = {t.track_id: t.class_name for t in tracking.tracks}
        rows = [(o.track_id, o.frame_index, o.detection.confidence, seen, self._looks.get((o.frame_index, o.detection.id)))
                for o in tracking.observations
                if (seen := self._seen.get((o.frame_index, o.detection.id))) is not None]
        n = len(rows)
        track = np.array([r[0] for r in rows], np.int64)
        frame = np.array([r[1] for r in rows], np.int64)
        # No rows (nobody tracked, or nobody's clothing readable) leave no width to work out.
        x = np.array([r[3][0] for r in rows], np.float64).reshape(n, -1 if n else 1)
        player = np.array([roles[t] in TEAM_ROLES for t in track], bool)
        covered = np.array([r[3][2] for r in rows], np.float64)
        confident = player & (np.array([r[2] for r in rows]) >= self.people.fit_confidence)
        usable = confident & (covered <= self.people.fit_max_covered)
        fixed = np.full(n, FREE, np.int64)
        prev = np.full(n, -1, np.int64)
        for i, t in enumerate(track):
            key = str(int(t))
            if key in corrections:
                fixed[i] = NO_TEAM if corrections[key] is None else FREE
            if previous.get(key) is not None:
                prev[i] = int(previous[key])
        fit = fit_teams(x, np.ones(n, bool), usable, player, fixed, prev, settings=team_settings)
        lean = np.zeros(n) if fit.centres is None else np.nan_to_num(fit.distances[:, 1] - fit.distances[:, 0])
        spread = np.zeros(n) if fit.centres is None else np.nan_to_num(fit.distances.sum(1))
        known = np.array([r[4] is not None for r in rows], bool)
        size = next((len(r[4]) for r in rows if r[4] is not None), 1)
        looks = np.array([r[4] if r[4] is not None else np.zeros(size) for r in rows], np.float32).reshape(n, size)
        odds = observation_odds(colour_lean(fit), confident & (fixed != NO_TEAM), track, covered, frame / fps, looks, known)

        members = []
        switching = 0
        for t in tracking.tracks:
            key = str(t.track_id)
            idx = np.flatnonzero(track == t.track_id)
            idx = idx[np.argsort(frame[idx], kind="stable")]
            reason = None
            automatic = None
            segments = None
            margin = chance = along = None
            if t.class_name == "goalkeeper":
                reason = "goalkeeper"
            elif t.class_name not in TEAM_ROLES:
                reason = "not_player"
            elif not len(idx):
                reason = "no_colour"
            elif fit.centres is None:
                reason = "too_few"
            else:
                teams = np.where(odds[idx] > 0, 0, 1)
                segments = _runs(frame[idx], teams)
                automatic = int(np.bincount(teams, minlength=2).argmax())
                along = [FrameOdds(frame=int(f), odds=round(float(v), 1)) for f, v in zip(frame[idx], odds[idx])]
                chance = round(chance_right(float(np.median(np.abs(odds[idx][teams == automatic])))), 3)
                margin = float(abs(lean[idx].sum()) / max(spread[idx].sum(), 1e-9))
                switching += len(segments) > 1
            corrected = key in corrections
            team = corrections[key] if corrected else automatic
            uncertain = (not corrected and automatic is not None
                         and (fit.one_kit or len(segments or []) > 1 or chance < chance_right(SURE_ODDS)))
            swatches = [rows[i][3][1] for i in idx]
            members.append(TeamMember(
                key=key, class_name=t.class_name, team=team, source="corrected" if corrected else "automatic",
                automatic_team=automatic, reason=reason if team is None or corrected else None,
                margin=None if margin is None else round(min(max(margin, 0.0), 1.0), 4),
                uncertain=bool(uncertain), fitted=bool(fit.fitted[idx].any()) if len(idx) else False,
                colour=hex_colour(np.median(swatches, axis=0)) if swatches else None,
                observations=int(len(idx)), confidence=round(float(t.mean_confidence), 4), segments=segments,
                chance=chance, along=along))

        kits = []
        if fit.centres is not None:
            for team in (0, 1):
                swatches = [rows[i][3][1] for i in range(n) if fit.fitted[i] and fit.teams[i] == team]
                kits.append(TeamKit(team=team, label=TEAM_LABELS[team],
                                    colour=hex_colour(np.median(swatches, axis=0)) if swatches else None,
                                    members=sum(1 for m in members if m.team == team), fitted=len(swatches)))
        warnings = _warnings(fit.centres is None, fit.one_kit, members, "tracks")
        if switching:
            warnings.append(f"{switching} track{'s change' if switching > 1 else ' changes'} team part-way, most "
                            "likely where the tracker switched between two players; check "
                            f"{'them' if switching > 1 else 'it'}.")
        return TeamClassification(
            created_at=datetime.now(timezone.utc),
            method=TeamMethod(features="clothing colour histograms (shirt and shorts, grass removed)"
                                       + (", and appearance embeddings taught by the surest of them" if known.any() else ""),
                              clustering="k-means, two clusters, then each track as a chain that seldom changes person",
                              colour_settings=_plain(asdict(self.colour_settings)),
                              team_settings=_plain(asdict(team_settings))),
            teams=kits, members=members,
            separation=None if fit.separation is None else round(fit.separation, 4), one_kit=bool(fit.one_kit),
            warnings=warnings, elapsed_s=round(time.perf_counter() - start, 4))


def _runs(frames: np.ndarray, teams: np.ndarray) -> list[TeamSegment]:
    out: list[TeamSegment] = []
    for f, t in zip(frames.tolist(), teams.tolist()):
        if out and out[-1].team == t:
            out[-1] = out[-1].model_copy(update={"last_frame": f})
        else:
            out.append(TeamSegment(first_frame=f, last_frame=f, team=t))
    return out


def with_corrections(result: TeamClassification, corrections: Mapping[str, int | None]) -> TeamClassification:
    """``result`` with exactly these hand-set teams (a member left out is
    automatic again), without fitting the kits again: for tracks, whose
    kits come from thousands of observations that one correction would
    hardly move."""
    members = []
    for m in result.members:
        corrected = m.key in corrections
        team = corrections[m.key] if corrected else m.automatic_team
        uncertain = m.uncertain if m.source == "automatic" else bool(
            m.automatic_team is not None and (result.one_kit or len(m.segments or []) > 1 or (
                (m.margin or 0.0) < DEFAULT_TEAMS.uncertain_margin if m.chance is None
                else m.chance < chance_right(SURE_ODDS))))
        members.append(m.model_copy(update={"team": team, "source": "corrected" if corrected else "automatic",
                                            "uncertain": False if corrected else uncertain}))
    teams = [k.model_copy(update={"members": sum(1 for m in members if m.team == k.team)}) for k in result.teams]
    noun = "tracks" if any(m.segments is not None or m.observations is not None for m in members) else "players"
    warnings = [w for w in result.warnings if "goalkeeper" not in w]
    keepers = _warnings(False, False, members, noun)
    return result.model_copy(update={"members": members, "teams": teams, "warnings": warnings + keepers})


def _warnings(too_few: bool, one_kit: bool, members: Sequence[TeamMember], noun: str) -> list[str]:
    out = []
    if too_few:
        out.append(f"Too few players with a visible kit to find two teams; set the {noun}' teams by hand.")
    elif one_kit:
        out.append("The two kits found are much alike: perhaps only one team is in view, or the teams "
                   "wear similar colours. Check the teams.")
    keepers = sum(1 for m in members if m.reason == "goalkeeper" and m.source == "automatic")
    if keepers:
        out.append(f"{keepers} goalkeeper{'s' if keepers > 1 else ''} without a team: a goalkeeper's kit "
                   "matches neither team, so set it by hand.")
    return out
