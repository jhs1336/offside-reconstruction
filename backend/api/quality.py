"""``GET /api/incidents/{id}/quality``: how good the reconstruction is, stage by
stage and as a whole, and whether there is enough to give a meaningful answer.

Every stage of the pipeline that has been made gets a score from 0 to 100, its
weakest factor's, with what was found and where the score comes from
(``backend.vision.quality``). The incident's own ``score`` is not one of them: it
comes from the error at the line and from everything that could be wrong and
would move the line (``quality.combine``), and ``losses`` says which stage took
how much of it.

**It is about the reconstruction, not about a verdict.** Whether someone is
offside is in their answer and its ±; the score is the same whoever is looked at.
It is judged by every attacker, each counting by how near the line they are, and
by the opponents who set the line or might; the stages by those of them it
hangs on most, and while there is no line by everyone who takes part. What the
user confirms (``api.confirmations``) is as good as certain, but it does not make
anything more exact than its ± says.

**What the user has before their eyes is not counted**: which team attacks which
goal, who the attackers are, and who the line is drawn through, unless their team
is a close call. They would not go on from a wrong one. Where the system cannot
tell who attacks there is no verdict until they have said so (``offside.doubts``).

``checks`` are about one attacker (``about``): what could change their verdict,
that no ± counts, and that the user can see and confirm. ``raises`` are the same for
the score: whatever lowers it that a look would settle, also where it is likely
right, so that nothing is named as lowering it without a way to say it is right.

The ``verdict`` says whether there is ``enough`` to go on. It is ``insufficient``
when a part is missing or everyone's answer is withheld (``offside.doubts``).
``pipeline`` says what is missing or out of date; this says how good what is
there is. Nothing is made or changed here.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

import numpy as np
from fastapi import APIRouter, HTTPException, Request, status

from backend.vision.detection.roles import covered_share
from backend.vision.offside import AttackerMargin, Unfound, moved_by
from backend.vision.offside.uncertainty import (
    CALIBRATION_SCALE,
    CONFIRMED_SCALE,
    DEFAULT_SIGMA_M,
    PERSON_SPEED_M_S,
    RANGE_SIGMAS,
    ball_sigma_px,
    contact_sigma_frames,
)
from backend.vision.quality import (
    Check,
    Combined,
    ErrorPart,
    Factor,
    IncidentQuality,
    Measured,
    Reason,
    Risk,
    Someone,
    StageQuality,
    combine,
    errors_by_stage,
    incident_quality,
    mistakes,
    nobody_missed,
    scores,
    stage_quality,
)
from backend.vision.selection import ELIGIBLE_CLASSES, OffsideSelection, ScenePerson
from backend.vision.teams import chance_of
from backend.vision.teams.models import TEAM_LABELS

from . import answers, workspace
from . import selection as selection_api
from .bodies import _stale_reason
from .calibration import SHOT_NOTE
from .calibration_models import CalibrationRecord
from .incident_models import IncidentRecord
from .incident_store import CAMERA_TRACK_NAME, IncidentNotFoundError, IncidentStore
from .offside import DEFAULT_FRAME_RATE, FEW_MARKINGS, NOT_BY_EYE, against_the_pitch, build, own_lines, tracked_ball_px
from .offside_models import OffsideStatus
from .pipeline import PipelineStage, SuggestedMoment, _get, _moment
from .pose_landmarks import is_current as landmarks_current
from .world import choose_approach

router = APIRouter(tags=["quality"])

#: Someone is followed through the moment when their track has them in most
#: frames this many seconds either side of it.
AROUND_S = 1.0
#: A ball this many of its own and the line's sigmas behind the line does not
#: set it (as far as the 95% range).
BALL_AWAY_SIGMAS = 2.0
#: The pitch is asked about, however sure it is, where confirming it makes the ±
#: this much smaller (a share of it), for someone no further from the line than
#: this many times the ±: beyond, it changes nothing.
WORTH_NARROWING = 0.05
NEAR_THE_LINE = 2.0
#: The stages are judged by the attackers who count at least this much
#: (``scores.nearness``: within two metres of the line), or the nearest one.
COUNTS = 0.5
#: The ± is given in whole centimetres: less than this (m) does not show.
SHOWS_M = 0.005


@dataclass
class _Found:
    """What the stages are judged from."""

    store: IncidentStore
    incident: IncidentRecord
    ctx: selection_api.Context | None
    selection: OffsideSelection | None
    answer: OffsideStatus | None
    #: Those the reconstruction is judged by most, the nearest to the line first.
    attackers: list[AttackerMargin]
    #: The people the answer rests on, by key.
    people: list[str]
    #: The user said that the moment they chose is the right one.
    moment_kept: bool = False

    def of(self, what: Iterable, key: Callable = lambda x: x.key) -> list:
        return [x for x in what if key(x) in self.people]

    @property
    def others(self) -> list[str]:
        """Those who are not the attackers, whom the user can see to be that."""
        attack = {a.key for a in self.attackers}
        return [k for k in self.people if k not in attack] or self.people

    @property
    def everyone_marked(self) -> bool:
        return any(c.what == "everyone" for c in self.ctx.record.confirmed)


def _near(answer: OffsideStatus | None) -> list[AttackerMargin]:
    """The attackers nearest the line, on either side: at least one, if there is one."""
    all_ = sorted(answer.result.attackers, key=lambda a: abs(a.margin_m)) if answer is not None and answer.result is not None else []
    return [a for i, a in enumerate(all_) if i == 0 or scores.nearness(a.margin_m) >= COUNTS]


def _asked(answer: OffsideStatus | None, selection: OffsideSelection | None, about: str | None) -> AttackerMargin | None:
    """The attacker asked about, else the one the app opens on."""
    if answer is None or answer.result is None:
        return None
    all_ = answer.result.attackers
    receiver = selection.receiver.key if selection is not None and selection.receiver is not None else None
    for key in (about, receiver):
        if (found := next((a for a in all_ if a.key == key), None)) is not None:
            return found
    return next((a for a in all_ if a.selected), None) or next(iter(all_), None)


def _resting(selection: OffsideSelection | None, answer: OffsideStatus | None, attackers: list[AttackerMargin]) -> list[str]:
    if selection is None:
        return []
    out = [a.key for a in attackers]
    if attackers and answer is not None and answer.inputs is not None:
        second = answer.inputs.second_last
        if second is not None and second.key is not None:
            out += [second.key, *second.close]
            # Whoever is nearer the goal: without them, someone else is the second-last.
            rank = next((o.rank for o in answer.inputs.opponents if o.key == second.key), 0)
            out += [o.key for o in answer.inputs.opponents if o.rank < rank]
    else:
        out += [m.key for m in selection.members if m.role is not None] or [p.key for p in selection.people]
    return list(dict.fromkeys(out))


# --- the stages, one by one --------------------------------------------------------


def _of_the_moment(f: _Found, moment: PipelineStage, other: SuggestedMoment | None) -> list[Factor]:
    out = []
    if f.incident.candidate is not None:
        out.append(Factor(code="found", score=scores.MOMENT_FOUND, basis="measured", text="The best frame of a pass that was found"))
    elif moment.state == "improvable" and f.moment_kept:
        out.append(Factor(code="kept", score=scores.looked(scores.MOMENT_FOUND, True), basis="assumed", text="Chosen by you, and you said it is right"))
    elif moment.state == "improvable":
        out.append(Factor(code="other_frame", score=scores.another_moment(other.confidence if other is not None else 0.5),
                          basis="assumed", text=moment.reason or "The ball is touched at another frame"))
    elif moment.state == "missing":
        out.append(Factor(code="unchecked", score=scores.MOMENT_BY_HAND, basis="assumed", text="Chosen by you, and not checked against the ball"))
    elif moment.reason is not None:
        out.append(Factor(code="no_touch", score=0.5, basis="assumed", text="No touch of the ball was found near this frame"))
    else:
        out.append(Factor(code="checked", score=scores.MOMENT_FOUND, basis="partly", text="Chosen by you, and the ball is touched there"))
    fps = f.incident.timing.measured_frame_rate or DEFAULT_FRAME_RATE
    # Two people running against each other, over how far off the moment can be.
    moved = contact_sigma_frames(f.incident.candidate is not None) / fps * PERSON_SPEED_M_S * math.sqrt(2)
    out.append(Factor(code="frame_rate", score=scores.by_error(moved), basis="partly", text=f"{fps:.0f} frames a second"))
    return out


def _of_the_pitch(calibration: CalibrationRecord | None, off: bool, confirmed: bool, apart: bool = False) -> list[Factor]:
    """``off``: its camera does not follow its own lines. ``apart``: the
    frames around it place the pitch differently."""
    if calibration is None:
        return []
    out, automatic = [], calibration.automatic
    # As often as it is the right pitch at all, it is as exact as before.
    holds = _pitch_holds(calibration)
    surer = scores.looked(holds, confirmed) / holds if holds > 0 else 1.0
    said = ". You confirmed it" if confirmed else ""
    if automatic is not None:
        rating, by_user = automatic.confidence or "low", bool(automatic.corrections or automatic.line_corrections)
        if automatic.hypothesis == "track":
            out.append(Factor(code="from_track", score=min(1.0, scores.PITCH_FROM_TRACK[_from_track(automatic)] * surer), basis="measured",
                              text="Placed with the help of the frames around this one" + said))
        else:
            n = automatic.quality.markings_seen if automatic.quality is not None and not by_user else None
            lines = "" if n is None else f", with {n} line{'' if n == 1 else 's'} recognised"
            out.append(Factor(code="rating", score=min(1.0, scores.pitch(rating, n)[0] * surer), basis="measured", text=(
                f"Only {n} pitch line{'' if n == 1 else 's'} recognised, too few to place it" if n is not None and n < FEW_MARKINGS
                else {"high": "The lines fit well", "medium": "The lines fit, with some doubt",
                      "low": "The lines fit badly"}[rating] + lines) + said))
        missed = [c for c in (*automatic.corrections, *automatic.line_corrections) if not c.followed]
        if missed:
            out.append(Factor(code="not_followed", score=scores.looked(scores.PITCH_MISSES_MARKS, confirmed), basis="assumed",
                              text=f"It misses {len(missed)} of the lines and corners you placed"))
    else:
        rating = calibration.fit.quality.rating if calibration.fit is not None and calibration.fit.quality is not None else "fair"
        out.append(Factor(code="by_hand", score=min(1.0, scores.PITCH_BY_HAND[rating] * surer), basis="assumed", text={
            "good": "Your lines and corners agree", "fair": "Your lines and corners agree roughly",
            "poor": "Your lines and corners contradict each other",
            "unchecked": "Only as many lines and corners as it takes, so nothing checks them"}[rating] + said))
    camera = calibration.camera
    if camera is None or camera.status != "ok":
        out.append(Factor(code="no_camera", score=0.3, basis="assumed", text="No camera could be worked out, so heights are not known"))
    elif camera.quality is not None:
        out.append(Factor(code="camera", score=scores.CAMERA_RATED[camera.quality.rating], basis="measured", text={
            "good": "Heights above the pitch are reliable", "usable": "Heights above the pitch are less certain",
            "poor": "Heights above the pitch are not reliable"}[camera.quality.rating]))
    if apart:
        out.append(Factor(code="apart", score=scores.looked(scores.PITCH_APART, confirmed), basis="measured",
                          text="The frames around this one place the pitch differently" + said))
    if off:
        out.append(Factor(code="own_lines", score=0.4, basis="assumed", text="Its camera does not follow its own lines"))
    return out


def _of_the_people(f: _Found) -> list[Factor]:
    if f.ctx is None or f.selection is None:
        return []
    out = []
    found = {d.id: d for d in f.ctx.people}
    boxes = np.array([d.box.as_list() for d in f.ctx.people], np.float64).reshape(-1, 4)
    hidden = dict(zip(found, covered_share(boxes, np.ones(len(boxes), bool)))) if len(boxes) else {}
    for p in f.selection.people:
        if p.key not in f.others:
            continue
        d = found.get(p.key)
        if d is None or d.source == "corrected" or p.confirmed is not None:
            out.append(Factor(code="by_hand", score=1.0, basis="assumed", key=p.key, text=f"{p.key} is set by you"))
            continue
        out.append(Factor(code="score", score=_person_chance(f, p), basis="measured", key=p.key,
                          text=f"{p.key} was recognised{'' if d.confidence >= 0.7 else ' with some doubt'}"))
        share = float(hidden[p.key])
        if share > 0.2:
            out.append(Factor(code="hidden", score=scores.in_view(share), basis="measured", key=p.key,
                              text=f"{p.key} is {100 * share:.0f}% behind someone else"))
        tall = (d.box.y_max - d.box.y_min) / f.ctx.height
        out.append(Factor(code="size", score=scores.looked(scores.found(tall), f.everyone_marked), basis="measured", key=p.key,
                          text=f"{p.key} is {'small ' if tall < 0.08 else ''}in the picture ({d.box.y_max - d.box.y_min:.0f} px)"))
    inputs = f.answer.inputs if f.answer is not None else None
    if inputs is not None and inputs.attack is not None and len(inputs.opponents) < 2:
        n = len(inputs.opponents)
        out.append(Factor(code="opponents", score=0.45 * n, basis="assumed",
                          text="Only one defending player is in view" if n else "No defending player is in view"))
    if not out:
        out.append(Factor(code="nobody", score=0.0, basis="assumed", text="Nobody was found"))
    return out


def _person_chance(f: _Found, p: ScenePerson) -> float:
    """How likely someone who was found is a player."""
    d = next((d for d in f.ctx.people if d.id == p.key), None)
    return 1.0 if d is None or d.source == "corrected" or p.confirmed is not None else scores.detected(d.confidence)


def _team_chance(f: _Found, p: ScenePerson) -> float:
    """How likely someone is in the team they are taken to be in."""
    role = f.selection.member(p.key)
    if p.team_source == "corrected" or p.origin == "manual" or p.confirmed is not None or (role is not None and role.source == "corrected"):
        return 1.0
    if p.team is None:
        return 1.0 if p.class_name == "goalkeeper" else 0.5  # a goalkeeper belongs to the goal they stand at
    teams = f.ctx.teams.result if f.ctx.teams is not None else None
    chance = chance_of(teams.member(p.key) if teams is not None else None, f.ctx.settled_teams.get(p.key))
    if chance is None or (teams is not None and teams.one_kit):
        return 0.5
    return chance


def _of_the_teams(f: _Found) -> list[Factor]:
    if f.selection is None or (f.ctx.teams is None and all(p.team is None for p in f.selection.people)):
        return []
    out = []
    for p in f.selection.people:
        if p.key not in f.others:
            continue
        if p.team_source == "corrected":
            how = "is in the team you chose"
        elif p.confirmed is not None:
            how = "is in the team you confirmed"
        elif p.team is None:
            if p.class_name == "goalkeeper":
                continue
            how = "is in neither team"
        else:
            how = ("is a close call between the teams" if p.team_uncertain
                   else "has their team from the frames around" if p.key in f.ctx.settled_teams else "wears their team's colours")
        out.append(Factor(code="team", score=round(_team_chance(f, p), 3), basis="measured", key=p.key, text=f"{p.key} {how}"))
    alike = f.ctx.teams is not None and f.ctx.teams.result.one_kit
    if alike and any(p.team_source == "automatic" and p.confirmed is None for p in f.selection.people if p.key in f.others):
        out.append(Factor(code="alike", score=0.3, basis="assumed", text="The two kits look much alike"))
    return out


def _of_the_feet(f: _Found) -> list[Factor]:
    if f.ctx is None or f.selection is None:
        return []
    how = {"feet": "their feet", "temporal": "the frames around", "mask": "their outline", "hips": "their hips",
           "box": "the bottom of their box", "clicked": "where you clicked"}
    out = []
    for p in f.of(f.selection.people):
        sigma = (math.sqrt(max(p.covariance_m2[0][0], 0.0)) if p.covariance_m2 is not None
                 else p.uncertainty_m if p.uncertainty_m is not None else DEFAULT_SIGMA_M)
        out.append(Factor(code="place", score=scores.by_error(sigma), basis="partly", key=p.key,
                          text=f"{p.key} stands within about {100 * sigma:.0f} cm, from {how[p.method]}"))
    return out


def _of_the_camera(f: _Found) -> list[Factor]:
    record = selection_api._track_record(f.store, f.incident.id, CAMERA_TRACK_NAME, f.store.get_camera_track)
    if record is None:
        return []
    track = record.track
    if track.status != "ok" or track.position_m is None:
        return [Factor(code="failed", score=0.0, basis="assumed", text="The camera could not be followed")]
    out, at = [], f.incident.timing.frame_index
    frame = track.frame(at) if at is not None else None
    if frame is not None and frame.uncertainty is not None:
        px = frame.uncertainty.image_px * 960 / track.image_width
        out.append(Factor(code="exact", score=scores.camera_px(px), basis="assumed",
                          text="It is known where the camera points" if px <= 5 else "Where the camera points is uncertain"))
    seen = [t for t in track.frames if t.source in ("keyframe", "tracked")]
    share = len(seen) / max(len(track.frames), 1)
    out.append(Factor(code="followed", score=0.3 + 0.65 * share, basis="assumed", text=f"Followed in {100 * share:.0f}% of the frames"))
    if f.ctx is not None and f.ctx.track_problem in ("camera_off", "unreached", "no_camera"):
        out.append(Factor(code="other_pitch", score=0.3, basis="assumed", text="It does not agree with the pitch of this frame"))
    return out


def _of_the_tracks(f: _Found) -> list[Factor]:
    if f.ctx is None or f.ctx.tracks is None:
        return []
    record, out = f.ctx.tracks, []
    fps = f.incident.timing.measured_frame_rate or DEFAULT_FRAME_RATE
    near = [w.frame_index for w in record.result.frames if abs(w.frame_index - record.incident_frame_index) <= AROUND_S * fps]
    on = {key: track for track, key in selection_api._tracks_at(record, f.ctx.people).items()}
    seen: dict[int, int] = {}
    for o in record.result.observations:
        if near and near[0] <= o.frame_index <= near[-1]:
            seen[o.track_id] = seen.get(o.track_id, 0) + 1
    for d in f.of(f.ctx.people, lambda d: d.id):
        if d.id not in on:
            out.append(Factor(code="lost", score=0.4, basis="assumed", key=d.id, text=f"{d.id} was not followed"))
            continue
        share = min(1.0, seen.get(on[d.id], 0) / max(len(near), 1))
        out.append(Factor(code="followed", score=0.4 + 0.55 * share, basis="assumed", key=d.id,
                          text=f"{d.id} was followed through {100 * share:.0f}% of the second either side"))
    return out


def _of_the_places(f: _Found) -> list[Factor]:
    if f.ctx is None or f.ctx.track_positions is None:
        return []
    out, on = [], selection_api._tracked_ground(f.ctx)
    for d in f.of(f.ctx.people, lambda d: d.id):
        g = on.get(d.id)
        if g is None:
            out.append(Factor(code="none", score=0.4, basis="assumed", key=d.id, text=f"It is not known whether {d.id} is in the air"))
        else:
            out.append(Factor(code="place", score=scores.by_error(g.uncertainty_m), basis="partly", key=d.id,
                              text=f"{d.id} is {'in the air' if g.airborne else 'on the ground'}"))
    return out


def _of_the_ball(f: _Found) -> tuple[list[Factor], bool]:
    """Its factors, and whether the line could be at it."""
    if f.ctx is None or f.selection is None:
        return [], True
    ball, inputs = f.selection.ball, f.answer.inputs if f.answer is not None else None
    if ball is None:
        return [Factor(code="none", score=0.0, basis="assumed", key="ball", text="The ball was not found")], True
    out = []
    track = f.ctx.ball_track.result.at(f.ctx.ball_track.incident_frame_index) if f.ctx.ball_track is not None else None
    same = track is not None and math.dist((track.x, track.y), ball.image) <= selection_api.BALL_MATCH_PX
    if ball.source == "corrected":
        out.append(Factor(code="by_hand", score=0.95, basis="assumed", key="ball", text="The ball is where you put it"))
    elif ball.faint:
        out.append(Factor(code="faint", score=0.35, basis="assumed", key="ball", text="The ball is barely visible"))
    elif same:
        out.append(Factor(code="seen", score=track.reliability, basis="measured", key="ball", text={
            "detected": "The ball was seen in this frame", "flow": "The ball was followed into this frame",
            "interpolated": "The ball was seen before and after this frame",
            "predicted": "The ball was not seen in this frame"}[track.source]))
    else:
        out.append(Factor(code="seen", score=0.7, basis="assumed", key="ball",
                          text="The ball was seen in this frame, but not in those around it"))
    at, line = inputs.ball if inputs is not None else None, f.answer.result.line if f.answer is not None and f.answer.result is not None else None
    height = at.sigma_m if at is not None else None
    if at is not None and at.state in (None, "unknown"):
        out.append(Factor(code="height", score=0.4, basis="assumed", key="ball", text="It is not known whether the ball is in the air"))
    elif height is not None:
        out.append(Factor(code="height", score=scores.by_error(height), basis="partly", key="ball",
                          text=f"Its height leaves it within about {100 * height:.0f} cm along the pitch"))
    if at is None or line is None or line.set_by == "ball":
        return out, True
    if line.set_by == "user":
        return out, False
    away = line.attack_x_m - at.attack_x_m
    second = inputs.second_last.sigma_m if inputs.second_last is not None else None
    return out, away < BALL_AWAY_SIGMAS * math.hypot(height or 0.5, second or 0.0)


def _of_the_landmarks(f: _Found) -> list[Factor]:
    record = _get(f.store.get_pose_landmarks, f.incident.id)
    if record is None or f.ctx is None or not landmarks_current(record, f.ctx.detections):
        return []
    say = {"clear": "are clear", "crowded": "are close to someone else's", "sparse": "are mostly hidden",
           "doubtful": "may be someone else's"}
    return [Factor(code="landmarks", score=scores.LANDMARKS[p.association.status], basis="assumed", key=p.id,
                   text=f"The head, hands and feet of {p.id} {say[p.association.status]}")
            for p in f.of(record.result.people, lambda p: p.id)]


def _of_the_bodies(f: _Found) -> tuple[list[Factor], bool]:
    """Their factors, and whether the answer is measured on bodies."""
    if f.ctx is None:
        return [], True
    approach = choose_approach(f.store, f.incident.id, f.ctx, "auto")
    record = _get(f.store.get_bodies, f.incident.id, approach) if approach is not None else None
    if record is None or _stale_reason(record, f.ctx) is not None:
        if not f.attackers:
            return [], True
        made = {}  # there is an answer all the same, measured where they stand
    else:
        made = {p.key: p for p in record.result.people}
    out: list[Factor] = []
    measured = [*f.attackers, *(f.answer.inputs.opponents if f.answer is not None and f.answer.inputs is not None else [])]
    # How far the body stands from the feet that were seen is in the place's error already.
    places = {m.key: m.sigma_position_m for m in measured}
    for key in f.people:
        if key not in places:
            continue
        body = made.get(key)
        if body is None:
            out.append(Factor(code="none", score=scores.NO_BODY, basis="assumed", key=key, text=f"{key} has no body"))
            continue
        if body.summary is not None:
            q = body.summary.quality
            out.append(Factor(code="body", score=scores.body(q.score), basis="assumed", key=key, text=(
                f"The body of {key} {'fits the picture' if q.grade == 'good' else 'fits the picture roughly' if q.grade == 'fair' else 'does not fit the picture'}")))
        out.append(Factor(code="stands", score=scores.by_error(places[key]), basis="partly", key=key,
                          text=f"The body of {key} stands within about {100 * places[key]:.0f} cm of their feet"))
    return out, True


def _of_the_answer(f: _Found) -> list[Factor]:
    return [Factor(code="range", score=scores.by_error(a.uncertainty.sigma_m), basis="partly", key=a.key,
                   text=f"The distance of {a.key} could be off by {100 * a.uncertainty.range_m:.0f} cm either way") for a in f.attackers]


# --- the reconstruction as a whole ----------------------------------------------------------


def _from_track(automatic) -> str:
    """How the frames around it placed the pitch (``scores.PITCH_FROM_TRACK``)."""
    if SHOT_NOTE not in automatic.warnings:
        return "start"
    return "firm" if automatic.confidence == "medium" else "loose"


def _holds(f: _Found) -> float:
    """``_pitch_holds`` of the incident's, with what the frames around it say."""
    if _apart(f.store, f.incident.id, f.ctx.calibration):
        return scores.PITCH_APART_HOLDS
    return _pitch_holds(f.ctx.calibration)


def _apart(store: IncidentStore, incident_id: str, calibration: CalibrationRecord | None) -> bool:
    return selection_api.pitch_apart(store, incident_id, calibration) is not None


def _pitch_holds(calibration: CalibrationRecord) -> float:
    """How likely it is the right pitch, and not fitted to the wrong lines, by itself."""
    automatic = calibration.automatic
    if automatic is None:
        quality = calibration.fit.quality if calibration.fit is not None else None
        return scores.PITCH_BY_HAND_HOLDS[quality.rating if quality is not None else "fair"]
    marked = (*automatic.corrections, *automatic.line_corrections)
    if marked:  # does it go where the user says it does?
        return scores.PITCH_BY_HAND_HOLDS["fair"] if all(c.followed for c in marked) else scores.PITCH_MISSES_MARKS
    if automatic.hypothesis == "track":
        return scores.PITCH_FROM_TRACK_HOLDS[_from_track(automatic)]
    return scores.pitch(automatic.confidence or "low", automatic.quality.markings_seen if automatic.quality is not None else None)[1]


def _ball_right(f: _Found) -> float:
    """How likely the ball is about where it is marked."""
    if f.selection.ball is None:
        return 0.0
    seen = next(x for x in _of_the_ball(f)[0] if x.code != "height")
    return 1.0 if f.selection.ball.source == "corrected" else seen.score


def _behind(a: AttackerMargin) -> bool:
    """Onside whatever would put the line nearer the goal."""
    return a.margin_m < -a.uncertainty.range_m or a.classification == "onside_position"


def _changes(a: AttackerMargin, by: float | None) -> bool:
    """Whether the verdict would be another with the line this far (m) nearer
    the goal (``None``: with no line)."""
    if by is None:
        return True
    reach = a.uncertainty.range_m
    if _behind(a) and a.margin_m >= -reach:
        return False  # in their own half, wherever the line is
    now, then = ((m > reach) - (m < -reach) for m in (a.margin_m, a.margin_m - by))
    return now != then


def _of_the_line(f: _Found, given: list[AttackerMargin], matters: Callable[[float | None], bool], nearer: bool) -> list[Risk]:
    """Whether it is at the right person, or the ball (``quality.line``).
    ``matters``: whether moving it that far does; ``nearer``: whether an
    unknown way towards the goal does. ``given``: attackers who are not in question."""
    inputs, result = f.answer.inputs, f.answer.result
    line, attack, second = result.line, inputs.attack, inputs.second_last
    if line.set_by == "user":
        return []
    out = []
    found, people = {d.id: d for d in f.ctx.people}, {p.key: p for p in f.selection.people}
    alike = f.ctx.teams is not None and f.ctx.teams.result.one_kit
    # With the ball elsewhere, the line is nearer the goal, or no further back than the second-last opponent.
    back = line.second_last_attack_x_m - line.attack_x_m if line.second_last_attack_x_m is not None else None
    if line.set_by == "ball" and (nearer or matters(back)):
        out.append(Risk("ball", "ball", _ball_right(f), "The ball is hard to see", "ball"))
    named = second is not None and second.status == "chosen"
    if named:
        return out
    hidden = inputs.hidden.count if inputs.hidden is not None else 0
    choices = {c.key for c in f.ctx.record.counted}

    def someone(p: ScenePerson, x: float, opponent: bool) -> Someone:
        role = f.selection.member(p.key)
        by_user = p.key in choices or (role is not None and role.source == "corrected")
        return Someone(p.key, x, opponent, 1.0 if by_user else _person_chance(f, p),
                       1.0 if p.key in choices else _team_chance(f, p))

    at = {o.key: (o.attack_x_m, True) for o in inputs.opponents} | {x.key: (x.leading.point.attack_x_m, False) for x in result.attackers}
    passers = f.selection.keys("passer")
    for p in people.values():
        # In neither team, they could be a defender: about where they stand.
        if p.key not in at and p.key not in (*passers, *inputs.off_pitch, *inputs.not_counted) and p.class_name in ELIGIBLE_CLASSES:
            at[p.key] = (attack.length_m - attack.sign * (attack.goal_line_x_m - p.pitch_m[0]), False)
    everyone = [someone(people[k], x, o) for k, (x, o) in at.items() if k not in {a.key for a in given} and k in people]
    ball = inputs.ball.attack_x_m if inputs.ball is not None else None
    for m in mistakes(everyone, hidden, ball, matters):
        # The line is drawn through them: only a close call between the kits could be overlooked.
        if m.key == line.key and (m.kind == "person" or not (people[m.key].team_uncertain or alike)):
            continue
        out.append(Risk("people" if m.kind == "person" else "teams", m.kind, m.right,
                        f"{m.key} is hard to make out" if m.kind == "person" else f"It is hard to tell which team {m.key} is in", m.key))
    if not nearer:
        return out
    d = found.get(second.key) if second is not None and second.key is not None else None
    if d is not None:
        tall = (d.box.y_max - d.box.y_min) / f.ctx.height
        # Someone the frames around show who has no label here, nearer the goal than the line.
        absent = [m for m in selection_api.missing_of(f.ctx) if matters(moved_by(Unfound(m.id, m.pitch_m, m.team), inputs, result))]
        right = scores.looked(nobody_missed(scores.found(tall), hidden), f.everyone_marked) * math.prod(1 - m.chance for m in absent)
        out.append(Risk("people", "missed", right, "Someone near the line may have no label" if absent else "Players near the line are small in the picture"))
    if inputs.goal_side_in_view is not None and (inputs.hidden is None or inputs.hidden.source == "automatic"):
        out.append(Risk("people", "unseen", scores.none_unseen(inputs.goal_side_in_view),
                        f"Only {100 * inputs.goal_side_in_view:.0f}% of the pitch behind the line is in the picture"))
    return out


def _by_the_pitch(a: AttackerMargin, calibration: CalibrationRecord) -> float:
    """How much smaller (m) their ± gets when the pitch is confirmed."""
    if calibration.method != "automatic":
        return 0.0
    pitch = sum(c.sigma_m ** 2 for c in a.uncertainty.components if c.source in ("pitch_calibration", "camera_model"))
    now = a.uncertainty.sigma_m
    left = now ** 2 - pitch * (1 - (CONFIRMED_SCALE / CALIBRATION_SCALE) ** 2)
    return RANGE_SIGMAS * (now - math.sqrt(max(left, 0.0)))


#: What the user is asked to settle each risk with.
_ASKED_AS = {"pitch": "pitch", "ball": "ball", "person": "person", "team": "person", "missed": "everyone", "unseen": "unseen"}


def _asked_as(r: Risk) -> tuple[str, str | None]:
    what = _ASKED_AS[r.code]
    return what, r.key if what == "person" else None


def _said(f: _Found, what: str, key: str | None) -> str:
    """What the user says is so when they confirm it."""
    inputs = f.answer.inputs
    hidden = inputs.hidden.count if inputs.hidden is not None else 0
    person = next((p for p in f.selection.people if p.key == key), None)
    # A goalkeeper in neither team belongs to the goal they stand at.
    who = (None if person is None else f"{key} is a player in {TEAM_LABELS[person.team]}." if person.team is not None
           else f"{key} has the right label." if person.class_name == "goalkeeper" else f"{key} is in neither team.")
    return {"pitch": "The drawn lines sit on the painted ones.", "ball": "The ball’s ring is on the ball.",
            "person": who,
            "everyone": "Every defending player you can see has a label and is listed under Defending.",
            "unseen": ("No defending player is out of the picture, nearer the goal." if hidden == 0
                       else "Only the goalkeeper is out of the picture, nearer the goal." if hidden == 1
                       else "Only two defending players are out of the picture, nearer the goal.")}[what]


def _to_check(f: _Found, a: AttackerMargin | None) -> list[Check]:
    """What could change this attacker's verdict and is in real doubt, or would
    make their ± clearly smaller, and the user can see but has not confirmed."""
    if a is None or a.doubts:
        return []
    inputs, people = f.answer.inputs, {p.key: p for p in f.selection.people}
    said = {c.what for c in f.ctx.record.confirmed}
    risks = _of_the_line(f, [a], lambda by: _changes(a, by), nearer=not _behind(a))
    if against_the_pitch(f.ctx.calibration) not in NOT_BY_EYE:
        risks.append(Risk("pitch", "pitch", _holds(f), ""))
    right: dict[tuple[str, str | None], float] = {}
    for r in risks:
        right[_asked_as(r)] = right.get(_asked_as(r), 1.0) * r.right
    settled = {"pitch": "pitch" in said, "everyone": "everyone" in said, "ball": f.selection.ball is not None and f.selection.ball.source == "corrected",
               "unseen": inputs.hidden is not None and inputs.hidden.source == "corrected"}
    tracked, by_pitch = tracked_ball_px(f.ctx, f.selection), _by_the_pitch(a, f.ctx.calibration)
    narrows = {"pitch": by_pitch >= SHOWS_M, "ball": tracked is not None and tracked > ball_sigma_px(f.ctx.height)}
    out = []
    for (what, key), chance in sorted(right.items(), key=lambda x: x[1]):
        reach = a.uncertainty.range_m
        worth = what == "pitch" and by_pitch >= WORTH_NARROWING * reach and abs(a.margin_m) <= NEAR_THE_LINE * reach
        if (chance >= scores.SURE and not worth) or settled.get(what, False) or (key is not None and people[key].confirmed is not None):
            continue
        out.append(Check(what=what, key=key, text=_said(f, what, key), narrows=narrows.get(what, False)))
    return out


def _to_raise(f: _Found, measured: list[Measured], risks: list[Risk]) -> list[Check]:
    """What lowers the score that the user can see and has not confirmed."""
    said = {c.what for c in f.ctx.record.confirmed}
    now, out = round(100 * combine(measured, risks).score), []
    for about in dict.fromkeys(_asked_as(r) for r in risks if r.code in _ASKED_AS):
        what, key = about
        if what in said or (what == "pitch" and against_the_pitch(f.ctx.calibration) in NOT_BY_EYE):
            continue
        # As the risks are read again once it is confirmed; a smaller ± comes on top.
        left = [r for r in risks if r.code not in _ASKED_AS or _asked_as(r) != about]
        left += [replace(r, right=scores.looked(r.right, True)) for r in risks
                 if r.code in _ASKED_AS and _asked_as(r) == about and what in ("pitch", "everyone")]
        score = round(100 * combine(measured, left).score)
        if score > now:
            out.append(Check(what=what, key=key, text=_said(f, what, key), score=score))
    return sorted(out, key=lambda c: -c.score)


def _measured(f: _Found, a: AttackerMargin, bodies: list[Factor]) -> Measured:
    """One attacker: the parts of their error, and who or what each is about."""
    line = f.answer.result.line
    sigmas = errors_by_stage({c.source: c.sigma_m for c in a.uncertainty.components})
    # Whoever is measured without a body, or stands least surely, is named.
    second = f.answer.inputs.opponent(line.key) if line.key is not None else None
    pair = [x for x in (a, second) if x is not None]
    bare = [x.key for x in pair if x.geometry == "ground"]
    unsure = max(pair, key=lambda x: x.sigma_position_m).key
    say = {"pitch": (None, "The pitch is not exact here"), "feet": (unsure, f"It is not exact where {unsure} stands"),
           "bodies": (bare[0], f"{' and '.join(bare)} {'are' if len(bare) > 1 else 'is'} measured without a 3D body") if bare
           else (a.key, "How far each body reaches is not exact"),
           "ball": ("ball", "It is not exact where the ball was"), "moment": (None, "The exact moment is not known")}
    return Measured(scores.nearness(a.margin_m), [ErrorPart(stage, sigma, say[stage][1], say[stage][0]) for stage, sigma in sigmas.items()],
                    [r for r in _misfits(bodies) if r.key == a.key])


def _misfits(bodies: list[Factor]) -> list[Risk]:
    return [Risk("bodies", "body", scores.BODY_MISFIT, f"The body of {b.key} does not fit the picture", b.key, "assumed")
            for b in bodies if b.code == "body" and b.score < scores.body(0.45)]


def _of_everything(f: _Found, bodies: list[Factor]) -> tuple[Combined | None, list[Check]]:
    """The reconstruction's score: how exact it is near the line, and how likely
    nothing is wrong that would move the line further than that. With it, what
    the user could confirm to raise it."""
    if not f.attackers:
        return None, []
    result = f.answer.result
    # Further than whoever is known best there: for them it would matter.
    reach = min(a.uncertainty.range_m for a in f.attackers)
    holds = scores.looked(_holds(f), selection_api.pitch_confirmed(f.ctx.record, f.ctx.calibration) is not None)
    risks = [Risk("pitch", "pitch", holds, "The pitch was hard to place" if holds < scores.SURE else "The pitch lines are not certain"),
             *_of_the_line(f, f.attackers, lambda by: by is None or abs(by) > reach, nearer=True),
             *(r for r in _misfits(bodies) if r.key == result.line.key)]
    measured, risks = [_measured(f, a, bodies) for a in result.attackers], [r for r in risks if r.right < 1]
    return combine(measured, risks), _to_raise(f, measured, risks)


# --- is there enough --------------------------------------------------------------------

#: The stage each open question belongs to.
_STAGE_OF = {"no_ball_height": "ball", "no_ball": "ball", "faint_ball": "ball", "attack_guessed": "teams", "attack_contested": "teams",
             "attack_passer": "teams", "attack_contradicted": "teams", "team": "teams", "unseen": "people", "missing_person": "people",
             "no_second_last": "people", "own_half": "answer", "preview": "bodies"}
_STAGE_OF_ERROR = {"pitch_calibration": "pitch", "camera_model": "pitch", "player_localization": "feet",
                   "pose_estimation": "bodies", "ball_localization": "ball", "contact_time": "moment"}


def _missing(f: _Found, why: str | None) -> list[Reason]:
    """Why nobody can be given a meaningful answer (none: someone can)."""
    if why is not None:
        stage = "people" if f.ctx is None and _get(f.store.get_detections, f.incident.id) is None else "pitch"
        return [Reason(stage=stage, code="not_made", text=why)]
    result = f.answer.result
    if result is None:
        return [Reason(stage="teams", code="attack_unknown", text="It is not known which team attacks, or which goal.")]
    if result.line is None:
        return [Reason(stage="people", code="no_line", text="There is no line to measure to: no opponent and no ball were found.")]
    if not f.attackers:
        return [Reason(stage="people", code="no_attacker", text="There is nobody to measure: no attacking player is in view, except whoever passes.")]
    if not all(a.doubts for a in result.attackers):
        return []
    return [Reason(stage=_STAGE_OF_ERROR[d.source] if d.source is not None else "pitch" if d.code.startswith("pitch") else _STAGE_OF[d.code],
                   code=d.code, text=d.text, key=d.key) for d in f.attackers[0].doubts]


def assess(store: IncidentStore, videos, incident_id: str, answer: Callable[[], OffsideStatus],
           about: str | None = None) -> IncidentQuality:
    """``answer``: the incident's offside analysis as it is now."""
    try:
        incident = store.get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    ctx = selection_api._context(store, incident_id)
    why = ctx if isinstance(ctx, str) else None
    ctx = None if isinstance(ctx, str) else ctx
    selection = selection_api._status(ctx).selection if ctx is not None else None
    now = answer() if ctx is not None else None
    if now is not None and now.state != "ready":
        now, why = None, now.reason or "There is no answer yet."
    near, asked = _near(now), _asked(now, selection, about)
    seen = workspace.saved(store, incident_id)
    f = _Found(store, incident, ctx, selection, now, near, _resting(selection, now, near), seen is not None and seen.moment_kept)
    moment, other = _moment(videos, incident)
    calibration = ctx.calibration if ctx is not None else _get(store.get_calibration, incident_id)
    ball, at_the_line = _of_the_ball(f)
    bodies, measured_on = _of_the_bodies(f)
    # These help others, and what they give is judged there.
    helps = {"camera": _of_the_camera(f), "tracks": _of_the_tracks(f), "places": _of_the_places(f), "landmarks": _of_the_landmarks(f)}
    by_user = now is not None and now.result is not None and now.result.line is not None and now.result.line.set_by == "user"
    stages: list[StageQuality] = [
        stage_quality("moment", _of_the_moment(f, moment, other)),
        stage_quality("pitch", _of_the_pitch(calibration, ctx is not None and own_lines(ctx) is not None, selection_api.pitch_confirmed(
            ctx.record if ctx is not None else _get(store.get_selection, incident_id), calibration) is not None,
            _apart(store, incident_id, calibration))),
        stage_quality("people", _of_the_people(f)),
        stage_quality("teams", _of_the_teams(f), matters=not by_user),
        stage_quality("feet", _of_the_feet(f)),
        *(stage_quality(name, helps[name], matters=False) for name in ("camera", "tracks", "places")),
        stage_quality("ball", ball, matters=at_the_line),
        stage_quality("landmarks", helps["landmarks"], matters=False),
        stage_quality("bodies", bodies, matters=measured_on),
        stage_quality("answer", _of_the_answer(f)),
    ]
    combined, raises = _of_everything(f, bodies)
    return incident_quality(incident_id, stages, combined, _missing(f, why), asked.key if asked is not None else None,
                            _to_check(f, asked), raises)


@router.get("/api/incidents/{incident_id}/quality")
def get_quality(incident_id: str, request: Request, about: str | None = None) -> IncidentQuality:
    """``about``: the attacker the ``checks`` are for (``None``: the one the
    system would open on)."""
    state = request.app.state
    store: IncidentStore = state.incident_store
    return assess(store, state.video_store, incident_id, lambda: answers.analysis(
        request.app, incident_id, "auto", "image", lambda other: build(store, incident_id, other_frame=other)), about)
