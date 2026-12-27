"""One frame's teams, settled by the tracks."""

from __future__ import annotations

from datetime import datetime, timezone

from backend.vision.teams import (
    FrameOdds,
    TeamClassification,
    TeamMember,
    TeamMethod,
    TeamSegment,
    TrackTeam,
    chance_of,
    settle_teams,
)


def _teams(*members: TeamMember) -> TeamClassification:
    return TeamClassification(created_at=datetime.now(timezone.utc), teams=[], members=list(members),
                              method=TeamMethod(colour_settings={}, team_settings={}))


def _one(key: str, team: int | None, margin: float = 0.6, **more) -> TeamMember:
    return TeamMember(key=key, class_name="player", team=team, automatic_team=team, margin=margin,
                      uncertain=margin < 0.2, **more)


def _track(key: str, team: int, margin: float = 0.6, switch: int | None = None) -> TeamMember:
    """A track over frames 0 to 20, in the other team from frame ``switch``."""
    runs = ([TeamSegment(first_frame=0, last_frame=20, team=team)] if switch is None else
            [TeamSegment(first_frame=0, last_frame=switch - 1, team=team),
             TeamSegment(first_frame=switch, last_frame=20, team=1 - team)])
    return _one(key, team, margin, segments=runs)


FRAME = _teams(_one("a", 0), _one("b", 0), _one("c", 1), _one("d", 1), _one("close", 0, 0.05))
ON = {"a": 1, "b": 2, "c": 3, "d": 4, "close": 5}


def test_a_close_call_takes_its_tracks_team() -> None:
    tracks = _teams(_track("1", 0), _track("2", 0), _track("3", 1), _track("4", 1), _track("5", 1))
    out = settle_teams(FRAME, tracks, ON, 10)
    assert {k: (v.team, v.sure) for k, v in out.items()} == {"close": (1, True)}  # nobody else is touched


def _surely(key: str, team: int, odds: float = 9.0, **more) -> TeamMember:
    """A track with its odds kept."""
    side = odds if team == 0 else -odds
    return _track(key, team, **more).model_copy(update={"along": [FrameOdds(frame=f, odds=side) for f in range(0, 21, 2)]})


def test_a_sure_track_puts_a_mistake_right_and_leaves_it_to_check() -> None:
    sure = [_surely("1", 0), _surely("2", 0), _surely("3", 1)]
    out = settle_teams(FRAME, _teams(*sure, _surely("4", 0), _surely("5", 1)), ON, 10)
    assert {k: (v.team, v.sure) for k, v in out.items()} == {"d": (0, False), "close": (1, True)}
    assert out["close"].chance > 0.97
    # A track that is not sure settles close calls only, and leaves them to check.
    out = settle_teams(FRAME, _teams(*sure, _surely("4", 0, 2.0), _surely("5", 1, 2.0)), ON, 10)
    assert {k: (v.team, v.sure) for k, v in out.items()} == {"close": (1, False)}


def test_how_likely_a_team_is_right_follows_what_says_so() -> None:
    sure, unsure = TrackTeam(0, True, 0.99), TrackTeam(1, False, 0.99)
    clear, close = _one("a", 0), _one("b", 0, 0.05)
    assert chance_of(clear, sure) == 0.99 > chance_of(clear, unsure) > chance_of(close, unsure)
    assert chance_of(clear, None) > 0.95 > 0.7 > chance_of(close, None)
    assert chance_of(None, None) is None and chance_of(_one("c", None), None) is None


def test_a_player_without_readable_colours_gets_their_tracks_team_and_a_goalkeeper_does_not() -> None:
    nobody = TeamMember(key="close", class_name="player", team=None, reason="no_colour")
    tracks = _teams(_surely("1", 0), _surely("2", 0), _surely("3", 1), _surely("4", 1), _surely("5", 1))
    assert settle_teams(_teams(*FRAME.members[:4], nobody), tracks, ON, 11)["close"].team == 1
    keeper = nobody.model_copy(update={"class_name": "goalkeeper", "reason": "goalkeeper"})
    assert settle_teams(_teams(*FRAME.members[:4], keeper), tracks, ON, 11) == {}


def test_the_two_numberings_are_matched_first() -> None:
    # The tracks call the frame's team 0 their team 1.
    tracks = _teams(_track("1", 1), _track("2", 1), _track("3", 0), _track("4", 0), _track("5", 0))
    assert settle_teams(FRAME, tracks, ON, 10)["close"].team == 1


def test_a_track_that_is_unsure_or_changes_team_leaves_the_call_to_check() -> None:
    sure = [_track("1", 0), _track("2", 0), _track("3", 1), _track("4", 1)]
    assert settle_teams(FRAME, _teams(*sure, _track("5", 1, 0.1)), ON, 10)["close"].sure is False
    switching = _teams(*sure, _track("5", 1, switch=12))
    assert (settle_teams(FRAME, switching, ON, 10)["close"].team, settle_teams(
        FRAME, switching, ON, 15)["close"].team) == (1, 0)
    assert settle_teams(FRAME, switching, ON, 10)["close"].sure is False


def test_nothing_is_settled_when_the_classifications_cannot_be_matched() -> None:
    mixed = _teams(_track("1", 0), _track("2", 1), _track("3", 0), _track("4", 1), _track("5", 1))
    assert settle_teams(FRAME, mixed, ON, 10) == {}
    assert settle_teams(FRAME, _teams(_track("1", 0), _track("5", 1)), ON, 10) == {}
    # A team set by hand is the user's.
    by_hand = _teams(*FRAME.members[:4], _one("close", 0, 0.05).model_copy(update={"source": "corrected"}))
    tracks = _teams(_track("1", 0), _track("2", 0), _track("3", 1), _track("4", 1), _track("5", 1))
    assert settle_teams(by_hand, tracks, ON, 10) == {}
