"""One frame's close calls between the teams, settled by the tracks."""

from __future__ import annotations

from datetime import datetime, timezone

from backend.vision.teams import TeamClassification, TeamMember, TeamMethod, TeamSegment, settle_close_calls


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
    out = settle_close_calls(FRAME, tracks, ON, 10)
    assert {k: (v.team, v.sure) for k, v in out.items()} == {"close": (1, True)}  # nobody else is touched


def test_the_two_numberings_are_matched_first() -> None:
    # The tracks call the frame's team 0 their team 1.
    tracks = _teams(_track("1", 1), _track("2", 1), _track("3", 0), _track("4", 0), _track("5", 0))
    assert settle_close_calls(FRAME, tracks, ON, 10)["close"].team == 1


def test_a_track_that_is_unsure_or_changes_team_leaves_the_call_to_check() -> None:
    sure = [_track("1", 0), _track("2", 0), _track("3", 1), _track("4", 1)]
    assert settle_close_calls(FRAME, _teams(*sure, _track("5", 1, 0.1)), ON, 10)["close"].sure is False
    switching = _teams(*sure, _track("5", 1, switch=12))
    assert (settle_close_calls(FRAME, switching, ON, 10)["close"].team, settle_close_calls(
        FRAME, switching, ON, 15)["close"].team) == (1, 0)
    assert settle_close_calls(FRAME, switching, ON, 10)["close"].sure is False


def test_nothing_is_settled_when_the_classifications_cannot_be_matched() -> None:
    mixed = _teams(_track("1", 0), _track("2", 1), _track("3", 0), _track("4", 1), _track("5", 1))
    assert settle_close_calls(FRAME, mixed, ON, 10) == {}
    assert settle_close_calls(FRAME, _teams(_track("1", 0), _track("5", 1)), ON, 10) == {}
    # A team set by hand is the user's.
    by_hand = _teams(*FRAME.members[:4], _one("close", 0, 0.05).model_copy(update={"source": "corrected"}))
    tracks = _teams(_track("1", 0), _track("2", 0), _track("3", 1), _track("4", 1), _track("5", 1))
    assert settle_close_calls(by_hand, tracks, ON, 10) == {}
