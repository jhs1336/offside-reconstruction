"""What this copy of the app offers.

The website, the desktop app and the version run from the repository are the
same code. What differs between them is decided here and nowhere else: the
rest asks for a feature by name (``features_of(app).open_local_files``), never
for the edition. ``GET /api/features`` tells the interface, which leaves out
what is off; the routes refuse it as well, since leaving out a button stops
nobody.

``OFFSIDE_EDITION`` chooses the edition when the backend starts. Without it,
everything is on that needs no launcher, which is how it is run from the
repository.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Literal

from fastapi import APIRouter, FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict

from .file_dialog import CAN_ASK

EDITION_ENV = "OFFSIDE_EDITION"
Edition = Literal["development", "website", "desktop"]
#: A search may be this much longer than allowed (s): its ends are frames,
#: which seldom fall on whole seconds.
SEARCH_SLACK_S = 1.0


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    edition: Edition
    #: Videos can be listed and opened where they are on this computer.
    open_local_files: bool
    #: One can be chosen anywhere on this computer, in Windows' own dialog.
    choose_files: bool
    #: Videos can be sent to the backend, which keeps a copy.
    uploads: bool
    #: What is made stays for the next time. Otherwise it goes in a folder of
    #: its own, which is deleted when the backend stops.
    keeps_projects: bool
    #: How long a stretch can be searched for passes (s). ``None``: a whole match.
    longest_search_s: float | None
    #: The largest video that can be uploaded, in millions of bytes, and the
    #: longest (s). ``None``: any.
    largest_video_mb: float | None
    longest_video_s: float | None
    #: The ball-action spotter helps the pass search where it is installed
    #: (T-DEED, whose licence keeps it out of what is released).
    ball_action_spotter: bool
    #: The labelling routes, and the developer tools where their key is set.
    developer_tools: bool
    #: It was started by its launcher, which knows where it keeps things and can
    #: move them, and it stops when its last page is closed (``this_app``).
    looks_after_itself: bool


EDITIONS: Mapping[Edition, Features] = MappingProxyType({
    "development": Features(edition="development", open_local_files=True, choose_files=CAN_ASK, uploads=True,
                            keeps_projects=True, longest_search_s=None, largest_video_mb=None, longest_video_s=None,
                            ball_action_spotter=True, developer_tools=True, looks_after_itself=False),
    # Nobody's files but the visitor's own upload, and nothing kept. The
    # interface has the same in apps/web/src/site/offers.json: it shows what
    # there is before any backend runs.
    "website": Features(edition="website", open_local_files=False, choose_files=False, uploads=True,
                        keeps_projects=False, longest_search_s=30.0, largest_video_mb=200.0, longest_video_s=30.0,
                        ball_action_spotter=False, developer_tools=False, looks_after_itself=False),
    # Opens videos where they are: a copy of a whole match would be gigabytes.
    "desktop": Features(edition="desktop", open_local_files=True, choose_files=CAN_ASK, uploads=False,
                        keeps_projects=True, longest_search_s=None, largest_video_mb=None, longest_video_s=None,
                        ball_action_spotter=False, developer_tools=False, looks_after_itself=True),
})


def from_environment() -> Features:
    """The edition ``OFFSIDE_EDITION`` names. One that does not exist is an
    error: taking it for the usual one would turn everything on."""
    name = os.environ.get(EDITION_ENV, "").strip().lower() or "development"
    if name not in EDITIONS:
        raise ValueError(f"{EDITION_ENV} is {name!r}; it can be {', '.join(EDITIONS)}.")
    return EDITIONS[name]


def features_of(app: FastAPI) -> Features:
    """An app put together without them (some tests') has everything."""
    return getattr(app.state, "features", EDITIONS["development"])


def needs_local_files(request: Request) -> None:
    """Route dependency: only where videos can be opened by their path."""
    if not features_of(request.app).open_local_files:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Videos cannot be opened from a folder here.")


def needs_the_dialog(request: Request) -> None:
    """Route dependency: only where the backend can ask for a file itself."""
    if not features_of(request.app).choose_files:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Files cannot be chosen this way here.")


def check_search_length(request: Request, seconds: Callable[[], float]) -> None:
    """Refuse to search a longer stretch than is allowed here. ``seconds`` is
    asked only where there is a limit."""
    longest = features_of(request.app).longest_search_s
    if longest is not None and seconds() > longest + SEARCH_SLACK_S:
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"At most {longest:g} seconds can be searched at a time here.")


router = APIRouter(tags=["meta"])


@router.get("/api/features")
def features(request: Request) -> Features:
    """What this copy of the app offers."""
    return features_of(request.app)
