"""Who may use the developer tools.

They exist only where ``OFFSIDE_DEV_TOOLS_KEY`` is set, in the environment or
in the repository's ``.env`` file (which git ignores). Without it every route
under ``/api/dev`` answers as an address that does not exist, and nothing else
of them runs. With it, those routes answer only a browser that has given the
key: it gets a signed cookie, which page scripts cannot read, for 30 days.
Changing the key ends every session.

The key is read once, when the backend starts.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import time
from pathlib import Path
from typing import Annotated

from dotenv import dotenv_values  # comes with fastapi[standard]
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field

from .media import REPO_ROOT

KEY_ENV = "OFFSIDE_DEV_TOOLS_KEY"
ENV_FILE = REPO_ROOT / ".env"
COOKIE = "offside_dev"
SESSION_S = 30 * 24 * 3600
#: A wrong key is answered this late, which makes guessing slow.
WRONG_KEY_S = 1.0


def configured_key(env_file: Path | None = None) -> str | None:
    """The key, or ``None``: there are no developer tools here. A variable
    that is set but empty turns them off whatever the file says."""
    raw = os.environ.get(KEY_ENV)
    if raw is None:
        raw = dotenv_values(env_file or ENV_FILE, interpolate=False, encoding="utf-8-sig").get(KEY_ENV)
    return (raw or "").strip() or None


class DevAccess:
    """Checks the key, and signs and checks the sessions given for it."""

    def __init__(self, key: str) -> None:
        self._key = key.encode()

    @classmethod
    def from_environment(cls) -> DevAccess | None:
        key = configured_key()
        return None if key is None else cls(key)

    def opens(self, key: str) -> bool:
        return hmac.compare_digest(key.encode(), self._key)

    def _sign(self, expires: int) -> str:
        return hmac.new(self._key, f"offside developer tools until {expires}".encode(), hashlib.sha256).hexdigest()

    def session(self, now: float | None = None) -> str:
        expires = int(time.time() if now is None else now) + SESSION_S
        return f"{expires}.{self._sign(expires)}"

    def valid(self, session: str | None, now: float | None = None) -> bool:
        expires, _, signature = (session or "").partition(".")
        if not (expires.isascii() and expires.isdigit()) or not signature.isascii():
            return False
        return (hmac.compare_digest(signature, self._sign(int(expires)))
                and (time.time() if now is None else now) < int(expires))


def _access(request: Request) -> DevAccess:
    access = getattr(request.app.state, "dev_access", None)
    if access is None:  # word for word what an unknown address gets
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not Found")
    return access


Access = Annotated[DevAccess, Depends(_access)]


def dev_only(request: Request, access: Access) -> None:
    """Route dependency: only for a browser that has given the key."""
    if not access.valid(request.cookies.get(COOKIE)):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Locked.")


class KeyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: Annotated[str, Field(max_length=1000)]


router = APIRouter(prefix="/api/dev/session", include_in_schema=False)


@router.get("", dependencies=[Depends(dev_only)])
def session() -> dict[str, bool]:
    return {"open": True}


@router.post("")
def unlock(body: KeyInput, request: Request, response: Response, access: Access) -> dict[str, bool]:
    if not access.opens(body.key.strip()):
        time.sleep(WRONG_KEY_S)
        raise HTTPException(status.HTTP_403_FORBIDDEN, "That is not the key.")
    response.set_cookie(COOKIE, access.session(), max_age=SESSION_S, path="/api/dev", httponly=True,
                        samesite="strict", secure=request.url.scheme == "https")
    return {"open": True}


@router.delete("", dependencies=[Depends(_access)])
def lock(response: Response) -> dict[str, bool]:
    response.delete_cookie(COOKIE, path="/api/dev", httponly=True, samesite="strict")
    return {"open": False}
