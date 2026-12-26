"""The cache's own routes: what it keeps, and forgetting it (``stage_cache``).

``GET /api/cache`` says how much each stage keeps and how often it was of use
since the backend started. ``DELETE /api/cache`` (or ``?stage=people``)
empties it. Nothing of a project is lost: what is asked for next is only
worked out again.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict

from .stage_cache import StageCache, StageUse

router = APIRouter(prefix="/api/cache", tags=["cache"])


class CacheUse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: Off when its limit is 0, or its file cannot be used.
    on: bool
    size_bytes: int
    limit_bytes: int
    stages: list[StageUse]


def _use(cache: StageCache) -> CacheUse:
    stages = cache.use()
    return CacheUse(on=cache.on, size_bytes=sum(s.size_bytes for s in stages), limit_bytes=cache.limit_bytes,
                    stages=stages)


@router.get("")
def cache_use(request: Request) -> CacheUse:
    return _use(request.app.state.stage_cache)


@router.delete("")
def empty_cache(request: Request, stage: Annotated[str | None, Query(max_length=40)] = None) -> CacheUse:
    cache: StageCache = request.app.state.stage_cache
    cache.clear(stage)
    return _use(cache)
