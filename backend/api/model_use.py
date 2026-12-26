"""Which model had a part in a record (``model_versions``)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

ModelPart = Literal["lines", "people", "outlines", "keypoints", "looks", "ball", "landmarks", "body"]


class ModelUse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    part: ModelPart
    #: The name of its weights: a file, or what they are published as. Empty:
    #: not known.
    weights: str
    #: The SHA-256 of the file; ``None``: not known.
    version: str | None = None
