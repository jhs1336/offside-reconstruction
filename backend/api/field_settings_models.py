"""Settings that belong to the ground a video was recorded on, so every
incident from the video shares them.

- the line colours: which colours of painted line the pitch detectors
  should use (``vision.calibration.line_colours``). ``None`` (the default)
  means the usual white lines, with the frame left as recorded;
- the pitch's length and width when the user knows them. ``None`` (the
  default) means unknown: a manual calibration measures each where its
  points and lines pin it down, and an automatic one starts from 105 x 68 m
  and measures what it can;
- whether the soccer pitch is painted on an American or Canadian football
  field (``vision.calibration.gridiron``), which standard, and the colours
  of each field's lines when they differ.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.vision.calibration.gridiron.template import Standard
from backend.vision.calibration.line_colours import LineColourFilter

FIELD_SETTINGS_SCHEMA_VERSION = 1


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FootballSettings(_Model):
    """Soccer on a football field: its standard (the field's size and hash
    marks), for the football lines a manual calibration can use."""

    standard: Standard = "nfl"

    @model_validator(mode="before")
    @classmethod
    def _drop_removed(cls, data):
        # Line colours per field, saved by an earlier version, are ignored.
        if isinstance(data, dict):
            data = {k: v for k, v in data.items() if k not in ("football_colours", "soccer_colours")}
        return data


class FieldSettingsInput(_Model):
    """A change to the settings: only the fields sent are changed."""

    #: Keep only lines of these colours for calibration; ``None``: all
    #: lines, as the detectors normally see them.
    line_colours: LineColourFilter | None = None
    #: The pitch's length and width (m) when known (11-a-side sizes).
    pitch_length: Annotated[float, Field(ge=90, le=120)] | None = None
    pitch_width: Annotated[float, Field(ge=45, le=90)] | None = None
    #: ``None``: a soccer pitch alone (the default).
    football: FootballSettings | None = None


class FieldSettings(FieldSettingsInput):
    schema_version: Literal[1] = FIELD_SETTINGS_SCHEMA_VERSION

    @model_validator(mode="before")
    @classmethod
    def _drop_removed(cls, data):
        # A fixed-camera setting saved by an earlier version is ignored.
        if isinstance(data, dict):
            data = {k: v for k, v in data.items() if k not in ("fixed_camera", "pooled_frames")}
        return data
    video_id: str
    #: ``None`` until the settings are first saved.
    updated_at: datetime | None = None


class FieldSettingsSaved(FieldSettings):
    """The settings as saved, and what a change of pitch size did to the
    video's saved calibrations."""

    #: Manual calibrations fitted again, from their points and lines.
    refitted: list[str] = []
    #: Automatic ones made for another size: calibrate them again.
    outdated: list[str] = []


class LineColourSampleRequest(_Model):
    #: Source pixels of the click, origin at the top-left corner.
    u: Annotated[float, Field(allow_inf_nan=False)]
    v: Annotated[float, Field(allow_inf_nan=False)]
