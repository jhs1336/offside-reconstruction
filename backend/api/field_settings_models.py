"""Settings that belong to the ground a video was recorded on, so every
incident from the video shares them.

- the line colours: which colours of painted line the pitch detectors
  should use (``vision.calibration.line_colours``). ``None`` (the default)
  means the usual white lines, with the frame left as recorded;
- the pitch's length and width when the user knows them. ``None`` (the
  default) means unknown: a manual calibration measures each where its
  points and lines pin it down, and an automatic one starts from 105 x 68 m
  and measures what it can;
- whether the camera is fixed: it never moves, and pans, tilts and zooms by
  software (a Veo) or on a fixed head (``vision.calibration.fixed_camera``).
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.vision.calibration.line_colours import LineColourFilter

FIELD_SETTINGS_SCHEMA_VERSION = 1


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FieldSettingsInput(_Model):
    """A change to the settings: only the fields sent are changed."""

    #: Keep only lines of these colours for calibration; ``None``: all
    #: lines, as the detectors normally see them.
    line_colours: LineColourFilter | None = None
    #: The pitch's length and width (m) when known (11-a-side sizes).
    pitch_length: Annotated[float, Field(ge=90, le=120)] | None = None
    pitch_width: Annotated[float, Field(ge=45, le=90)] | None = None
    #: The camera never moves: frames are carried to one another by matching
    #: image features, and its position, once frames find it, is held.
    fixed_camera: bool = False


class FieldSettings(FieldSettingsInput):
    schema_version: Literal[1] = FIELD_SETTINGS_SCHEMA_VERSION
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


class VideoCamera(_Model):
    """Where the video's calibrated frames put the camera. Nothing is
    assumed: ``found`` is false until a frame's camera is rated good or
    usable."""

    video_id: str
    fixed_camera: bool
    found: bool
    #: World metres (x along the pitch, y up, z across), the median of the
    #: frames' cameras, and how tightly it is held (m).
    position_m: tuple[float, float, float] | None = None
    height_m: float | None = None
    sigma_m: float | None = None
    #: The incidents it came from.
    sources: list[str] = []


class LineColourSampleRequest(_Model):
    #: Source pixels of the click, origin at the top-left corner.
    u: Annotated[float, Field(allow_inf_nan=False)]
    v: Annotated[float, Field(allow_inf_nan=False)]
