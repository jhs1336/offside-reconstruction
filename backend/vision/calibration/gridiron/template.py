"""The football field, and its lines in soccer pitch metres.

Football coordinates (``X``, ``Z``, metres): ``X`` along the field from the
left goal line (the 0 yard line, so end zones run to negative ``X`` and
beyond the far goal line), ``Z`` across from the top sideline. Sizes, by
the rules of each standard:

=================  ===========================  ================  =========================
standard           goal line to goal line        end zones          width (sideline to sideline)
=================  ===========================  ================  =========================
US (all levels)    100 yd (91.44 m)              10 yd (9.144 m)    160 ft (48.768 m)
Canadian           110 yd (100.584 m)            20 yd (18.288 m)   65 yd (59.436 m)
=================  ===========================  ================  =========================

Rows of hash marks (inbound lines) stand this far in from each sideline:
high school 53 ft 4 in (16.256 m), college 60 ft (18.288 m), NFL 70 ft 9 in
(21.565 m), Canadian 24 yd (21.946 m). Yard lines are every 5 yd; they are
named by the number painted beside them (``left 30``, ``50``,
``right 30``; ``55`` in the middle of a Canadian field).

**In soccer coordinates** a football point is ``(x_f0 + X, z_f0 + Z)``: the
two fields are parallel (the soccer game runs along the football field) and
``(x_f0, z_f0)`` is where the football field's top-left goal-line corner is
on the soccer pitch. Where that is is not known; :func:`start_offset`
centres the two fields on each other as a starting point only.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from ..models import PitchDimensions, PitchLine

YARD_M = 0.9144
YARD_LINE_STEP_M = 5 * YARD_M
FOOTBALL_GROUP = "American football field"

Standard = Literal["us_high_school", "us_college", "nfl", "canadian"]
STANDARD_NAMES: dict[str, str] = {
    "us_high_school": "US high school",
    "us_college": "US college",
    "nfl": "NFL",
    "canadian": "Canadian",
}


class FootballField(BaseModel):
    model_config = ConfigDict(frozen=True)

    standard: Standard
    #: Goal line to goal line, and each end zone's depth (m).
    length_m: float
    end_zone_m: float
    #: Sideline to sideline (m).
    width_m: float
    #: Each row of hash marks this far in from its sideline (m).
    hash_from_sideline_m: float

    @property
    def yards(self) -> int:
        return round(self.length_m / YARD_M)


def field(standard: Standard) -> FootballField:
    if standard == "canadian":
        return FootballField(standard=standard, length_m=110 * YARD_M, end_zone_m=20 * YARD_M,
                             width_m=65 * YARD_M, hash_from_sideline_m=24 * YARD_M)
    hashes = {"us_high_school": 16.256, "us_college": 18.288, "nfl": 21.5646}
    return FootballField(standard=standard, length_m=100 * YARD_M, end_zone_m=10 * YARD_M,
                         width_m=160 * 0.3048, hash_from_sideline_m=hashes[standard])


def start_offset(f: FootballField, dims: PitchDimensions) -> tuple[float, float]:
    """``(x_f0, z_f0)`` with the two fields centred on each other: a start
    for the fit, never a measurement."""
    return dims.length / 2 - f.length_m / 2, dims.width / 2 - f.width_m / 2


def yard_line_name(yards: int, f: FootballField) -> tuple[str, str]:
    """``(id, name)`` of the yard line ``yards`` from the left goal line."""
    half = f.yards // 2
    if yards == half:
        return f"football_yard_{half}", f"{half} yard line (middle)"
    if yards < half:
        return f"football_yard_left_{yards}", f"Left {yards} yard line" if yards else "Left goal line (football)"
    return f"football_yard_right_{f.yards - yards}", (f"Right {f.yards - yards} yard line" if yards < f.yards
                                                       else "Right goal line (football)")


def football_lines(f: FootballField) -> list[tuple[str, str, tuple[float, float], tuple[float, float]]]:
    """``(id, name, a, b)`` of each straight football line, football
    coordinates: every yard line (goal lines included), the end lines, the
    sidelines (along the whole field, end zones too) and the two rows of
    hash marks (as the lines they lie on)."""
    out = []
    w = f.width_m
    for yards in range(0, f.yards + 1, 5):
        i, name = yard_line_name(yards, f)
        x = yards * YARD_M
        out.append((i, name, (x, 0.0), (x, w)))
    x0, x1 = -f.end_zone_m, f.length_m + f.end_zone_m
    out += [
        ("football_end_line_left", "Left end line (football)", (x0, 0.0), (x0, w)),
        ("football_end_line_right", "Right end line (football)", (x1, 0.0), (x1, w)),
        ("football_sideline_top", "Top sideline (football)", (x0, 0.0), (x1, 0.0)),
        ("football_sideline_bottom", "Bottom sideline (football)", (x0, w), (x1, w)),
        ("football_hashes_top", "Top row of hash marks (football)", (0.0, f.hash_from_sideline_m),
         (f.length_m, f.hash_from_sideline_m)),
        ("football_hashes_bottom", "Bottom row of hash marks (football)", (0.0, w - f.hash_from_sideline_m),
         (f.length_m, w - f.hash_from_sideline_m)),
    ]
    return out


def pitch_lines(f: FootballField, dims: PitchDimensions) -> list[PitchLine]:
    """The football lines as pitch lines in soccer metres, at the starting
    offset (``start_offset``); a fit moves them together by the offset it
    finds."""
    x0, z0 = start_offset(f, dims)
    return [PitchLine(id=i, name=name, group=FOOTBALL_GROUP, a=(x0 + a[0], z0 + a[1]), b=(x0 + b[0], z0 + b[1]),
                      marking_id=i)
            for i, name, a, b in football_lines(f)]


def is_football_line(line_id: str) -> bool:
    return line_id.startswith("football_")
