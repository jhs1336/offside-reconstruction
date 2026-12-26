"""``POST /api/incidents/{id}/report``: a decided incident on one page (PDF),
to keep or to pass on: what was decided and why, the margin, the pictures and
what was corrected by hand.

The app sends the pictures, as it draws them itself, and what everyone is
called on them. The numbers and the decision are the saved ones. There is no
report of an answer other than the one that was decided on.
"""

from __future__ import annotations

import io
import json
import logging
import math
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile, status
from PIL import Image

from backend.vision.offside import AttackerMargin
from backend.vision.offside.models import Classification

from .incident_models import IncidentRecord
from .offside_models import OffsideStatus
from .verdict import status_of
from .verdict_models import Decision, VerdictRecord

router = APIRouter(tags=["verdict"])

LARGEST = 40 << 20
MOST_PIXELS = 50_000_000
#: Pictures are made this wide at most: 250 to the inch on the page.
WIDEST = 1700
DECISION: dict[Decision, str] = {"offside": "Offside", "onside": "Onside", "unclear": "Too close to call"}
CLASSIFICATION: dict[Classification, str] = {
    "offside_position": "offside position", "onside_position": "onside position", "indeterminate": "too close to tell"}
ESTIMATE = ("The distance is an estimate from the video, within ± of the true one 95% of the time. It says where the "
            "players were when the ball was played, not whether an offence was committed.")

# --- the page, in inches ---
PAGE = (8.27, 11.69)
LEFT, TOP, WIDTH = 0.6, 0.55, 7.07
BOTTOM = 0.5
INK, DIM, RULE = "#17181a", "#5d636b", "#d9dce0"
COLOUR: dict[Decision, str] = {"offside": "#b3261e", "onside": "#1b6e42", "unclear": "#8a5a00"}
#: The first that has a character draws it: names come in every script.
FONTS = ["Segoe UI", "Arial", "Microsoft YaHei", "Malgun Gothic", "Yu Gothic", "DejaVu Sans"]
_DRAWING = threading.Lock()


# --- words ----------------------------------------------------------------------------


def distance(m: float) -> str:
    cm = round(abs(m) * 100)
    return f"{cm / 100:.1f} m" if cm >= 300 else f"{cm} cm"


def signed(m: float) -> str:
    return "0 cm" if round(m * 100) == 0 else f"{'+' if m > 0 else '−'}{distance(m)}"


def plus_minus(m: float) -> str:
    """Never rounded down."""
    return f"±{math.ceil(m * 10 - 1e-6) / 10:.1f} m" if m >= 3 else f"±{math.ceil(m * 100 - 1e-6)} cm"


def side_of(m: float) -> str:
    return "level with the line" if round(m * 100) == 0 else "beyond the line" if m > 0 else "behind the line"


def _chance(p: float) -> str:
    return "over 99%" if p > 0.99 else "under 1%" if p < 0.01 else f"{round(p * 100)}%"


def _clock(s: float) -> str:
    minutes, seconds = divmod(round(s * 100), 6000)
    return f"{minutes // 60}:{minutes % 60:02d}:{seconds / 100:05.2f}" if minutes >= 60 else f"{minutes}:{seconds / 100:05.2f}"


class _Names:
    """What everyone is called, in place of the keys and labels the records use."""

    def __init__(self, given: dict[str, str]) -> None:
        self._given = given

    def of(self, key: str | None) -> str:
        return self._given.get(key or "", "someone")

    def say(self, text: str) -> str:
        text = re.sub(r"\b(?:det|man)_\d+\b", lambda m: self.of(m[0]), text)
        text = re.sub(r"\bTeam ([AB])\b", lambda m: self._given.get(f"team{'AB'.index(m[1])}", m[0]), text)
        text = re.sub(r"The boundary is at x [\d.]+ m\.", "The line was moved.", text).replace("(system: ", "(found: ")
        return text[:1].upper() + text[1:]


@dataclass(frozen=True)
class Page:
    """What is on it, in words."""

    title: str
    where: str
    decided: str
    decision: Decision
    who: str
    margin: str
    range_and_side: str
    note: str
    facts: list[tuple[str, str]]
    corrections: list[str]


def _facts(a: AttackerMargin, answer: OffsideStatus, names: _Names) -> list[tuple[str, str]]:
    line = answer.result.line
    ground = a.geometry == "ground" and a.leading.point.origin != "marked"
    out = [("The app’s answer", "not enough to tell" if a.doubts else CLASSIFICATION[a.classification])]
    if a.chance_beyond is not None:
        out.append(("Chance of being offside", _chance(a.chance_beyond)))
    out.append(("Decided by", "where they stand" if ground else a.leading.point.part))
    by = {"user": "placed by hand", "ball": "the ball"}.get(line.set_by) or names.of(line.key)
    out += [("The line is set by", by), ("Line, from the goal line", f"{line.goal_distance_m:.2f} m")]
    if answer.automatic is not None:
        own = answer.automatic.result
        without = next((x for x in own.attackers if x.key == a.key), None) if own is not None else None
        out.append(("Without corrections", "not measured" if without is None
                    else f"{signed(without.margin_m)}, {plus_minus(without.uncertainty.range_m)}"))
    return out


def words(incident: IncidentRecord, called: str | None, verdict: VerdictRecord, answer: OffsideStatus,
          names: _Names) -> Page:
    a = next(x for x in answer.result.attackers if x.key == verdict.answer.key)
    video = re.sub(r"\.[A-Za-z0-9]{2,4}$", "", incident.video.file_name)
    at = verdict.decided_at.astimezone()
    return Page(
        title=called or video, decision=verdict.decision, note=verdict.note,
        where=f"{video}, {_clock(incident.timing.time_s)}, frame {incident.timing.frame_index}",
        decided=f"Decided {at.day} {at:%B %Y, %H:%M}", who=names.of(a.key), margin=distance(a.margin_m),
        range_and_side=f"{side_of(a.margin_m)}, {plus_minus(a.uncertainty.range_m)}",
        facts=_facts(a, answer, names), corrections=[names.say(c.text) for c in answer.corrections])


# --- drawing it -----------------------------------------------------------------------


class _Sheet:
    """Text and pictures placed in inches from the top left."""

    def __init__(self) -> None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        # Measured fine enough that rounding to dots does not count.
        self.figure = Figure(figsize=PAGE, dpi=400, facecolor="white")
        self._measure = FigureCanvasAgg(self.figure).get_renderer()

    def text(self, x: float, y: float, text: str, size: float, colour: str = INK, bold: bool = False,
             right: bool = False):
        """``y``: its first baseline."""
        return self.figure.text(x / PAGE[0], 1 - y / PAGE[1], text, fontsize=size, color=colour, family=FONTS,
                                weight="bold" if bold else "normal", ha="right" if right else "left", va="baseline",
                                parse_math=False)

    def width(self, text: str, size: float, bold: bool = False) -> float:
        made = self.text(0, 0, text, size, bold=bold)
        wide = made.get_window_extent(self._measure).width / self.figure.dpi
        made.remove()
        return wide

    def fitted(self, text: str, size: float, wide: float, bold: bool = False) -> str:
        """On one line, cut short if it has to be."""
        if self.width(text, size, bold) <= wide:
            return text
        while text and self.width(text + "…", size, bold) > wide:
            text = text[:-1]
        return text.rstrip() + "…"

    def lines(self, text: str, size: float, wide: float, most: int) -> list[str]:
        """Broken into lines that fit, ``most`` of them."""
        out: list[str] = []
        for paragraph in text.splitlines():
            line = ""
            for word in paragraph.split():
                longer = f"{line} {word}".strip()
                if line and self.width(longer, size) > wide:
                    out.append(line)
                    line = word
                else:
                    line = longer
                if len(out) > most:
                    break
            out.append(line)
        out = [self.fitted(line, size, wide) for line in out if line]
        return out if len(out) <= most else [*out[:most - 1], self.fitted(out[most - 1] + " …", size, wide)]

    def picture(self, image: Image.Image, x: float, y: float, wide: float, high: float) -> tuple[float, float]:
        """As large as fits there; its width and height."""
        scale = min(wide / image.width, high / image.height)
        w, h = image.width * scale, image.height * scale
        axes = self.figure.add_axes((x / PAGE[0], 1 - (y + h) / PAGE[1], w / PAGE[0], h / PAGE[1]))
        axes.imshow(image, aspect="auto", interpolation="none")
        axes.axis("off")
        return w, h

    def rule(self, y: float) -> None:
        from matplotlib.lines import Line2D

        at = 1 - y / PAGE[1]
        self.figure.add_artist(Line2D([LEFT / PAGE[0], (LEFT + WIDTH) / PAGE[0]], [at, at], color=RULE, linewidth=0.8))


def _rows(sheet: _Sheet, facts: Sequence[tuple[str, str]], x: float, y: float, wide: float) -> float:
    for label, value in facts:
        room = wide - sheet.width(label, 8.5) - 0.15
        sheet.text(x, y, label, 8.5, DIM)
        sheet.text(x + wide, y, sheet.fitted(value, 8.5, room), 8.5, right=True)
        y += 0.215
    return y


def draw(page: Page, footage: Image.Image, scene: Image.Image | None):
    sheet, right = _Sheet(), LEFT + WIDTH
    y = TOP + 0.12
    sheet.text(right, y, page.decided, 8.5, DIM, right=True)
    sheet.text(LEFT, y, sheet.fitted(page.title, 13, WIDTH - sheet.width(page.decided, 8.5) - 0.3, True), 13, bold=True)
    y += 0.2
    sheet.text(LEFT, y, sheet.fitted(page.where, 8.5, WIDTH), 8.5, DIM)
    y += 0.15
    sheet.rule(y)

    y += 0.44
    sheet.text(LEFT, y, DECISION[page.decision], 25, COLOUR[page.decision], bold=True)
    sheet.text(right, y, page.margin, 25, bold=True, right=True)
    y += 0.24
    beside = sheet.width(page.range_and_side, 9.5)
    sheet.text(LEFT, y, sheet.fitted(page.who, 9.5, WIDTH - beside - 0.3), 9.5, DIM)
    sheet.text(right, y, page.range_and_side, 9.5, DIM, right=True)
    y += 0.12
    if page.note:
        y += 0.14
        for line in sheet.lines(page.note, 9.5, WIDTH, 8):
            sheet.text(LEFT, y, line, 9.5)
            y += 0.18
    y += 0.06

    # From the bottom up: what is in words has the room it needs, the pictures the rest.
    foot = [*sheet.lines(ESTIMATE, 7.5, WIDTH, 2)]
    end = PAGE[1] - BOTTOM - 0.13 * (len(foot) - 1)
    for i, line in enumerate(foot):
        sheet.text(LEFT, end + 0.13 * i, line, 7.5, DIM)
    end -= 0.2
    if page.corrections:
        most = 7
        shown = page.corrections if len(page.corrections) <= most else page.corrections[:most - 1]
        listed = [sheet.fitted(text, 8.5, WIDTH) for text in shown]
        if len(shown) < len(page.corrections):
            listed.append(f"And {len(page.corrections) - len(shown)} more.")
        end -= 0.18 * len(listed) + 0.24
        sheet.text(LEFT, end + 0.16, "Corrected by hand", 9.5, bold=True)
        for i, line in enumerate(listed):
            sheet.text(LEFT, end + 0.36 + 0.18 * i, line, 8.5)
        end -= 0.08

    rows_high = 0.215 * len(page.facts)
    if scene is None:
        _, high = sheet.picture(footage, LEFT, y, WIDTH, end - y - rows_high - 0.25)
        _rows(sheet, page.facts, LEFT, y + high + 0.28, WIDTH)
    else:
        below = max(rows_high + 0.05, min(2.5, 4.2 * scene.height / scene.width))
        _, high = sheet.picture(footage, LEFT, y, WIDTH, end - y - below - 0.12)
        y += high + 0.12
        wide, _ = sheet.picture(scene, LEFT, y, 4.2, below)
        _rows(sheet, page.facts, LEFT + wide + 0.25, y + 0.14, WIDTH - wide - 0.25)
    return sheet.figure


def as_pdf(page: Page, footage: Image.Image, scene: Image.Image | None) -> bytes:
    import matplotlib

    out = io.BytesIO()
    # Matplotlib's settings are for the whole process. A character that no font has is drawn as a box, and said in the log.
    with _DRAWING, matplotlib.rc_context({"pdf.fonttype": 42, "pdf.compression": 9}):
        quiet = logging.getLogger("matplotlib.font_manager")
        before = quiet.level
        quiet.setLevel(logging.ERROR)  # it names every font in the list that is not installed
        try:
            draw(page, footage, scene).savefig(out, format="pdf", metadata={
                "Title": f"{page.title}: {DECISION[page.decision]}", "Creator": None, "Producer": None})
        finally:
            quiet.setLevel(before)
    return out.getvalue()


# --- the route ------------------------------------------------------------------------


def _picture(file: UploadFile, what: str) -> Image.Image:
    wrong = HTTPException(422, f"The picture of the {what} could not be read.")
    data = file.file.read(LARGEST + 1)
    if len(data) > LARGEST:
        raise wrong
    try:
        with Image.open(io.BytesIO(data), formats=("PNG", "JPEG")) as image:
            if image.width * image.height > MOST_PIXELS:
                raise wrong
            made = image.convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise wrong from None
    made.thumbnail((WIDEST, WIDEST))
    return made


def _names(text: str) -> _Names:
    try:
        given = json.loads(text)
        if not isinstance(given, dict) or len(given) > 1000:
            raise ValueError
        return _Names({str(k): " ".join(str(v).split())[:200] for k, v in given.items()})
    except ValueError:
        raise HTTPException(422, "The names could not be read.") from None


@router.post("/api/incidents/{incident_id}/report", response_class=Response)
def make_report(incident_id: str, request: Request,
                footage: Annotated[UploadFile, File(description="The frame with the line drawn on it (PNG, JPEG)")],
                scene: Annotated[UploadFile | None, File(description="The 3D")] = None,
                names: Annotated[str, Form(description="What everyone is called, by key, and ``team0``, ``team1``: "
                                                       "a JSON object")] = "{}") -> Response:
    called = _names(names)
    found, answer = status_of(request, incident_id)
    if found.verdict is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Decide first: the report says what was decided.")
    if found.changed:
        raise HTTPException(status.HTTP_409_CONFLICT, "The answer has changed since this was decided. Decide again "
                                                      "first, so that the report says what you decided on.")
    state = request.app.state
    page = words(state.incident_store.get(incident_id), state.projects.names().get(incident_id), found.verdict, answer,
                 called)
    pictures = _picture(footage, "footage"), _picture(scene, "3D") if scene is not None else None
    return Response(as_pdf(page, *pictures), media_type="application/pdf")
