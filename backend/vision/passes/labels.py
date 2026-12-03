"""Hand-labelled ball contacts: the ground truth of pass detection.

No dataset in the project says when a player touched the ball, so the
contacts are labelled by hand on SoccerNet GSR clips (``evaluation
.soccernet_gsr``), in the web app's "Contact labels" view, and saved one
file per clip under ``data/labels/contacts/gsr/<split>/<clip>.json``.

**What is a contact.** Every time a player (or goalkeeper) plays or touches
the ball: a pass, a shot, a cross, a dribbling touch, a first touch that
controls it, a header, a block or deflection off any part of the body, a
goalkeeper's save or catch, a throw-in. A bounce off the ground or the
post is not a contact.

**Which frame ("frame 2").** ``frame`` is the frame the offside line
would be drawn on: the one where the body part is on the ball, between the
frame before the kick (the foot arriving) and the frame after (the ball
gone). When several frames show it on the ball (a push, a trap), it is the
middle one (of two, the earlier). When no frame shows it (the touch fell
between two frames, or the ball was hidden), it is the frame nearest the
moment of contact, and ``visible_contact`` is then false. A touch is one
contact, however many frames the ball stays on the foot.

**Suggestions.** To label faster, the view can show the detector's
touches for the clip (``ClipSuggestions``, written by ``evaluation
pass-detection --suggest`` under ``data/labels/contacts/gsr-suggestions``).
They are never labels: the labeller steps to the right frame and marks
it, or dismisses the suggestion (``dismissed`` keeps its frame so it is not
shown again). A suggestion with a label within ``SUGGESTION_RADIUS``
frames counts as dealt with. ``seen`` records the frame ranges the labeller
has looked at, so a clip is not marked complete with parts never watched.

``kind`` is the body part, ``sure`` false when the labeller could not tell
whether it was a touch, or which frame, to within a frame (those are left
out of the frame-error scores, but a detection there is not counted as a
false one). ``gt_track_id`` is the GSR track ID of the player who touched
it, when the labeller clicked them.

A clip is scored only up to ``frames_labelled`` (its first frames: the
cached frames of ``evaluation.tracking_cache``) and only once it is marked
``complete``: a clip half labelled would make every unlabelled touch look
like a false detection.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LABELS = REPO_ROOT / "data" / "labels" / "contacts" / "gsr"
DEFAULT_SUGGESTIONS = REPO_ROOT / "data" / "labels" / "contacts" / "gsr-suggestions"
#: A suggestion this close (frames) to a label is taken to be that label's.
SUGGESTION_RADIUS = 3
SCHEMA_VERSION = 1
SPLITS = ("valid", "test")
_CLIP_PATTERN = re.compile(r"^SNGS-\d{3,4}$")

ContactKind = Literal["foot", "head", "body", "hand", "unknown"]
CONTACT_KINDS: tuple[ContactKind, ...] = ("foot", "head", "body", "hand", "unknown")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ContactLabel(_Model):
    #: Position of the frame in the clip (0-based, as ``CachedClip.frames``).
    frame: Annotated[int, Field(ge=0)]
    kind: ContactKind = "foot"
    #: Whether a frame shows the body part touching the ball (see the module
    #: doc); false when the touch fell between frames or was hidden.
    visible_contact: bool = True
    #: False when the labeller was unsure it was a touch, or of its frame.
    sure: bool = True
    #: The GSR track ID of the player who touched the ball, when known.
    gt_track_id: int | None = None
    note: Annotated[str, Field(max_length=200)] | None = None


class ClipContactLabels(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    dataset: Literal["soccernet-gsr"] = "soccernet-gsr"
    split: str
    clip: str
    #: The clip's first frames the labels cover (the scored frames).
    frames_labelled: Annotated[int, Field(ge=0)]
    #: Set once every contact in those frames is labelled.
    complete: bool = False
    labels: list[ContactLabel] = []
    #: Frames of the suggestions the labeller dismissed (not a touch).
    dismissed: list[Annotated[int, Field(ge=0)]] = []
    #: Inclusive ``(first, last)`` frame ranges the labeller has looked at.
    seen: list[tuple[int, int]] = []
    updated_at: datetime | None = None

    def sorted(self) -> ClipContactLabels:
        """A copy with the labels in frame order, one per frame, the
        dismissed frames sorted and the seen ranges merged."""
        by_frame = {label.frame: label for label in self.labels}
        return self.model_copy(update={"labels": [by_frame[f] for f in sorted(by_frame)],
                                       "dismissed": sorted(set(self.dismissed)),
                                       "seen": merge_ranges(self.seen)})

    def seen_frames(self) -> int:
        """How many of the labelled frames have been looked at."""
        return sum(max(0, min(b, self.frames_labelled - 1) - max(a, 0) + 1) for a, b in merge_ranges(self.seen))


def merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Inclusive ranges merged where they overlap or touch, in order."""
    out: list[list[int]] = []
    for a, b in sorted((min(a, b), max(a, b)) for a, b in ranges):
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


class ContactSuggestion(_Model):
    """One touch the detector found: a hint for the labeller, not a label."""

    frame: Annotated[int, Field(ge=0)]
    confidence: float
    #: Whether the app would show it (confidence at or over its threshold).
    shown: bool
    kind: Literal["pass", "touch"]
    part: str | None = None
    onset: bool = False


class ClipSuggestions(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    split: str
    clip: str
    generated_at: datetime
    #: How they were made (stage, ball, settings, touch model).
    source: dict = {}
    suggestions: list[ContactSuggestion] = []


class LabelPathError(ValueError):
    pass


def check_clip(split: str, clip: str) -> None:
    """Reject an unknown split or a clip name that is not a GSR clip (which
    also blocks path traversal)."""
    if split not in SPLITS:
        raise LabelPathError(f"Unknown split {split!r}; expected one of {SPLITS}.")
    if not _CLIP_PATTERN.fullmatch(clip):
        raise LabelPathError(f"{clip!r} is not a GSR clip name.")


def label_path(split: str, clip: str, root: Path = DEFAULT_LABELS) -> Path:
    check_clip(split, clip)
    return root / split / f"{clip}.json"


def load_labels(split: str, clip: str, root: Path = DEFAULT_LABELS) -> ClipContactLabels | None:
    path = label_path(split, clip, root)
    if not path.is_file():
        return None
    return ClipContactLabels.model_validate(json.loads(path.read_text(encoding="utf-8")))


def save_labels(labels: ClipContactLabels, root: Path = DEFAULT_LABELS) -> ClipContactLabels:
    """Write one clip's labels atomically, in frame order, stamped now."""
    path = label_path(labels.split, labels.clip, root)
    out = labels.sorted().model_copy(update={"updated_at": datetime.now(timezone.utc)})
    for label in out.labels:
        if label.frame >= out.frames_labelled:
            raise ValueError(f"Frame {label.frame} is past the labelled frames ({out.frames_labelled}).")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_bytes(out.model_dump_json(indent=2).encode("utf-8"))
    os.replace(temp, path)
    return out


def suggestions_path(split: str, clip: str, root: Path = DEFAULT_SUGGESTIONS) -> Path:
    check_clip(split, clip)
    return root / split / f"{clip}.json"


def load_suggestions(split: str, clip: str, root: Path = DEFAULT_SUGGESTIONS) -> ClipSuggestions | None:
    path = suggestions_path(split, clip, root)
    if not path.is_file():
        return None
    return ClipSuggestions.model_validate(json.loads(path.read_text(encoding="utf-8")))


def save_suggestions(suggestions: ClipSuggestions, root: Path = DEFAULT_SUGGESTIONS) -> Path:
    path = suggestions_path(suggestions.split, suggestions.clip, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_bytes(suggestions.model_dump_json(indent=1).encode("utf-8"))
    os.replace(temp, path)
    return path


def load_split_labels(split: str, root: Path = DEFAULT_LABELS, complete_only: bool = True) -> dict[str, ClipContactLabels]:
    """Every labelled clip of a split (by default only those marked
    complete), by clip name."""
    folder = root / split
    out: dict[str, ClipContactLabels] = {}
    if not folder.is_dir():
        return out
    for path in sorted(folder.glob("*.json")):
        labels = ClipContactLabels.model_validate(json.loads(path.read_text(encoding="utf-8")))
        if labels.complete or not complete_only:
            out[labels.clip] = labels
    return out
