"""Contact-label routes: label by hand when players touch the ball in
SoccerNet GSR clips, the ground truth of pass detection
(``backend.vision.passes.labels``).

- ``GET /api/labels/contacts/clips``: the clips to label (those of the
  player-tracking cache, whose frames the benchmarks score) with how far
  each is labelled;
- ``GET /api/labels/contacts/{split}/{clip}``: one clip: its size, frames
  to label, the annotated ball's centre in every frame (for its trail), the
  labels so far and the detector's suggestions, if made;
- ``GET .../{split}/{clip}/frames/{frame}``: one frame's annotated people
  (box, GSR track ID, team) and ball; ``.../frames/{frame}/image`` its
  JPEG;
- ``PUT /api/labels/contacts/{split}/{clip}``: replace the clip's labels
  (``{"complete": bool, "labels": [...], "dismissed": [...], "seen": [...]}``).

Beside the frames, GSR's own annotations, and the detector's suggested
touches (``passes.labels.ClipSuggestions``) when they have been made: the
view lets the labeller hide them, and a suggestion is never a label until
the labeller marks the frame themselves.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from backend.vision.evaluation.soccernet_gsr import DEFAULT_GSR, GsrFrame, read_sequence
from backend.vision.evaluation.tracking_cache import DEFAULT_CACHE
from backend.vision.passes.labels import (
    DEFAULT_LABELS,
    DEFAULT_SUGGESTIONS,
    SPLITS,
    SUGGESTION_RADIUS,
    ClipContactLabels,
    ContactLabel,
    ContactSuggestion,
    LabelPathError,
    check_clip,
    load_labels,
    load_suggestions,
    save_labels,
)

router = APIRouter(prefix="/api/labels/contacts", tags=["contact labels"])

Box = tuple[float, float, float, float]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LabelClipSummary(_Model):
    split: str
    clip: str
    match: str | None = None
    frames_labelled: int
    labels: int
    complete: bool
    #: Frames the labeller has looked at.
    seen_frames: int = 0


class LabelClip(_Model):
    split: str
    clip: str
    match: str | None = None
    fps: float
    width: int
    height: int
    #: The frames to label: the clip's first ``frames_labelled``.
    frames_labelled: int
    #: The annotated ball's centre in each of those frames (``None``: not
    #: annotated there).
    ball: list[tuple[float, float] | None]
    labels: ClipContactLabels
    #: The detector's touches (hints, not labels; empty when none were made).
    suggestions: list[ContactSuggestion] = []
    #: How they were made, and the frames within which a label takes one up.
    suggestions_source: dict | None = None
    suggestion_radius: int = SUGGESTION_RADIUS


class LabelPerson(_Model):
    track_id: int | None
    class_name: str
    team: str | None
    box: Box


class LabelFrame(_Model):
    frame: int
    people: list[LabelPerson]
    ball: Box | None


class ContactLabelsInput(_Model):
    complete: bool = False
    labels: Annotated[list[ContactLabel], Field(max_length=2000)]
    dismissed: Annotated[list[Annotated[int, Field(ge=0)]], Field(max_length=5000)] = []
    seen: Annotated[list[tuple[int, int]], Field(max_length=5000)] = []


class ContactLabelSource:
    """Where the clips, the cache that says which frames are scored, and
    the labels are; the last few clips' annotations are kept in memory."""

    def __init__(self, gsr: Path = DEFAULT_GSR, cache: Path = DEFAULT_CACHE, labels: Path = DEFAULT_LABELS,
                 suggestions: Path = DEFAULT_SUGGESTIONS) -> None:
        self.gsr, self.cache, self.labels, self.suggestions = gsr, cache, labels, suggestions
        self._sequences: OrderedDict[tuple[str, str], list[GsrFrame]] = OrderedDict()
        self._lock = threading.Lock()

    def clips(self) -> list[tuple[str, str, str | None, int]]:
        """``(split, clip, match, frames to label)`` of every cached clip;
        without a cache, every GSR clip of the split, whole."""
        out = []
        for split in SPLITS:
            folder = self.cache / split
            metas = sorted(p for p in folder.glob("SNGS-*.json")) if folder.is_dir() else []
            if metas:
                for meta_path in metas:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    out.append((split, meta["clip"], str(meta.get("match")), self._frames(split, meta["clip"], meta)))
            elif (self.gsr / split).is_dir():
                for folder in sorted((self.gsr / split).iterdir()):
                    if (folder / "Labels-GameState.json").is_file():
                        out.append((split, folder.name, None, len(self.sequence(split, folder.name))))
        return out

    def _frames(self, split: str, clip: str, meta: dict) -> int:
        requested = meta.get("frames_requested")
        if requested:
            return int(requested)
        images = self.gsr / split / clip / "img1"
        if images.is_dir():  # every frame of a GSR clip is labelled
            return sum(1 for _ in images.glob("*.jpg"))
        return len(self.sequence(split, clip))

    def frames_labelled(self, split: str, clip: str) -> int:
        meta_path = self.cache / split / f"{clip}.json"
        if meta_path.is_file():
            return self._frames(split, clip, json.loads(meta_path.read_text(encoding="utf-8")))
        return len(self.sequence(split, clip))

    def sequence(self, split: str, clip: str) -> list[GsrFrame]:
        check_clip(split, clip)
        key = (split, clip)
        with self._lock:
            if key in self._sequences:
                self._sequences.move_to_end(key)
                return self._sequences[key]
        folder = self.gsr / split / clip
        if not (folder / "Labels-GameState.json").is_file():
            raise FileNotFoundError(clip)
        frames = read_sequence(folder)
        with self._lock:
            self._sequences[key] = frames
            while len(self._sequences) > 4:
                self._sequences.popitem(last=False)
        return frames


def _source(request: Request) -> ContactLabelSource:
    source = getattr(request.app.state, "contact_labels", None)
    if source is None:
        source = request.app.state.contact_labels = ContactLabelSource()
    return source


def _sequence(source: ContactLabelSource, split: str, clip: str) -> list[GsrFrame]:
    try:
        return source.sequence(split, clip)
    except LabelPathError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from None
    except FileNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No GSR clip {split}/{clip}.") from None


def _labels(source: ContactLabelSource, split: str, clip: str, frames: int) -> ClipContactLabels:
    stored = load_labels(split, clip, source.labels)
    return stored or ClipContactLabels(split=split, clip=clip, frames_labelled=frames)


def _frame(frames: list[GsrFrame], frame: int, limit: int) -> GsrFrame:
    if not 0 <= frame < min(limit, len(frames)):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This frame is not one to label.")
    return frames[frame]


@router.get("/clips")
def label_clips(request: Request) -> list[LabelClipSummary]:
    source = _source(request)
    out = []
    for split, clip, match, frames in source.clips():
        stored = load_labels(split, clip, source.labels)
        out.append(LabelClipSummary(split=split, clip=clip, match=match, frames_labelled=frames,
                                    labels=len(stored.labels) if stored else 0,
                                    complete=bool(stored and stored.complete),
                                    seen_frames=stored.seen_frames() if stored else 0))
    return out


@router.get("/{split}/{clip}")
def label_clip(split: str, clip: str, request: Request) -> LabelClip:
    source = _source(request)
    frames = _sequence(source, split, clip)
    limit = min(source.frames_labelled(split, clip), len(frames))
    ball: list[tuple[float, float] | None] = []
    for f in frames[:limit]:
        b = next((b for b in f.boxes if b.class_name == "ball"), None)
        ball.append(None if b is None else (round((b.x_min + b.x_max) / 2, 1), round((b.y_min + b.y_max) / 2, 1)))
    info = json.loads((source.gsr / split / clip / "Labels-GameState.json").read_text(encoding="utf-8")).get("info", {})
    first = frames[0]
    suggested = load_suggestions(split, clip, source.suggestions)
    return LabelClip(split=split, clip=clip, match=str(info.get("game_id")) if info.get("game_id") else None,
                     fps=float(info.get("frame_rate", 25)), width=first.width, height=first.height,
                     frames_labelled=limit, ball=ball, labels=_labels(source, split, clip, limit),
                     suggestions=[s for s in suggested.suggestions if s.frame < limit] if suggested else [],
                     suggestions_source=suggested.source if suggested else None)


@router.get("/{split}/{clip}/frames/{frame}")
def label_frame(split: str, clip: str, frame: int, request: Request) -> LabelFrame:
    source = _source(request)
    frames = _sequence(source, split, clip)
    f = _frame(frames, frame, source.frames_labelled(split, clip))
    people, ball = [], None
    for b in f.boxes:
        box = (b.x_min, b.y_min, b.x_max, b.y_max)
        if b.class_name == "ball":
            ball = box
        else:
            people.append(LabelPerson(track_id=b.track_id, class_name=b.class_name, team=b.team, box=box))
    return LabelFrame(frame=frame, people=people, ball=ball)


@router.get("/{split}/{clip}/frames/{frame}/image", response_class=FileResponse)
def label_frame_image(split: str, clip: str, frame: int, request: Request) -> FileResponse:
    source = _source(request)
    frames = _sequence(source, split, clip)
    f = _frame(frames, frame, source.frames_labelled(split, clip))
    if not f.path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The frame's image is missing.")
    return FileResponse(f.path, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400, immutable"})


@router.put("/{split}/{clip}")
def put_labels(split: str, clip: str, body: ContactLabelsInput, request: Request) -> ClipContactLabels:
    source = _source(request)
    frames = _sequence(source, split, clip)
    limit = min(source.frames_labelled(split, clip), len(frames))
    try:
        return save_labels(ClipContactLabels(split=split, clip=clip, frames_labelled=limit, complete=body.complete,
                                             labels=body.labels, dismissed=body.dismissed, seen=body.seen),
                           source.labels)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None
