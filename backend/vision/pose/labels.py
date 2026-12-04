"""Hand-labelled body landmarks of broadcast players: the truth that 2D
pose models (and later, 3D reconstructions projected back) are scored on.

No public dataset has full-body keypoints of footballers in broadcast
footage with feet: COCO-WholeBody is everyday photos, 3DSP (shooters in
SoccerNet broadcasts) has no feet, head top or crowds, and WorldPose is
gated. So about 100 people of the project's own incident frames are
labelled by hand, in the web app's "Pose labels" view.

**The sample** (``sample.json``) is drawn once, deterministically, from
the incidents' detected players, goalkeepers and referees, and then frozen:
the frames never change (``frame.png`` is never rewritten), and each task
keeps its own box, so re-running detection does not move it. Up to
``CROWDED_SHARE`` of it is people overlapped by another person's box by
at least a fifth (where models borrow a neighbour's limbs); the rest is
spread over the heights, and over the incidents (at most ``PER_INCIDENT``
each). People shorter than ``MIN_HEIGHT`` or taller than ``MAX_HEIGHT``
(close-ups) are left out.

**What is labelled.** The ``LABELLED`` landmarks, in their Halpe-26
meaning (``pose.landmarks``): the head top (the highest point of the
skull, not the hair), the nose, the neck (between the shoulders, at the
base of the throat), the joint centres of the shoulders, elbows, wrists,
hips, knees and ankles, the back of each heel and the tip of each boot.
Left and right are the player's own. Eyes, ears and small toes are a
pixel or two apart on a 100 px player and are not labelled.

Each point is ``visible`` (seen in the frame) or not (hidden behind the
body or another player, its place judged from the rest of the body). A
landmark left out is one the labeller could not place at all (outside the
frame, or too blurred to say). A person can be ``skipped`` (not a person,
box on two people, too blurred) instead of labelled; only ``done`` people
are scored.

The labeller is never shown a model's landmarks while labelling, so the
truth does not lean towards any model.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = REPO_ROOT / "data" / "labels" / "pose"
INCIDENTS = REPO_ROOT / "data" / "incidents"

LABELLED: tuple[str, ...] = (
    "head_top", "nose", "neck",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_big_toe", "right_big_toe",
)
PEOPLE_CLASSES = ("player", "goalkeeper", "referee")
SAMPLE_SIZE = 100
CROWDED_SHARE = 0.4
CROWDED_OVERLAP = 0.2
PER_INCIDENT = 8
MIN_HEIGHT = 30.0
#: Taller people are from close-ups and replays, not the wide shot offside is judged on.
MAX_HEIGHT = 250.0
SEED = 8

_TASK_ID = re.compile(r"^p\d{3}$")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PoseLabelTask(_Model):
    id: str
    incident_id: str
    #: The detection the box came from, when the sample was drawn.
    detection_id: str
    class_name: str
    #: ``x0, y0, x1, y1`` in the frame's pixels.
    box: tuple[float, float, float, float]
    #: The largest share of this box covered by another person's box.
    overlap: float
    crowded: bool


class PoseLabelSample(_Model):
    schema_version: int = 1
    created_at: datetime
    seed: int
    landmarks: list[str]
    #: Each incident's frame, by its pixels' SHA-256 when drawn.
    frames: dict[str, str]
    tasks: list[PoseLabelTask]


class PointLabel(_Model):
    name: str
    u: float
    v: float
    visible: bool = True


class PersonPoseLabels(_Model):
    schema_version: int = 1
    task_id: str
    status: Literal["todo", "done", "skipped"] = "todo"
    points: Annotated[list[PointLabel], Field(max_length=len(LABELLED))] = []
    note: Annotated[str, Field(max_length=500)] = ""
    updated_at: datetime | None = None

    @model_validator(mode="after")
    def _known_once(self) -> "PersonPoseLabels":
        names = [p.name for p in self.points]
        unknown = sorted(set(names) - set(LABELLED))
        if unknown:
            raise ValueError(f"unknown landmarks: {', '.join(unknown)}")
        if len(set(names)) != len(names):
            raise ValueError("a landmark is labelled twice")
        return self


class LabelPathError(ValueError):
    pass


def check_task_id(task_id: str) -> None:
    if not _TASK_ID.match(task_id):
        raise LabelPathError(f"not a task id: {task_id!r}")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_bytes(text.encode("utf-8"))
    os.replace(temp, path)


# ------------------------------------------------------------------- sample

def _box(det: dict) -> tuple[float, float, float, float]:
    b = det["box"]
    return (float(b["x_min"]), float(b["y_min"]), float(b["x_max"]), float(b["y_max"]))


def _overlaps(boxes: np.ndarray) -> np.ndarray:
    if len(boxes) < 2:
        return np.zeros(len(boxes))
    x0 = np.maximum(boxes[:, None, 0], boxes[None, :, 0])
    y0 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
    x1 = np.minimum(boxes[:, None, 2], boxes[None, :, 2])
    y1 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    np.fill_diagonal(inter, 0)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return (inter / area[:, None]).max(axis=1)


def candidates(incidents: Path = INCIDENTS) -> tuple[list[PoseLabelTask], dict[str, str]]:
    """Every detected person of every incident with detections (ids not yet
    given), and each incident's frame hash."""
    people: list[PoseLabelTask] = []
    frames: dict[str, str] = {}
    for folder in sorted(p for p in incidents.iterdir() if p.is_dir()):
        path = folder / "detections.json"
        if not path.is_file() or not (folder / "frame.png").is_file():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        result = record["result"]
        dets = [d for d in result["detections"] if d["class_name"] in PEOPLE_CLASSES]
        if not dets:
            continue
        frames[folder.name] = result["image"]["pixel_sha256"]
        boxes = np.array([_box(d) for d in dets])
        overlap = _overlaps(boxes)
        for d, box, o in zip(dets, boxes, overlap):
            if not MIN_HEIGHT <= box[3] - box[1] <= MAX_HEIGHT:
                continue
            people.append(PoseLabelTask(id="", incident_id=folder.name, detection_id=d["id"],
                                        class_name=d["class_name"], box=tuple(round(float(v), 2) for v in box),
                                        overlap=round(float(o), 3), crowded=bool(o >= CROWDED_OVERLAP)))
    return people, frames


def draw_sample(people: list[PoseLabelTask], size: int = SAMPLE_SIZE, seed: int = SEED) -> list[PoseLabelTask]:
    """Up to ``CROWDED_SHARE`` crowded people, the rest from the others
    spread evenly over three height bands; at most ``PER_INCIDENT`` from
    one incident. Ids ``p001``... in the order drawn."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(people))
    per_incident: dict[str, int] = {}
    chosen: list[int] = []

    def take(pool: list[int], n: int) -> None:
        for i in pool:
            if n <= 0:
                return
            inc = people[i].incident_id
            if i in chosen or per_incident.get(inc, 0) >= PER_INCIDENT:
                continue
            chosen.append(i)
            per_incident[inc] = per_incident.get(inc, 0) + 1
            n -= 1

    crowded = [int(i) for i in order if people[i].crowded]
    take(crowded, round(size * CROWDED_SHARE))
    clear = [int(i) for i in order if not people[i].crowded]
    if clear:
        heights = np.array([people[i].box[3] - people[i].box[1] for i in clear])
        edges = np.quantile(heights, [1 / 3, 2 / 3])
        bands = [[i for i, h in zip(clear, heights) if np.searchsorted(edges, h) == b] for b in range(3)]
        left = size - len(chosen)
        for b, band in enumerate(bands):
            take(band, left // 3 + (1 if b < left % 3 else 0))
    # Whatever is still short (a band or the crowded ran out), from anyone.
    take([int(i) for i in order], size - len(chosen))
    return [people[i].model_copy(update={"id": f"p{n + 1:03d}"}) for n, i in enumerate(chosen)]


def sample_path(root: Path = DEFAULT_ROOT) -> Path:
    return root / "sample.json"


def load_sample(root: Path = DEFAULT_ROOT) -> PoseLabelSample | None:
    path = sample_path(root)
    if not path.is_file():
        return None
    return PoseLabelSample.model_validate_json(path.read_bytes())


def make_sample(root: Path = DEFAULT_ROOT, incidents: Path = INCIDENTS, size: int = SAMPLE_SIZE,
                seed: int = SEED) -> PoseLabelSample:
    """Draw and save the sample. Refuses to replace one that exists: its
    labels are tied to its tasks."""
    if sample_path(root).exists():
        raise FileExistsError(f"{sample_path(root)} exists; the sample is frozen once drawn")
    people, frames = candidates(incidents)
    tasks = draw_sample(people, size, seed)
    used = {t.incident_id for t in tasks}
    sample = PoseLabelSample(created_at=datetime.now(timezone.utc), seed=seed, landmarks=list(LABELLED),
                             frames={k: v for k, v in frames.items() if k in used}, tasks=tasks)
    _write(sample_path(root), sample.model_dump_json(indent=1))
    return sample


# ------------------------------------------------------------------- labels

def label_path(task_id: str, root: Path = DEFAULT_ROOT) -> Path:
    check_task_id(task_id)
    return root / "people" / f"{task_id}.json"


def load_labels(task_id: str, root: Path = DEFAULT_ROOT) -> PersonPoseLabels:
    path = label_path(task_id, root)
    if not path.is_file():
        return PersonPoseLabels(task_id=task_id)
    return PersonPoseLabels.model_validate_json(path.read_bytes())


def save_labels(labels: PersonPoseLabels, root: Path = DEFAULT_ROOT) -> PersonPoseLabels:
    """Write one person's labels atomically, points in ``LABELLED`` order,
    stamped now."""
    order = {n: i for i, n in enumerate(LABELLED)}
    out = labels.model_copy(update={"points": sorted(labels.points, key=lambda p: order[p.name]),
                                    "updated_at": datetime.now(timezone.utc)})
    _write(label_path(labels.task_id, root), out.model_dump_json(indent=1))
    return out


def all_labels(root: Path = DEFAULT_ROOT) -> dict[str, PersonPoseLabels]:
    sample = load_sample(root)
    if sample is None:
        return {}
    return {t.id: load_labels(t.id, root) for t in sample.tasks}


def truth_array(sample: PoseLabelSample, labels: dict[str, PersonPoseLabels],
                landmarks: tuple[str, ...]) -> tuple[list[PoseLabelTask], np.ndarray]:
    """The ``done`` people and their truth ``(P, len(landmarks), 4)``:
    ``u, v, labelled, visible`` (``u, v`` NaN where not labelled)."""
    index = {n: i for i, n in enumerate(landmarks)}
    tasks = [t for t in sample.tasks if labels.get(t.id) and labels[t.id].status == "done"]
    out = np.zeros((len(tasks), len(landmarks), 4))
    out[..., :2] = np.nan
    for p, t in enumerate(tasks):
        for point in labels[t.id].points:
            out[p, index[point.name]] = (point.u, point.v, 1.0, float(point.visible))
    return tasks, out
