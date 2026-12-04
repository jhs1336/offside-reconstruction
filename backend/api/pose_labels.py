"""Pose-label routes: label broadcast players' body landmarks by hand, the
truth the 2D pose models are scored on (``backend.vision.pose.labels``).

- ``GET /api/labels/pose``: the landmarks to label and every person of the
  sample with how far they are labelled (the sample is drawn from the
  incidents the first time, then frozen);
- ``GET /api/labels/pose/{task_id}``: one person (incident, box) and their
  labels;
- ``PUT /api/labels/pose/{task_id}``: replace their labels.

The frame itself is the incident's (``GET /api/incidents/{id}/frame``).
No model's landmarks are served here: the labeller labels from the image
alone.
"""

from __future__ import annotations

import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict

from backend.vision.pose.labels import (
    DEFAULT_ROOT,
    INCIDENTS,
    LABELLED,
    LabelPathError,
    PersonPoseLabels,
    PoseLabelSample,
    PoseLabelTask,
    check_task_id,
    load_labels,
    load_sample,
    make_sample,
    save_labels,
)

router = APIRouter(prefix="/api/labels/pose", tags=["pose labels"])


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PoseLabelTaskSummary(_Model):
    task: PoseLabelTask
    status: str
    points: int
    visible: int


class PoseLabelOverview(_Model):
    landmarks: list[str]
    created_at: str
    tasks: list[PoseLabelTaskSummary]


class PoseLabelPerson(_Model):
    task: PoseLabelTask
    labels: PersonPoseLabels


class PoseLabelSource:
    """Where the sample and labels are, and the incidents it is drawn from."""

    def __init__(self, root: Path = DEFAULT_ROOT, incidents: Path = INCIDENTS) -> None:
        self.root, self.incidents = root, incidents
        self._lock = threading.Lock()

    def sample(self) -> PoseLabelSample:
        with self._lock:
            sample = load_sample(self.root)
            if sample is None:
                sample = make_sample(self.root, self.incidents)
            return sample

    def task(self, task_id: str) -> PoseLabelTask:
        try:
            check_task_id(task_id)
        except LabelPathError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"No person {task_id!r} in the sample.") from None
        for t in self.sample().tasks:
            if t.id == task_id:
                return t
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No person {task_id!r} in the sample.")


def _source(request: Request) -> PoseLabelSource:
    source = getattr(request.app.state, "pose_labels", None)
    if source is None:
        source = request.app.state.pose_labels = PoseLabelSource()
    return source


@router.get("")
def pose_label_overview(request: Request) -> PoseLabelOverview:
    source = _source(request)
    sample = source.sample()
    tasks = []
    for t in sample.tasks:
        labels = load_labels(t.id, source.root)
        tasks.append(PoseLabelTaskSummary(task=t, status=labels.status, points=len(labels.points),
                                          visible=sum(p.visible for p in labels.points)))
    return PoseLabelOverview(landmarks=list(LABELLED), created_at=sample.created_at.isoformat(), tasks=tasks)


@router.get("/{task_id}")
def pose_label_person(task_id: str, request: Request) -> PoseLabelPerson:
    source = _source(request)
    task = source.task(task_id)
    return PoseLabelPerson(task=task, labels=load_labels(task.id, source.root))


@router.put("/{task_id}")
def put_pose_labels(task_id: str, labels: PersonPoseLabels, request: Request) -> PoseLabelPerson:
    source = _source(request)
    task = source.task(task_id)
    if labels.task_id != task.id:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "task_id does not match the path.")
    if labels.status == "done" and not labels.points:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "A person marked done needs landmarks.")
    return PoseLabelPerson(task=task, labels=save_labels(labels, source.root))
