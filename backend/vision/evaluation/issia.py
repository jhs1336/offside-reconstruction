"""ISSIA soccer: two minutes of a match seen by six fixed cameras, with the
ball and the players labelled in every view and the ball placed in 3D.

The one set in the project with a *true height*: opposite cameras see the
same ball and the same players at the same moment, so where their rays cross
is where the ball, or a player's foot or hip, was. Each camera alone looks
much like a broadcast main camera (21 m up, 60-120 m away, 1920x1080, 25
fps), so one view can be read as the app reads a broadcast and scored against
what the others say (``airborne_truth``, ``airborne_benchmark``).

Two sources, both local under ``data/samples/issia-3d`` and never in git:

- the videos and the labels, ``annotation/*.xgtf`` (ViPER: a box for each
  person, a point for the ball, by frame), from the authors' page: for
  non-commercial research (D'Orazio et al., AVSS 2009);
- the cameras and the ball in 3D, ``issia_calibration.json`` and
  ``ISSIA-3D.csv``, from SoccerNet-v3D (Gutierrez-Perez and Agudo, CVPRW
  2025; GPL-2.0).

**Frames.** The ``frame`` here is the CSV's, common to all six, and the videos'
own. The label files are 8 frames ahead of it (found by matching the ball's
labelled pixels with the CSV's); in cameras 1, 2, 5 and 6 the people's boxes are
two frames less ahead than the ball's points (``PEOPLE_LATE``, measured).

**Which heights are true.** Only those from cameras on opposite sides. The file
also crosses rays of cameras on one side, which run nearly along each other:
balls plainly rolling then come out 1.1 m up. Those are left out.

**Mirrored.** The videos of cameras 2 and 6 come mirrored, and so do the people's
boxes in their label files, though not the ball's points: both are turned back
here (as they come, 6-12% of those people stand within 1.8 m of someone the
opposite camera sees; turned back, 79-81% do).
"""

from __future__ import annotations

import ast
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ISSIA = REPO_ROOT / "data" / "samples" / "issia-3d"
CAMERAS = (1, 2, 3, 4, 5, 6)
#: Their downloadable videos and people's boxes are mirrored left to right.
MIRRORED = (2, 6)
#: Frames the people's boxes are behind the ball's points in the label files: the
#: shift at which the moving pixels of the video fill the boxes best. The same
#: (within a frame) at six moments spread over each video, so none drifts.
PEOPLE_LATE = {1: 2, 2: 2, 3: 0, 4: 0, 5: 2, 6: 2}
#: The two sides of the pitch the cameras stand on.
SIDES = ((1, 3, 5), (2, 4, 6))
FPS = 25.0
WIDTH = 1920
#: The pitch the cameras were calibrated on (SoccerNet's template).
PITCH = (105.0, 68.0)
#: World axes (``x`` along, ``y`` up, ``z`` across, from a corner) to
#: SoccerNet's (from the centre spot, ``z`` down).
_TO_SOCCERNET = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
_SPAN = re.compile(r"(\d+):(\d+)")


def _world(p) -> np.ndarray:
    p = np.asarray(p, np.float64).reshape(-1, 3)
    return np.column_stack([p[:, 0] + PITCH[0] / 2, -p[:, 2], p[:, 1] + PITCH[1] / 2])


def camera_of(entry: dict) -> Camera:
    """One camera of the calibration file in the project's world."""
    cx, cy = entry["principal_point"]
    # Ours has its principal point at the middle of the image: the file's are
    # half a pixel from it.
    return Camera(focal_px=float(entry["x_focal_length"]),
                  rotation=np.asarray(entry["rotation_matrix"], np.float64) @ _TO_SOCCERNET,
                  centre=_world(entry["position_meters"])[0], width=WIDTH, height=int(round(2 * cy + 1)))


@dataclass
class Issia:
    root: Path
    cameras: dict[int, Camera]
    #: Common frame to the ball's centre in world metres.
    ball: dict[int, np.ndarray]
    #: The cameras whose rays gave it.
    ball_from: dict[int, tuple[int, ...]]
    #: Per camera: common frame to the ball's labelled pixel.
    ball_px: dict[int, dict[int, tuple[float, float]]]
    #: Per camera: common frame to ``{label: (x_min, y_min, x_max, y_max)}``.
    people: dict[int, dict[int, dict[int, tuple[float, float, float, float]]]]
    _videos: dict = field(default_factory=dict, repr=False)

    def video(self, camera: int) -> Path:
        found = [p for p in (self.root / "sequences").rglob("*.avi") if re.search(rf"ID-{camera}\b", p.name)]
        if not found:
            raise FileNotFoundError(f"No video of camera {camera} under {self.root / 'sequences'}")
        return found[0]

    def image(self, camera: int, frame: int) -> np.ndarray | None:
        """A camera's frame (BGR) at a common frame, the right way round.
        Reading on from the last one is quick; going back seeks."""
        import cv2

        want = frame
        cap, at = self._videos.get(camera, (None, None))
        if cap is None:
            cap, at = cv2.VideoCapture(str(self.video(camera))), 0
        if want < at or want - at > 200:
            cap.set(cv2.CAP_PROP_POS_FRAMES, want)
            at = want
        while at < want:
            cap.grab()
            at += 1
        ok, image = cap.read()
        self._videos[camera] = (cap, at + 1)
        if not ok:
            return None
        return image[:, ::-1].copy() if camera in MIRRORED else image


def _labels(path: Path) -> tuple[dict[int, tuple[float, float]], dict[int, dict[int, tuple[float, float, float, float]]]]:
    """One ViPER file by its own frames: the ball's points and the people's boxes."""
    ball: dict[int, tuple[float, float]] = {}
    people: dict[int, dict[int, tuple[float, float, float, float]]] = {}
    label = None
    with path.open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line.startswith("<object "):
                label = int(re.search(r'\bid="(\d+)"', line).group(1))
            elif line.startswith(("<data:point", "<data:bbox")):
                a = dict(re.findall(r'(\w+)="([^"]*)"', line))
                first, last = map(int, _SPAN.match(a["framespan"]).groups())
                for f in range(first, last + 1):
                    if line.startswith("<data:point"):
                        ball[f] = (float(a["x"]), float(a["y"]))
                    else:
                        x, y = float(a["x"]), float(a["y"])
                        people.setdefault(f, {})[label] = (x, y, x + float(a["width"]), y + float(a["height"]))
    return ball, people


def _turned(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = box
    return WIDTH - x1, y0, WIDTH - x0, y1


def _offset(labelled: dict[int, tuple[float, float]], common: dict[int, tuple[float, float]]) -> int:
    """How many frames a camera's own labels are ahead of the CSV's."""
    best, most = 0, -1
    for shift in range(-60, 61):
        same = sum(1 for f, p in common.items() if (q := labelled.get(f + shift)) and abs(q[0] - p[0]) + abs(q[1] - p[1]) < 1)
        if same > most:
            best, most = shift, same
    if most < 0.9 * len(common):
        raise ValueError(f"The labels match the 3D file in only {most} of {len(common)} frames.")
    return best


def load(root: Path = DEFAULT_ISSIA) -> Issia:
    entries = json.loads((root / "issia_calibration.json").read_text(encoding="utf-8"))
    cameras = {c: camera_of(entries[f"cam{c}"]) for c in CAMERAS}
    ball, ball_from = {}, {}
    common: dict[int, dict[int, tuple[float, float]]] = {c: {} for c in CAMERAS}
    with (root / "ISSIA-3D.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            f = int(float(row["frame"]))
            for c in CAMERAS:
                if row[f"x_cam{c}"]:
                    common[c][f] = (float(row[f"x_cam{c}"]), float(row[f"y_cam{c}"]))
            crossed = tuple(ast.literal_eval(row["cam_list"]))
            if row["ball_3D"] and all(set(crossed) & set(side) for side in SIDES):
                ball[f] = _world(ast.literal_eval(row["ball_3D"]))[0]
                ball_from[f] = crossed
    people = {}
    for c in CAMERAS:
        path = next(p for p in (root / "annotation").glob("*.xgtf") if re.search(rf"ID-{c}\b", p.name))
        points, boxes = _labels(path)
        ahead = _offset(points, common[c]) - PEOPLE_LATE[c]
        people[c] = {f - ahead: {k: _turned(b) if c in MIRRORED else b for k, b in at.items()} for f, at in boxes.items()}
    return Issia(root, cameras, ball, ball_from, common, people)


def cross(cameras: list[Camera], pixels: np.ndarray) -> tuple[np.ndarray, float]:
    """The point nearest the rays through one pixel in each camera, and the
    rays' RMS distance from it (m)."""
    a, b, rays = np.zeros((3, 3)), np.zeros(3), []
    for camera, pixel in zip(cameras, pixels):
        d = camera.rays(np.asarray(pixel, np.float64)[None])[0]
        flat = np.eye(3) - np.outer(d, d)
        a += flat
        b += flat @ camera.centre
        rays.append((camera.centre, flat))
    p = np.linalg.solve(a, b)
    return p, float(np.sqrt(np.mean([np.sum((flat @ (p - c)) ** 2) for c, flat in rays])))
