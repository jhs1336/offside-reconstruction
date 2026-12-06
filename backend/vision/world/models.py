"""The incident's objects in the shared world frame (``frames``), and how
each one got there.

Every object goes through the same six steps, and its record keeps each:

1. ``image``: where it was seen in the frame (pixels, lens included);
2. ``source_frame``: the coordinate frame its estimate is in (``frames``);
3. ``to_world``: the transform from that frame into the world, when the
   object's points are in another frame (a body mesh), and ``method``: how
   its position was found;
4. ``alignment``: its root (a person's feet, the ball's centre) against its
   estimated pitch position, and what was done about the difference;
5. ``corrections``: the scale, height and orientation checks, applied or
   only reported;
6. ``position_m`` / ``pitch_m`` / ``height_m``: the final world
   coordinates of its root, with its heading.

Coordinates: world metres (``x`` along the length from the left goal line,
``y`` up, ``z`` across from the top touchline); a pitch point ``(x, z)`` is
world ``(x, 0, z)``; frame pixels ``(u, v)`` from the top-left corner.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from ..calibration.models import PitchDimensions

SCHEMA_VERSION = 1

Point2 = tuple[float, float]
Vector3 = tuple[float, float, float]
Matrix3 = tuple[Vector3, Vector3, Vector3]
CoordinateFrame = Literal["image", "undistorted", "camera", "body_model", "world", "pitch"]
#: ``image``: keep each reconstruction where its own fit to the frame put
#: it (the feet's offset from the ground position is reported);
#: ``ground``: move each body sideways so its feet stand on the person's
#: ground position (the selection's, the user's click included).
AlignMode = Literal["image", "ground"]
ALIGN_MODES: tuple[AlignMode, ...] = ("image", "ground")
BodyApproach = Literal["appearance", "geometric", "hybrid"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class WorldTransform(_Model):
    """A similarity: ``world = scale * rotation @ p + translation``."""

    scale: float
    #: Source axes to world axes.
    rotation: Matrix3
    translation: Vector3


class WorldAxes(_Model):
    """What the world frame is, said in the record itself."""

    units: Literal["metres"] = "metres"
    x: str = "along the pitch length, from the left goal line (0) to the right one"
    y: str = "up, from the pitch surface (0)"
    z: str = "across the pitch width, from the top (far) touchline (0) to the bottom one"
    pitch_point: str = "a pitch point (x, z) is the world point (x, 0, z)"
    camera_axes: str = "OpenCV: x right, y down, z forward; a world point P is at R (P - C)"


class WorldCamera(_Model):
    """The calibration's camera in the world."""

    position_m: Vector3
    #: ``R``: world axes to camera axes.
    rotation_world_to_camera: Matrix3
    #: The camera's own axes in world directions.
    forward: Vector3
    up: Vector3
    right: Vector3
    #: Where the optical axis meets the pitch (``None``: above the horizon).
    target_m: Vector3 | None
    focal_px: float
    image_width: int
    image_height: int
    lens_k: float
    #: Horizontal and vertical field of view.
    fov_deg: tuple[float, float]


class RootAlignment(_Model):
    """Step 4: the object's root against its estimated pitch position."""

    #: ``feet``: a body's feet (ankles, heels, toes: their horizontal
    #: centre at the body's lowest point); ``ground_contact``: where the
    #: person meets the pitch (``ground_positions`` or a click); ``centre``:
    #: the ball's centre.
    root: Literal["feet", "ground_contact", "centre"]
    #: The root before alignment.
    before_m: Vector3
    #: The pitch position it is compared with.
    target_pitch_m: Point2 | None
    #: Horizontal distance from the root to the target, before alignment.
    offset_m: float | None
    #: ``exact``: the root is the pitch position by construction; ``kept``:
    #: the reconstruction's own placement kept; ``moved``: translated onto
    #: the target (``applied_m``).
    mode: Literal["exact", "kept", "moved"]
    applied_m: Vector3 = (0.0, 0.0, 0.0)


class Correction(_Model):
    """Step 5: a check of the object's scale, height or orientation."""

    kind: Literal["scale", "height", "orientation"]
    #: The change was made (``False``: only reported).
    applied: bool
    detail: str


class WorldBody(_Model):
    """A person's reconstructed body (``bodies_{approach}.json``)."""

    approach: BodyApproach
    #: The mesh's name in the approach's glTF file. Its vertices are
    #: stored in world metres already (``to_world`` applied); the scene
    #: adds ``scene_offset_m``.
    mesh: str
    #: The frame the body was estimated in, and the similarity that took it
    #: to the stored mesh: approach A's camera-frame mesh scaled along the
    #: rays (and moved, ``anchored``); approach C's posed body model; B is
    #: fitted in the world (identity). ``None``: not recorded (an older record).
    source_frame: CoordinateFrame
    to_world: WorldTransform | None
    #: Steps 4-5's translation of the stored mesh (zero: none).
    scene_offset_m: Vector3 = (0.0, 0.0, 0.0)
    stature_m: float
    #: The body's size against the body model's own (A and C).
    scale: float | None = None
    #: Quality score of the reconstruction (0-1), when summarised.
    quality: float | None = None


class WorldObject(_Model):
    #: The selection's key: detection ID, ``man_###``, or ``ball``.
    key: str
    kind: Literal["person", "ball"]
    class_name: str | None = None
    team: int | None = None
    # 1. image
    image: Point2 | None
    # 2. source frame
    source_frame: CoordinateFrame
    # 3. into the world
    #: How the position was found: a ``ground_positions`` method (``feet``,
    #: ``mask``, ``hips``, ``box``), ``clicked``, ``ray_at_height`` (the
    #: ball's ray at its height), or ``body`` (the reconstruction).
    method: str
    to_world: WorldTransform | None = None
    # 4. root alignment
    alignment: RootAlignment
    # 5. corrections
    corrections: list[Correction] = []
    # 6. final world coordinates of the root
    position_m: Vector3
    pitch_m: Point2
    height_m: float
    #: Heading on the pitch (0° towards +x, 90° towards +z), when known.
    facing_deg: float | None = None
    #: One-sigma horizontal uncertainty (m), when known.
    uncertainty_m: float | None = None
    body: WorldBody | None = None
    notes: list[str] = []


class WorldScene(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    axes: WorldAxes = WorldAxes()
    dimensions: PitchDimensions
    #: ``camera``: positions through the full camera; ``homography``: the
    #: calibration has only its ground homography (heights approximate, no
    #: bodies).
    projection: Literal["camera", "homography"]
    camera: WorldCamera | None = None
    align: AlignMode = "image"
    #: The bodies used, when any.
    approach: BodyApproach | None = None
    objects: list[WorldObject]
    warnings: list[str] = []

    def object(self, key: str) -> WorldObject | None:
        return next((o for o in self.objects if o.key == key), None)
