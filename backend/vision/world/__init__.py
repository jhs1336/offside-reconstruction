"""The shared world frame: the coordinate frames and the conversions
between them (``frames``), similarity transforms (``transform``), and the
incident's objects put in the world (``models``; built by ``scene``):
people (``people``), the ball (``ball``), the goals (``goals``) and the
recording camera (``camera``).

``scene`` is not imported here: it depends on ``ground_positions``, which
uses ``frames``. Import it as ``backend.vision.world.scene``.
"""

from .frames import (
    COORDINATE_FRAMES,
    MHR_TO_CAMERA,
    UP,
    CoordinateFrame,
    camera_rotation_to_world,
    camera_to_world,
    camera_vectors_to_world,
    facing_deg,
    facing_vector,
    height_above_pitch,
    image_rays,
    image_to_pitch,
    image_to_world_at_height,
    image_to_world_over,
    pitch_to_world,
    world_rotation_to_camera,
    world_to_camera,
    world_to_image,
    world_to_pitch,
)
from .models import (
    ALIGN_MODES,
    AlignMode,
    Correction,
    RootAlignment,
    WorldAxes,
    WorldBody,
    WorldCamera,
    WorldObject,
    WorldScene,
    WorldTransform,
)
from .transform import Similarity

__all__ = [
    "ALIGN_MODES", "COORDINATE_FRAMES", "MHR_TO_CAMERA", "UP", "AlignMode", "CoordinateFrame", "Correction",
    "RootAlignment", "Similarity", "WorldAxes", "WorldBody", "WorldCamera", "WorldObject", "WorldScene",
    "WorldTransform", "camera_rotation_to_world", "camera_to_world", "camera_vectors_to_world", "facing_deg",
    "facing_vector", "height_above_pitch", "image_rays", "image_to_pitch", "image_to_world_at_height",
    "image_to_world_over", "pitch_to_world", "world_rotation_to_camera", "world_to_camera", "world_to_image",
    "world_to_pitch",
]
