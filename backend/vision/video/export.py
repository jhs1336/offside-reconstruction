"""Export the frames around a timestamp as image files plus a timing manifest.

File names carry the offset from the centre frame and the frame's PTS, and
``manifest.json`` records each frame's exact PTS, time base and resize
scale. The images alone never imply timing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .frame_index import TimeLike, to_fraction
from .frames import FrameReader
from .images import ImageFormat, resize_image, save_image

MANIFEST_NAME = "manifest.json"
_SUFFIX = {"png": ".png", "jpeg": ".jpg"}


@dataclass(frozen=True)
class ExportedFrame:
    path: Path
    pts: int
    time_s: float
    #: Frames from the centre frame: negative before, 0 centre, positive after.
    offset: int
    width: int
    height: int
    scale_x: float
    scale_y: float


def export_sequence(
    reader: FrameReader,
    seconds: TimeLike,
    *,
    before: int,
    after: int,
    output_dir: str | Path,
    fmt: ImageFormat = "png",
    max_width: int | None = None,
    max_height: int | None = None,
    quality: int = 90,
) -> list[ExportedFrame]:
    """Save the frame on screen at ``seconds`` and its neighbours.

    Refuses to write into a folder that already contains files.
    """
    if fmt not in _SUFFIX:
        raise ValueError(f"Unsupported image format: {fmt!r}")
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    centre = reader.index.frame_at_time(seconds)
    centre_position = reader.index.position_of(centre)

    exported: list[ExportedFrame] = []
    for frame in reader.sequence(centre, before, after):
        resized = resize_image(frame.image, max_width, max_height)
        offset = frame.position - centre_position
        path = out / f"frame_{offset:+04d}_pts{frame.pts}{_SUFFIX[fmt]}"
        save_image(resized.image, path, quality=quality)
        exported.append(
            ExportedFrame(
                path=path,
                pts=frame.pts,
                time_s=frame.time_s,
                offset=offset,
                width=resized.width,
                height=resized.height,
                scale_x=resized.scale_x,
                scale_y=resized.scale_y,
            )
        )

    tb = reader.index.time_base
    manifest = {
        "schema_version": 1,
        "source_path": reader.probe.source.path,
        "video_stream_index": reader.probe.video.index,
        "time_base": {"numerator": tb.numerator, "denominator": tb.denominator},
        "requested_time_s": str(to_fraction(seconds)),
        "centre_pts": centre,
        "frames": [
            {
                "file": f.path.name,
                "pts": f.pts,
                "time_s": f.time_s,
                "offset": f.offset,
                "width": f.width,
                "height": f.height,
                "scale_x": f.scale_x,
                "scale_y": f.scale_y,
            }
            for f in exported
        ],
    }
    with (out / MANIFEST_NAME).open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return exported
