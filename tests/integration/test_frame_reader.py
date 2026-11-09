"""FrameReader and export tests on small H.264 clips generated with FFmpeg.

Ground truth comes from decoding each clip start to finish with PyAV. The
reader must return the identical image for every PTS, whatever order the
frames are requested in.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
from pathlib import Path

import av
import numpy as np
import pytest

from backend.vision.video import probe_video
from backend.vision.video.export import MANIFEST_NAME, export_sequence
from backend.vision.video.frame_cache import FrameCache
from backend.vision.video.frame_index import FrameNotFoundError
from backend.vision.video.frames import FrameReader

FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")

SRC = "testsrc=size=160x120:rate=25"
# Short keyframe interval and B-frames, so seeking and reordering both matter.
H264 = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "12", "-bf", "2"]


def _ffmpeg(*args: str) -> None:
    subprocess.run(
        [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *args], check=True
    )


def _truth(path: Path) -> dict[int, np.ndarray]:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return {f.pts: f.to_ndarray(format="rgb24") for f in container.decode(stream)}


@pytest.fixture(scope="module")
def clips(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("frames")
    paths = {"gop": d / "gop.mp4", "vfr": d / "vfr.mkv", "offset": d / "offset.mkv"}
    _ffmpeg("-f", "lavfi", "-i", SRC, "-frames:v", "60", *H264, str(paths["gop"]))
    _ffmpeg(
        "-f", "lavfi", "-i", SRC, "-frames:v", "10",
        "-vf", "setpts='if(lt(N,5),N*0.04,0.2+(N-5)*0.08)/TB'",
        "-fps_mode", "passthrough", *H264, str(paths["vfr"]),
    )
    _ffmpeg(
        "-f", "lavfi", "-i", SRC, "-frames:v", "10", *H264,
        "-output_ts_offset", "2", str(paths["offset"]),
    )
    return paths


def test_random_access_returns_the_exact_frame(clips: dict[str, Path]) -> None:
    truth = _truth(clips["gop"])
    order = list(truth)
    random.Random(7).shuffle(order)  # includes long backward jumps

    with FrameReader(probe_video(clips["gop"])) as reader:
        assert set(reader.index.pts) == set(truth)
        for pts in order:
            frame = reader.frame(pts)
            assert frame.pts == pts
            assert np.array_equal(frame.image, truth[pts]), f"wrong image for PTS {pts}"


def test_stepping_through_every_frame_matches_decode_order(clips: dict[str, Path]) -> None:
    truth = _truth(clips["gop"])
    with FrameReader(probe_video(clips["gop"])) as reader:
        frame = reader.frame(reader.index.first_pts)
        seen = [frame.pts]
        while (frame := reader.next_frame(frame.pts)) is not None:
            assert np.array_equal(frame.image, truth[frame.pts])
            seen.append(frame.pts)
        assert seen == sorted(truth)


def test_stepping_backwards_from_the_end_matches(clips: dict[str, Path]) -> None:
    truth = _truth(clips["gop"])
    with FrameReader(probe_video(clips["gop"])) as reader:
        frame = reader.frame(reader.index.last_pts)
        seen = [frame.pts]
        while (frame := reader.previous_frame(frame.pts)) is not None:
            assert np.array_equal(frame.image, truth[frame.pts])
            seen.append(frame.pts)
        assert seen == sorted(truth, reverse=True)


def test_variable_frame_rate_uses_real_timestamps(clips: dict[str, Path]) -> None:
    truth = _truth(clips["vfr"])
    with FrameReader(probe_video(clips["vfr"])) as reader:
        frame = reader.frame_at_time(0.3)  # 0.28 s frame is on screen until 0.36 s
        assert frame.time_s == pytest.approx(0.28)
        assert np.array_equal(frame.image, truth[frame.pts])
        assert reader.frame_at_time(0.36).time_s == pytest.approx(0.36)
        # index / fps would say position 9 is at 0.36 s; it is really position 7.
        assert reader.frame_at_time(9 / 25).position == 7


def test_next_and_previous_stop_at_the_ends(clips: dict[str, Path]) -> None:
    with FrameReader(probe_video(clips["vfr"])) as reader:
        first, last = reader.index.first_pts, reader.index.last_pts
        assert reader.previous_frame(first) is None
        assert reader.next_frame(last) is None
        assert reader.previous_frame(reader.next_frame(first).pts).pts == first


def test_nonzero_start_is_kept(clips: dict[str, Path]) -> None:
    with FrameReader(probe_video(clips["offset"])) as reader:
        frame = reader.frame_at_time(0)
        assert frame.position == 0
        assert frame.time_s == pytest.approx(2.0)


def test_sequence_is_clipped_and_ordered(clips: dict[str, Path]) -> None:
    with FrameReader(probe_video(clips["vfr"])) as reader:
        pts = reader.index.pts
        frames = reader.sequence(pts[1], before=3, after=2)
        assert [f.pts for f in frames] == list(pts[0:4])


def test_repeat_requests_come_from_the_cache(clips: dict[str, Path]) -> None:
    cache = FrameCache()
    with FrameReader(probe_video(clips["gop"]), cache=cache) as reader:
        pts = reader.index.pts[30]
        first = reader.frame(pts)
        hits = cache.hits
        again = reader.frame(pts)
        assert cache.hits == hits + 1
        assert again.image is first.image
        assert not again.image.flags.writeable


def test_unknown_pts_is_rejected(clips: dict[str, Path]) -> None:
    with FrameReader(probe_video(clips["gop"])) as reader:
        with pytest.raises(FrameNotFoundError):
            reader.frame(reader.index.last_pts + 1)


def test_export_sequence_writes_images_and_manifest(
    clips: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "export"
    with FrameReader(probe_video(clips["vfr"])) as reader:
        exported = export_sequence(
            reader, 0.3, before=2, after=2, output_dir=out, fmt="png", max_width=80
        )
        assert [f.offset for f in exported] == [-2, -1, 0, 1, 2]
        assert [f.pts for f in exported] == reader.index.window(exported[2].pts, 2, 2)
        assert all(f.path.exists() and (f.width, f.height) == (80, 60) for f in exported)

        manifest = json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))
        assert manifest["centre_pts"] == exported[2].pts
        assert manifest["frames"][2]["time_s"] == pytest.approx(0.28)

        with pytest.raises(FileExistsError):
            export_sequence(reader, 0.3, before=1, after=1, output_dir=out)
