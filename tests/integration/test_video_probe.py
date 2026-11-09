"""Probe and normalization tests on small videos generated with FFmpeg.

Each clip is built so its true frame timestamps are known in advance.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from backend.vision.video import (
    NormalizationError,
    VideoProbeError,
    assess_normalization,
    normalize_video,
    probe_video,
)
from backend.vision.video.__main__ import main

FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")

TESTSRC = "testsrc=size=160x120:rate=25"
SINE = "sine=frequency=440:sample_rate=48000"
H264 = ["-c:v", "libx264", "-pix_fmt", "yuv420p"]


def _ffmpeg(*args: str) -> None:
    subprocess.run(
        [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *args],
        check=True,
    )


def _frame_times(probe) -> list[float]:
    tb = probe.frame_timing.time_base.to_fraction()
    return [float(p * tb) for p in probe.frame_timing.pts]


@pytest.fixture(scope="module")
def clips(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("clips")
    paths = {
        "cfr": d / "cfr.mp4",
        "offset": d / "offset.mkv",
        "vfr": d / "vfr.mkv",
        "audio": d / "audio.mp4",
        "ts": d / "clip.ts",
        "audio_only": d / "audio_only.m4a",
    }
    _ffmpeg("-f", "lavfi", "-i", TESTSRC, "-frames:v", "10", *H264, str(paths["cfr"]))
    _ffmpeg(
        "-f", "lavfi", "-i", TESTSRC, "-frames:v", "10", *H264,
        "-output_ts_offset", "2", str(paths["offset"]),
    )
    # 5 frames 40 ms apart, then 5 frames 80 ms apart.
    _ffmpeg(
        "-f", "lavfi", "-i", TESTSRC, "-frames:v", "10",
        "-vf", "setpts='if(lt(N,5),N*0.04,0.2+(N-5)*0.08)/TB'",
        "-fps_mode", "passthrough", *H264, str(paths["vfr"]),
    )
    for key in ("audio", "ts"):
        _ffmpeg(
            "-f", "lavfi", "-i", TESTSRC, "-f", "lavfi", "-i", SINE, "-t", "1",
            *H264, "-c:a", "aac", "-ac", "1", str(paths[key]),
        )
    _ffmpeg("-f", "lavfi", "-i", SINE, "-t", "0.5", "-c:a", "aac", str(paths["audio_only"]))
    return paths


def test_constant_rate_clip_metadata(clips: dict[str, Path]) -> None:
    probe = probe_video(clips["cfr"])

    assert probe.video.codec_name == "h264"
    assert probe.video.pixel_format == "yuv420p"
    assert (probe.video.width, probe.video.height) == (160, 120)
    assert probe.audio == []
    assert probe.frame_timing.frame_count == 10
    assert probe.frame_timing.measured_frame_rate == pytest.approx(25.0)
    assert not probe.frame_timing.is_variable_frame_rate
    assert float(probe.video.average_frame_rate) == pytest.approx(25.0)
    assert _frame_times(probe) == pytest.approx([i * 0.04 for i in range(10)])
    assert probe.frame_timing.presented_duration_s == pytest.approx(0.4)


def test_nonzero_start_timestamp_is_preserved(clips: dict[str, Path]) -> None:
    probe = probe_video(clips["offset"])

    times = _frame_times(probe)
    assert times == pytest.approx([2.0 + i * 0.04 for i in range(10)])
    assert any("not 0" in w for w in probe.warnings)


def test_variable_frame_rate_timestamps_come_from_pts(clips: dict[str, Path]) -> None:
    probe = probe_video(clips["vfr"])
    timing = probe.frame_timing

    expected = [0.0, 0.04, 0.08, 0.12, 0.16, 0.2, 0.28, 0.36, 0.44, 0.52]
    assert _frame_times(probe) == pytest.approx(expected)
    assert timing.is_variable_frame_rate
    assert timing.min_frame_interval_s == pytest.approx(0.04)
    assert timing.max_frame_interval_s == pytest.approx(0.08)
    # index / 25 fps would put frame 9 at 0.36 s; its real time is 0.52 s.
    assert _frame_times(probe)[9] != pytest.approx(9 / 25)
    assert any("Variable frame rate" in w for w in probe.warnings)


def test_audio_stream_is_reported(clips: dict[str, Path]) -> None:
    probe = probe_video(clips["audio"])

    assert len(probe.audio) == 1
    audio = probe.audio[0]
    assert audio.codec_name == "aac"
    assert audio.sample_rate == 48000
    assert audio.channels == 1
    assert audio.channel_layout == "mono"
    assert audio.duration_s == pytest.approx(1.0, abs=0.05)


def test_seekable_container_needs_no_normalization(clips: dict[str, Path]) -> None:
    assessment = assess_normalization(probe_video(clips["cfr"]))
    assert assessment.action == "none"


def test_transport_stream_is_remuxed_with_identical_timestamps(
    clips: dict[str, Path], tmp_path: Path
) -> None:
    source = probe_video(clips["ts"])
    assessment = assess_normalization(source)
    assert assessment.action == "remux"
    assert assessment.target_extension == ".mp4"

    result = normalize_video(source, tmp_path / "clip.mp4")

    out = result.output_probe
    assert out.container.format_name.startswith("mov,mp4")
    assert out.frame_timing.frame_count == source.frame_timing.frame_count
    assert len(out.audio) == 1
    assert "copy" in result.ffmpeg_command
    assert Path(result.output_path).exists()
    # normalize_video already checks every frame; this makes the bound explicit.
    tolerance = max(
        float(source.frame_timing.time_base), float(out.frame_timing.time_base)
    )
    assert result.max_timestamp_difference_s <= tolerance


def test_normalize_never_overwrites(clips: dict[str, Path], tmp_path: Path) -> None:
    source = probe_video(clips["ts"])
    target = tmp_path / "exists.mp4"
    target.write_bytes(b"keep me")

    with pytest.raises(NormalizationError, match="already exists"):
        normalize_video(source, target)
    assert target.read_bytes() == b"keep me"


def test_normalize_refuses_files_that_need_nothing(
    clips: dict[str, Path], tmp_path: Path
) -> None:
    with pytest.raises(NormalizationError, match="No normalization needed"):
        normalize_video(probe_video(clips["cfr"]), tmp_path / "out.mp4")


def test_cli_normalize_succeeds_without_writing_when_nothing_is_needed(
    clips: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "out.mp4"

    exit_code = main(["normalize", str(clips["cfr"]), str(output)])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert not output.exists()
    assert "No normalization needed" in captured.out
    assert "Use the original file" in captured.out
    assert captured.err == ""


def test_cli_export_writes_frames_and_refuses_a_full_folder(
    clips: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "export"
    args = ["export", str(clips["vfr"]), "0.3", str(out), "--before", "1", "--after", "1"]

    assert main(args) == 0
    assert len(list(out.glob("*.png"))) == 3
    assert "PTS" in capsys.readouterr().out

    assert main(args) == 1
    assert "not empty" in capsys.readouterr().err


def test_cli_normalize_remuxes_a_transport_stream(
    clips: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "clip.mp4"

    exit_code = main(["normalize", str(clips["ts"]), str(output)])

    assert exit_code == 0
    assert output.exists()
    assert "Wrote" in capsys.readouterr().out


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(VideoProbeError, match="Not a file"):
        probe_video(tmp_path / "missing.mp4")


def test_non_video_file_is_rejected(tmp_path: Path) -> None:
    text = tmp_path / "notes.mp4"
    text.write_text("not a video")
    with pytest.raises(VideoProbeError):
        probe_video(text)


def test_audio_only_file_is_rejected(clips: dict[str, Path]) -> None:
    with pytest.raises(VideoProbeError, match="no video stream"):
        probe_video(clips["audio_only"])
