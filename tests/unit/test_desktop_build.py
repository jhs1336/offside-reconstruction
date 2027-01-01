"""What goes into the desktop app's installer, and what never does."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DESKTOP = ROOT / "deploy" / "desktop"
sys.path[:0] = [str(ROOT), str(DESKTOP)]

import build  # noqa: E402
import put_models  # noqa: E402

from deploy import models  # noqa: E402

WHEEL = "https://files.example/{}"


def _wheel(name: str, **more) -> dict:
    return {"url": WHEEL.format(name), "hashes": {"sha256": name}, "size": 1, **more}


def test_the_wheel_for_windows_and_its_python_is_chosen() -> None:
    package = {"name": "x", "version": "1", "wheels": [_wheel(n) for n in (
        "x-1-cp311-cp311-manylinux_2_28_x86_64.whl", "x-1-cp312-cp312-win_amd64.whl", "x-1-cp311-abi3-win_arm64.whl",
        "x-1-py3-none-any.whl", "x-1-cp39-abi3-win_amd64.whl", "x-1-cp311-cp311-win_amd64.whl")]}
    assert build.chosen_wheel(package)["file"] == "x-1-cp311-cp311-win_amd64.whl"
    package["wheels"] = package["wheels"][:4]
    assert build.chosen_wheel(package)["file"] == "x-1-py3-none-any.whl"
    # PyTorch's have a plus in their name, written as %2B, and no size.
    torch = {"name": "torch", "version": "2", "wheels": [{"url": WHEEL.format("torch-2%2Bxpu-cp311-cp311-win_amd64.whl"), "hashes": {"sha256": "a"}}]}
    assert build.chosen_wheel(torch) == {"name": "torch", "file": "torch-2+xpu-cp311-cp311-win_amd64.whl", "sha256": "a", "size": None,
                                         "url": WHEEL.format("torch-2%2Bxpu-cp311-cp311-win_amd64.whl")}


def test_nothing_is_ever_built_on_the_users_computer() -> None:
    with pytest.raises(SystemExit, match="no wheel"):
        build.chosen_wheel({"name": "x", "version": "1", "wheels": [_wheel("x-1-cp312-cp312-win_amd64.whl")]})


def test_the_ball_action_spotter_is_in_neither_release() -> None:
    """T-DEED's licence keeps it out (docs/release-plan.md)."""
    assert not [pattern for _, _, patterns in models.FILES for pattern in patterns if "spotter" in pattern or "tdeed" in pattern]
    assert not [path for path in build.CODE if "third_party" in path and path not in ("third_party/__init__.py", "third_party/sam_3d_body")]
    listed = json.loads((DESKTOP / "models.json").read_text(encoding="utf-8"))["files"]
    assert not [path for f in listed for path in f["paths"] if "spotter" in path or "tdeed" in path]


def test_without_an_address_for_the_models_there_is_no_installer(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "models.json").write_text(json.dumps({"at": None, "files": [{"file": "a.pt", "paths": ["a.pt"], "size": 1, "sha256": "0"}]}), encoding="utf-8")
    monkeypatch.setattr(build, "HERE", tmp_path)
    with pytest.raises(SystemExit, match="online"):
        build.models(None)
    assert build.models("https://x.example/models-1/")[0]["url"] == "https://x.example/models-1/a.pt"


def test_no_path_is_too_long_for_windows() -> None:
    """260 letters are the most, with a long name for the user and for the app."""
    before = "C:/Users/" + "x" * 20 + "/AppData/Local/Programs/" + "x" * 30 + "/models/"
    listed = json.loads((DESKTOP / "models.json").read_text(encoding="utf-8"))["files"]
    assert max(len(before + path) for f in listed for path in f["paths"]) < 260


def test_the_pose_models_files_are_found_without_their_long_folder(tmp_path: Path) -> None:
    name = "pose/rtmpose-l_simcc-x"
    files = {f"{name}/2023/onnx/{name[5:]}/{file}": tmp_path / file for file in ("end2end.onnx", "pipeline.json", "deploy.json")}
    assert set(put_models.shorter({**files, "ball/ball-heatmap.pt": tmp_path / "b"})) == {f"{name}/end2end.onnx", f"{name}/pipeline.json", "ball/ball-heatmap.pt"}


def test_the_files_to_put_online_are_what_the_list_says(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(put_models, "SMALL", 10)
    for name, size in (("large.pt", 50), ("a.json", 3), ("b.json", 4)):
        (tmp_path / name).write_bytes(bytes(size))
    files = {"ball/large.pt": tmp_path / "large.pt", "x/b.json": tmp_path / "b.json", "x/a.json": tmp_path / "a.json"}
    once = put_models.put(tmp_path / "out", files)
    assert [(f["file"], f["paths"], f.get("unpack")) for f in once] == [("small-files.zip", ["x/a.json", "x/b.json"], True), ("ball-large.pt", ["ball/large.pt"], None)]
    assert put_models.put(tmp_path / "again", files) == once  # the same files, the same checksums
    monkeypatch.setattr(put_models, "LARGEST", 40)
    with pytest.raises(SystemExit, match="too large"):
        put_models.put(tmp_path / "third", files)


def test_everything_the_launcher_needs_is_put_in() -> None:
    """Each of its own files that one of them imports or names."""
    there = {p.name for p in DESKTOP.glob("*.py")} | {"page.html"}
    used = {f"{m}.py" for name in build.LAUNCHER if name.endswith(".py")
            for m in re.findall(r"^(?:from|import) (\w+)", (DESKTOP / name).read_text(encoding="utf-8"), re.MULTILINE)} & there
    named = {n for name in build.LAUNCHER if name.endswith(".py")
             for n in re.findall(r'with_name\("([^"]+)"\)', (DESKTOP / name).read_text(encoding="utf-8"))} & there
    assert used | named | {"launch.py"} == set(build.LAUNCHER)


def test_removing_the_app_never_deletes_a_whole_folder_of_the_users() -> None:
    script = (DESKTOP / "installer.iss").read_text(encoding="utf-8")
    deleted = re.findall(r'^Type: filesandordirs; Name: "([^"]+)"', script, re.MULTILINE)
    assert deleted and all(re.fullmatch(r"\{app\}\\\w+", name) for name in deleted)
    assert "{localappdata}" not in script.split("[UninstallDelete]")[1]
