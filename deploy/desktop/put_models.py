"""Gets the models ready to be downloaded by the desktop app.

    uv run --no-sync python deploy/desktop/put_models.py D:/models-1

Makes that folder with the files to put online, and ``models.json`` beside this
script, which says which files there are, with their checksums. The installer
is built with it. Which models are released is in ``deploy/models.py``.

The large ones stay files of their own. The small ones, nearly 200, are one
zip. Every file is below 2 GiB, the most that a file of a GitHub release can be.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from deploy.models import found  # noqa: E402

LIST = HERE / "models.json"
SMALL = 2_000_000
LARGEST = 2 << 30
SMALL_ONES = "small-files.zip"


def shorter(files: dict[str, Path]) -> dict[str, Path]:
    """RTMPose comes with its long name twice in its path. With the folder of
    the app in front, that is more than the 260 letters Windows allows. The app
    finds the two files it reads wherever they are in the model's folder."""
    out = {}
    for name, path in files.items():
        if match := re.fullmatch(r"(pose/rtmpose-[^/]+)/.+/([^/]+)", name):
            if match[2] in ("end2end.onnx", "pipeline.json"):
                out[f"{match[1]}/{match[2]}"] = path
        else:
            out[name] = path
    return out


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def put(folder: Path, files: dict[str, Path]) -> list[dict]:
    """The files of ``folder``, and what the installer has to know of each."""
    folder.mkdir(parents=True, exist_ok=True)
    listed = []
    small = {name: path for name, path in files.items() if path.stat().st_size < SMALL}
    with zipfile.ZipFile(folder / SMALL_ONES, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(small):  # the same files always make the same zip
            archive.writestr(zipfile.ZipInfo(name), small[name].read_bytes(), zipfile.ZIP_DEFLATED)
    listed.append({"file": SMALL_ONES, "paths": sorted(small), "unpack": True})
    for name in sorted(set(files) - set(small)):
        file = re.sub(r"[^A-Za-z0-9._-]", "-", name.replace("/", "-").removeprefix("huggingface-hub-"))
        target = folder / file
        target.unlink(missing_ok=True)
        try:
            os.link(files[name].resolve(), target)
        except OSError:  # on another drive
            shutil.copyfile(files[name], target)
        listed.append({"file": file, "paths": [name]})
    for one in listed:
        path = folder / one["file"]
        one |= {"size": path.stat().st_size, "sha256": _sha256(path)}
        if one["size"] >= LARGEST:
            raise SystemExit(f"{one['file']} is too large for a GitHub release ({one['size'] / 1e9:.2f} GB).")
    return listed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="where to put the files")
    args = parser.parse_args()
    listed = put(args.folder, shorter(found()))
    at = json.loads(LIST.read_text(encoding="utf-8"))["at"] if LIST.is_file() else None
    before = json.loads(LIST.read_text(encoding="utf-8"))["files"] if LIST.is_file() else None
    # Other files are not at the old address.
    LIST.write_text(json.dumps({"at": at if listed == before else None, "files": listed}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(listed)} files, {sum(f['size'] for f in listed) / 1e9:.2f} GB, in {args.folder}")
    if listed != before or at is None:
        print("Once they may be shared (docs/release-plan.md), put them online and write their address in models.json, under \"at\". README.md says how.")


if __name__ == "__main__":
    main()
