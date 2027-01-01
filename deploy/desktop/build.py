"""Makes the desktop app's installer, in ``deploy/desktop/build/``.

    uv run --no-sync python deploy/desktop/build.py --version 1.0

What goes in: the app's own code, the built interface, a Python signed by its
makers, Microsoft's C++ files that a new Windows does not have, and
``downloads.json``, which says what each kind of computer gets at the first
start. The packages in it are those of ``uv.lock``, and the models those of
``models.json``.

It runs on Windows, with uv, pnpm and Visual Studio's C++ tools there (as on
GitHub's computers, .github/workflows/release.yml). It gets Python and Inno
Setup itself, once, and checks that they are what they were.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]

from backend.app_name import ID, NAME  # noqa: E402
from set_up import CONTENTS, KINDS, ROOM, UNPACKED  # noqa: E402

BUILD, STAGE, TOOLS = HERE / "build", HERE / "build" / "app", HERE / "build" / "tools"
#: The last 3.11 that its makers built and signed for Windows, and the one the app is tested with.
PYTHON = "3.11.9"
#: What is fetched to build with: address and checksum.
PYTHON_PACKAGE = (f"https://api.nuget.org/v3-flatcontainer/python/{PYTHON}/python.{PYTHON}.nupkg",
                  "9283876d58c017e0e846f95b490da3bca0fc0a6ee1134b2870677cfb7eec3c67")
INNO_SETUP = ("https://github.com/jrsoftware/issrc/releases/download/is-6_7_4/innosetup-6.7.4.exe",
              "a549929319f9120716677c685535ca4671e4b937b5fdc87e2585f32d8eb30e8c")
#: The repository's own code that the app runs (git says which files), and its licences.
CODE = ("backend", "third_party/__init__.py", "third_party/sam_3d_body", "app-name.json", "LICENSE", "THIRD_PARTY.md")
LAUNCHER = ("launch.py", "waiting.py", "set_up.py", "check.py", "page.html")
#: Of Python: what only those need who build things with it.
NOT_OF_PYTHON = ("include", "libs", "Tools")
#: Microsoft's own copies, which may be passed on with an app.
CPP_FILES = ("Program Files/Microsoft Visual Studio/*/*", "Program Files (x86)/Microsoft Visual Studio/*/*")
#: The computer the packages are chosen for.
WINDOWS = {"python_full_version": PYTHON, "python_version": "3.11", "implementation_version": PYTHON, "sys_platform": "win32",
           "platform_system": "Windows", "platform_machine": "AMD64", "os_name": "nt", "implementation_name": "cpython",
           "platform_python_implementation": "CPython", "platform_release": "", "platform_version": ""}


def run(*args: str | Path, **more) -> subprocess.CompletedProcess:
    print(">", *args, flush=True)
    return subprocess.run([str(a) for a in args], check=True, **more)


def fetched(address: str, sha256: str) -> Path:
    """A file from the web, that is exactly the one it was."""
    target = TOOLS / address.rsplit("/", 1)[1]
    if not target.is_file():
        TOOLS.mkdir(parents=True, exist_ok=True)
        print(">", address, flush=True)
        with urllib.request.urlopen(address, timeout=60) as answer, target.open("wb") as out:
            shutil.copyfileobj(answer, out)
    if (found := hashlib.sha256(target.read_bytes()).hexdigest()) != sha256:
        target.unlink()
        raise SystemExit(f"{address} is not the file it was: its checksum is {found}.")
    return target


# --- what is downloaded at the first start --------------------------------------------


def chosen_wheel(package: dict) -> dict:
    """The file of a package that fits Windows and the app's Python best."""
    from packaging.tags import compatible_tags, cpython_tags
    from packaging.utils import parse_wheel_filename

    tags = [*cpython_tags((3, 11), platforms=["win_amd64"]), *compatible_tags((3, 11), "cp311", ["win_amd64"])]
    rank = {tag: n for n, tag in enumerate(tags)}
    fits = [(min(rank[t] for t in found & rank.keys()), name, wheel) for wheel in package.get("wheels", ())
            if (found := parse_wheel_filename(name := unquote(urlsplit(wheel["url"]).path.rsplit("/", 1)[1]))[3]) & rank.keys()]
    if not fits:  # it would have to be built on the user's computer
        raise SystemExit(f"{package['name']} {package['version']} has no wheel for Windows and Python {PYTHON}.")
    _, name, wheel = min(fits, key=lambda fit: fit[:2])
    return {"name": package["name"], "file": name, "url": wheel["url"], "sha256": wheel["hashes"]["sha256"], "size": wheel.get("size")}


def packages_for(kind: str) -> list[dict]:
    from packaging.markers import Marker

    lock = BUILD / f"pylock.{kind}.toml"
    run("uv", "export", "--frozen", "--no-dev", "--no-emit-project", "--extra", kind, "--extra", "body3d", "--format", "pylock.toml",
        "--output-file", lock, cwd=ROOT, stdout=subprocess.DEVNULL)
    said = tomllib.loads(lock.read_text(encoding="utf-8"))["packages"]
    chosen = [chosen_wheel(p) for p in said if "marker" not in p or Marker(p["marker"]).evaluate(WINDOWS)]
    for one in chosen:
        if one["size"] is None:  # PyTorch's list does not say
            with urllib.request.urlopen(urllib.request.Request(one["url"], method="HEAD"), timeout=30) as answer:
                one["size"] = int(answer.headers["Content-Length"])
    return chosen


def models(at: str | None) -> list[dict]:
    """``at``: where they are online, if not where ``models.json`` says."""
    said = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
    at = at or said["at"]
    if at is None:
        raise SystemExit("Nobody has put the models online yet: models.json has no address. README.md says how, and how to "
                         "try the installer without (--models-at).")
    return [{**f, "url": f"{at.rstrip('/')}/{f['file']}"} for f in said["files"]]


# --- what is in the installer ---------------------------------------------------------


def put_python(to: Path) -> None:
    with zipfile.ZipFile(fetched(*PYTHON_PACKAGE)) as package:
        for name in package.namelist():
            inside = name.removeprefix("tools/")
            if name.startswith("tools/") and not name.endswith("/") and inside.split("/")[0] not in NOT_OF_PYTHON:
                target = to / inside
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(package.read(name))
    # With this file it uses its own packages and no others: not those of another Python on the computer.
    (to / "python311._pth").write_text("Lib\nDLLs\nimport site\n", encoding="utf-8")
    drive = Path(os.environ.get("SystemDrive", "C:") + "/")
    found = [p for start in CPP_FILES for p in drive.glob(f"{start}/VC/Redist/MSVC/*/x64/Microsoft.VC*.CRT")]
    if not found:
        raise SystemExit("Visual Studio's C++ files were not found. Install \"C++ build tools\" with its installer.")
    newest = max(found, key=lambda p: [int(n) for n in p.parents[1].name.split(".") if n.isdigit()])
    for file in newest.glob("*.dll"):
        shutil.copy2(file, to / file.name)
    print(f"  C++ files {newest.parents[1].name}")


def put_code(to: Path) -> None:
    listed = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *CODE], cwd=ROOT,
                            check=True, capture_output=True).stdout.decode().split("\0")
    for name in filter(None, listed):
        if (ROOT / name).is_file():
            (to / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, to / name)
    for name in LAUNCHER:
        (to / "deploy" / "desktop").mkdir(parents=True, exist_ok=True)
        shutil.copy2(HERE / name, to / "deploy" / "desktop" / name)
    shutil.copytree(HERE / "dist", to / "deploy" / "desktop" / "dist")


def make_icon(path: Path) -> None:
    """The pitch from above with the offside line: until there is a name, and with it an icon of its own."""
    from PIL import Image, ImageDraw

    size = 1024
    image = Image.new("RGBA", (size, size))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((32, 32, size - 32, size - 32), 200, fill="#1f6b43")
    white, wide = "#eef3ef", 44
    draw.rectangle((560, 250, size - 54, size - 250), outline=white, width=wide)
    draw.rectangle((780, 390, size - 54, size - 390), outline=white, width=wide)
    draw.rectangle((330, 32, 330 + 64, size - 32), fill="#ffb224")
    image.save(path, sizes=[(n, n) for n in (16, 20, 24, 32, 40, 48, 64, 128, 256)])


def inno_setup() -> Path:
    """Inno Setup in a folder of its own: nothing of it is installed on this computer."""
    folder = TOOLS / "inno"
    if not (folder / "ISCC.exe").is_file():
        run(fetched(*INNO_SETUP), "/PORTABLE=1", "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CURRENTUSER", f"/DIR={folder}")
    return folder / "ISCC.exe"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True, help="such as 1.0, as in the tag v1.0")
    parser.add_argument("--models-at", help="to try it: where the files of put_models.py are, if not online yet")
    parser.add_argument("--id", default=ID, help="to try it beside the real one: another name for its folders")
    parser.add_argument("--sign", help="the command that signs a file, with $f where its name goes")
    args = parser.parse_args()
    if not re.fullmatch(r"\d+(\.\d+){1,2}", args.version):
        raise SystemExit("The version is two or three numbers, such as 1.0.")
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    listed = models(args.models_at)
    with ThreadPoolExecutor() as pool:  # none of these waits for another
        interface = pool.submit(run, shutil.which("pnpm") or "pnpm", "build", "--mode", "desktop", cwd=ROOT / "apps" / "web",
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        python = pool.submit(put_python, STAGE / "python")
        contents = {"version": args.version, "packages": dict(zip(KINDS, pool.map(packages_for, KINDS))), "models": listed}
        for part in (interface, python):
            part.result()
    put_code(STAGE)
    if args.id != ID:
        (STAGE / "app-name.json").write_text(json.dumps({"name": f"{NAME} ({args.id})", "id": args.id}), encoding="utf-8")
    (STAGE / CONTENTS).write_text(json.dumps(contents, indent=1), encoding="utf-8")
    make_icon(STAGE / "app.ico")
    name = json.loads((STAGE / "app-name.json").read_text(encoding="utf-8"))["name"]
    size = {kind: sum(p["size"] for p in contents["packages"][kind]) for kind in KINDS}
    needs = int(min(size.values()) * (1 + UNPACKED)) + sum(m["size"] for m in contents["models"]) + ROOM
    run(inno_setup(), "/Qp", f"/DName={name}", f"/DId={args.id}", f"/DVersion={args.version}", f"/DNeeds={needs}", f"/DStage={STAGE}",
        f"/DOut={BUILD}", *([f"/Ssign={args.sign}", "/DSign"] if args.sign else []), HERE / "installer.iss")
    made = BUILD / f"{args.id}-{args.version}-setup.exe"
    print(f"{made}: {made.stat().st_size / 1e6:.0f} MB" + ("" if args.sign else ", not signed"))
    for kind in KINDS:
        print(f"  {KINDS[kind][0]}: {size[kind] / 1e9:.1f} GB of packages")


if __name__ == "__main__":
    main()
