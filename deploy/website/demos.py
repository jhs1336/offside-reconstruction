"""Makes the website's demos: finished incidents that open without a backend.

    uv run --no-sync python deploy/website/demos.py a.offside.zip b.offside.zip

Each file is a project as the app exports it (without its video). It is
opened in a backend of its own, which is asked everything the interface asks
when such an incident is gone through, and the answers are written into
``deploy/website/demos/``. ``pnpm build --mode website`` puts them beside the
interface, which finds them in ``index.json`` (apps/web/src/site/demos.ts).

Say ``--may-be-shown`` when the footage may be made public: without it they
can be tried on this PC, but the website is not put online with them.

They go by the project's name (without one, by the time in the video), and are
described by the incident's note. The
folder is not in git.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import parse_qsl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / "demos"
#: Cloudflare takes no file larger than this.
LARGEST = 25 << 20
#: The Offside step (apps/web/src/app/incident/steps.ts).
LAST_STEP = 5
#: As in apps/web/src/site/same-question.ts: these only avoid an old picture.
NO_MATTER = {"v", "t"}
KINDS = {"application/json": "json", "model/gltf-binary": "glb", "image/png": "png", "image/jpeg": "jpg"}


def same_question(url: str) -> str:
    path, _, query = url.partition("?")
    parts = sorted((k, v) for k, v in parse_qsl(query, keep_blank_values=True) if k not in NO_MATTER)
    return path + ("?" + "&".join(f"{k}={v}" for k, v in parts) if parts else "")


def questions(incident: str, video: str) -> list[str]:
    """What the interface asks of a finished incident, but for what depends on the answers."""
    of = f"/api/incidents/{incident}"
    return [
        of, *(f"{of}/{part}" for part in (
            "frame", "thumbnail?size=480", "calibration", "detection", "selection", "teams", "workspace", "pipeline",
            "quality", "verdict", "offside/history", "scene?approach=auto", "camera-track", "player-tracks",
            "player-tracks/ground-positions", "ball-track", "line-colours")),
        *(f"{of}/bodies?approach={approach}" for approach in ("hybrid", "appearance", "geometric")),
        f"/api/jobs?limit=30&incident_id={incident}", "/api/projects", "/api/detection", "/api/calibration/automatic",
        "/api/calibration/template", f"/api/videos/{video}/field-settings", f"/api/videos/{video}/pass-scans",
    ]


def smaller(png: bytes) -> bytes:
    """The frame as a JPEG: a sixth of its size, and it is only looked at."""
    from PIL import Image

    out = io.BytesIO()
    Image.open(io.BytesIO(png)).convert("RGB").save(out, "JPEG", quality=92, optimize=True)
    return out.getvalue()


def record(project_file: Path, out: Path, may_be_shown: bool) -> dict:
    """One demo's files, and its entry in the list."""
    from fastapi.testclient import TestClient

    from backend.api.features import EDITIONS
    from backend.api.main import create_app

    with TestClient(create_app(EDITIONS["website"])) as client:
        with project_file.open("rb") as file:
            made = client.post("/api/projects/import", files={"file": (project_file.name, file, "application/zip")})
        if made.status_code != 201:
            raise SystemExit(f"{project_file}: {made.json()['detail']}")
        incident = made.json()["incident_id"]
        if incident is None:
            raise SystemExit(f"{project_file} has no moment in it.")
        about = client.get(f"/api/incidents/{incident}").json()
        scene = client.get(f"/api/incidents/{incident}/scene?approach=auto").json()["scene"]
        attackers = ((scene.get("offside") or {}).get("result") or {}).get("attackers") or []
        if not scene.get("bodies") or not attackers:
            raise SystemExit(f"{project_file} is not finished: it has no bodies, or no answer yet.")
        # It opens at the answer, with every step done.
        client.patch(f"/api/incidents/{incident}/workspace", json={"confirmed": LAST_STEP, "flights": [], "held": False})
        named = next(p["named"] for p in client.get("/api/projects").json())
        # Where the video was on the computer it was made on is nobody's business.
        path = json.dumps(about["video"]["source_path"], ensure_ascii=False)[1:-1].encode()

        folder = out / incident
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        answers: dict[str, str] = {}
        asked = [*questions(incident, about["video"]["video_id"]), scene["bodies"]["mesh_url"],
                 *(f"/api/incidents/{incident}/quality?about={a['key']}" for a in attackers)]
        for url in asked:
            answer = client.get(url)
            if answer.status_code != 200:
                continue  # the interface is told that there is none
            data, kind = answer.content, KINDS[answer.headers["content-type"].partition(";")[0]]
            if kind == "png":
                data, kind = smaller(data), "jpg"
            if kind == "json":
                data = data.replace(path, about["video"]["file_name"].encode())
            if len(data) > LARGEST:
                raise SystemExit(f"{url} of {project_file} is {len(data) / 1e6:.0f} MB, which is more than the host takes.")
            name = re.sub(r"[^a-z0-9]+", "-", url.replace(incident, "").removeprefix("/api/").lower()).strip("-") or "incident"
            (folder / f"{name[:80]}.{kind}").write_bytes(data)
            answers[same_question(url)] = f"/demos/{incident}/{name[:80]}.{kind}"
        return {"id": incident, "name": made.json()["name"] if named else None, "file_name": about["video"]["file_name"],
                "about": about["annotations"]["note"], "time_s": about["timing"]["time_s"], "picture": answers[f"/api/incidents/{incident}/thumbnail?size=480"],
                "may_be_shown": may_be_shown, "answers": answers}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("projects", nargs="+", type=Path, help="exported projects, in the order they are listed")
    parser.add_argument("--may-be-shown", action="store_true", help="the footage of all of them may be made public")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    demos = [record(project, args.out, args.may_be_shown) for project in args.projects]
    # One that is not named any more is not a demo any more.
    for old in args.out.iterdir():
        if re.fullmatch(r"inc_[0-9a-f]{32}", old.name) and old.name not in {d["id"] for d in demos}:
            shutil.rmtree(old)
    (args.out / "index.json").write_text(json.dumps(demos, ensure_ascii=False, indent=1), encoding="utf-8")
    size = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file())
    print(f"{len(demos)} demos, {size / 1e6:.0f} MB, in {args.out}")
    if not args.may_be_shown:
        print("They are for this PC only: the website is not put online with them (--may-be-shown).")


if __name__ == "__main__":
    main()
