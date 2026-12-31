"""Runs incidents from the video to the margins, as the interface does, and
writes down how long each step took and what came out. The same on this PC and
on Modal, so that the two can be compared.

    uv run --isolated --no-project --with httpx --with modal python deploy/website/measure.py run CLIPS --out DIR --modal
    uv run --isolated --no-project --with httpx python deploy/website/measure.py run CLIPS --out DIR --url http://127.0.0.1:8790
    uv run --isolated --no-project python deploy/website/measure.py times DIR...
    uv run --isolated --no-project python deploy/website/measure.py compare DIR DIR...

``CLIPS`` is a folder with short videos and ``clips.json``: for each its
``id``, its ``clip``, the ``frame`` the ball is played at and the
``calibration`` to ask for, and where the ground has settings of its own,
``field``. ``--modal`` starts a session for every ``--each``
incidents, ``--sessions`` of them at a time. A backend at ``--url`` has to be
of the website's edition (``OFFSIDE_EDITION``): it keeps nothing.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

POLL_S = 0.5
#: Frames either side of the moment that the interface scans to check it.
EITHER_SIDE = 30
#: Modal's prices (https://modal.com/pricing, 2026-12-30), in dollars a second,
#: for what modal_app.py asks for: the GPU, 4 cores and 16 GiB.
BESIDE_THE_GPU = 4 * 0.0000131 + 16 * 0.00000222
PRICES = {"L4": 0.000206 + BESIDE_THE_GPU, "A10": 0.000275 + BESIDE_THE_GPU}


class Backend:
    """The backend's routes, wherever it is."""

    def __init__(self, url: str, headers: dict[str, str] | None = None) -> None:
        import httpx

        self.http = httpx.Client(base_url=url, headers=headers or {}, timeout=300, follow_redirects=True)
        self.offline = httpx.TransportError

    def ask(self, method: str, path: str, **kwargs):
        r = self.http.request(method, path, **kwargs)
        if r.status_code >= 400:
            raise RuntimeError(f"{method} {path}: {r.status_code} {r.text[:500]}")
        return r.json()

    def wait_until_up(self, limit_s: float = 300) -> float:
        start = time.perf_counter()
        while time.perf_counter() - start < limit_s:
            try:
                if self.http.get("/health").status_code == 200:
                    return time.perf_counter() - start
            except self.offline:
                pass
            time.sleep(0.25)
        raise RuntimeError("The backend did not start.")

    def job(self, method: str, path: str, **kwargs) -> dict:
        job = self.ask(method, path, **kwargs)
        while job["state"] in ("queued", "running"):
            time.sleep(POLL_S)
            job = self.ask("GET", f"/api/jobs/{job['id']}")
        return job


def _seconds(stage: dict) -> float | None:
    from datetime import datetime

    if stage["finished_at"] is None:
        return None
    return round((datetime.fromisoformat(stage["finished_at"]) - datetime.fromisoformat(stage["started_at"])).total_seconds(), 2)


def incident(backend: Backend, folder: Path, clip: dict) -> dict:
    """One incident, from its video to its margins."""
    out: dict = {"id": clip["id"], "seconds": {}, "stages": {}, "problems": []}

    @contextmanager
    def timed(name: str):
        start = time.perf_counter()
        yield
        out["seconds"][name] = round(time.perf_counter() - start, 2)

    def run(name: str, path: str, **kwargs) -> None:
        with timed(name):
            job = backend.job("POST", path, **kwargs)
        out["stages"].update({s["label"]: _seconds(s) for s in job["stages"]})
        if job["state"] != "done":
            out["problems"].append(f"{name}: {job['state']}: {job['error']}")

    project = backend.ask("POST", "/api/projects", json={"name": clip["id"]})["id"]
    base = f"/api/projects/{project}"
    with timed("upload"), (folder / clip["clip"]).open("rb") as file:
        view = backend.ask("POST", f"{base}/video", files={"file": (clip["clip"], file, "video/x-matroska")})
    with timed("reading the video"):
        while view["video"]["status"] == "probing":
            time.sleep(0.2)
            view = backend.ask("GET", base)
        pts = backend.ask("GET", f"{base}/frames")["pts"]
    frame, video = clip["frame"], view["video"]["id"]
    if clip.get("field"):
        backend.ask("PUT", f"/api/videos/{video}/field-settings", json=clip["field"])
    view = backend.ask("PUT", f"{base}/moment", json={"pts": pts[frame]})
    moment = f"/api/incidents/{view['moment']['incident_id']}"

    start = time.perf_counter()
    run("pitch", f"{base}/calibration", json=clip["calibration"])
    run("people", f"{base}/detection")
    with timed("moment"):
        scans = f"/api/videos/{video}/pass-scans"
        scan = backend.ask("POST", scans, json={"start_pts": pts[max(0, frame - EITHER_SIDE)],
                                                "end_pts": pts[min(len(pts) - 1, frame + EITHER_SIDE)], "players": True})
        while scan["scan"]["state"] in ("running", "stopping"):
            time.sleep(POLL_S)
            scan = backend.ask("GET", f"{scans}/{scan['scan']['id']}")
        if scan["scan"]["state"] != "done":
            out["problems"].append(f"moment: {scan['scan']['state']}: {scan['scan']['error']}")
    run("following the play", f"{base}/tracking", json={})
    run("bodies", f"{base}/reconstruction", json={})
    with timed("margins"):
        out["analysis"] = backend.ask("GET", f"{base}/analysis")
    out["seconds"]["all the models"] = round(time.perf_counter() - start, 2)

    out["selection"] = backend.ask("GET", f"{moment}/selection")
    out["pipeline"] = backend.ask("GET", f"{moment}/pipeline")
    for name in ("calibration", "detection", "ground-positions", "bodies?approach=hybrid"):
        out[name] = backend.ask("GET", f"{moment}/{name}")
    # Every attack, so that there are margins to compare where the app leaves the choice to the user.
    out["attacks"] = {}
    for team in (0, 1):
        for direction in ("left", "right"):
            backend.ask("PUT", f"{moment}/selection/attack/team", json={"team": team})
            backend.ask("PUT", f"{moment}/selection/attack/direction", json={"direction": direction})
            out["attacks"][f"{team} {direction}"] = backend.ask("GET", f"{base}/analysis")
    return out


def session(clips: list[dict], args: argparse.Namespace) -> list[dict]:
    """Some incidents, one after another, in one session (or at ``--url``)."""
    token, started = None, time.perf_counter()
    if args.modal:
        import modal

        server = modal.Server.from_name(args.app, "Backend")
        token = server.sessions.start(idle_timeout=60).token
        backend = Backend(server.get_url(), {"Modal-Authorization": f"Bearer {token}"})
    else:
        backend = Backend(args.url)
    given = time.perf_counter() - started
    try:
        backend.wait_until_up()
        up, results = time.perf_counter() - started, []
        edition = backend.ask("GET", "/api/features")["edition"]
        if edition != "website":
            raise SystemExit(f"That backend is of the {edition} edition, and would keep what this makes.")
        for n, clip in enumerate(clips):
            try:
                result = incident(backend, args.clips, clip)
            except Exception as exc:  # noqa: BLE001 - the others can still be measured
                result = {"id": clip["id"], "problems": [str(exc)], "seconds": {}, "stages": {}}
            result.update(on_modal=args.modal, session_given_s=round(given, 2), backend_up_s=round(up, 2), place_in_session=n,
                          session_s=round(time.perf_counter() - started, 2))
            (args.out / f"{clip['id']}.json").write_text(json.dumps(result), encoding="utf-8")
            print(clip["id"], result["seconds"], result["problems"], flush=True)
            results.append(result)
        return results
    finally:
        if token is not None:
            server.sessions.terminate(token)


def run(args: argparse.Namespace) -> None:
    clips = json.loads((args.clips / "clips.json").read_text(encoding="utf-8"))
    if args.only:
        clips = [c for c in clips if c["id"] in args.only]
    args.out.mkdir(parents=True, exist_ok=True)
    each = args.each if args.modal else len(clips)
    parts = [clips[i:i + each] for i in range(0, len(clips), each)]
    with ThreadPoolExecutor(args.sessions if args.modal else 1) as pool:
        list(pool.map(lambda part: session(part, args), parts))


def times(args: argparse.Namespace) -> None:
    """How long each step took, and what that costs on Modal."""
    for folder in args.folders:
        results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]
        results = [r for r in results if "all the models" in r["seconds"]]
        print(f"\n{folder.name}: {len(results)} incidents")
        for part in ("seconds", "stages"):
            for name in dict.fromkeys(n for r in results for n in r[part]):
                found = sorted(v for r in results if (v := r[part].get(name)) is not None)
                if found:
                    print(f"  {'' if part == 'seconds' else '  '}{name:<{36 if part == 'seconds' else 34}}"
                          f"{statistics.median(found):7.1f} s  ({found[0]:.1f} to {found[-1]:.1f})")
        for place, what in ((0, "first in its session"), (1, "after another")):
            whole = [sum(r["seconds"].values()) - r["seconds"]["all the models"] for r in results
                     if r["place_in_session"] == place]
            if whole:
                middle = statistics.median(whole)
                cost = "".join(f"; {100 * middle * price:.1f} cents on an {gpu}" for gpu, price in PRICES.items())
                print(f"  {what}: {middle:.0f} s from its video to the margins"
                      + (cost if results[0].get("on_modal") else ""))
        starts = sorted(r["backend_up_s"] for r in results if r["place_in_session"] == 0)
        if starts:
            print(f"  the backend answers after {statistics.median(starts):.1f} s ({starts[0]:.1f} to {starts[-1]:.1f})")


# --- comparing ------------------------------------------------------------------------


def _overlap(a: dict, b: dict) -> float:
    w = min(a["x_max"], b["x_max"]) - max(a["x_min"], b["x_min"])
    h = min(a["y_max"], b["y_max"]) - max(a["y_min"], b["y_min"])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r["x_max"] - r["x_min"]) * (r["y_max"] - r["y_min"])  # noqa: E731
    return w * h / (area(a) + area(b) - w * h)


def _same_people(a: dict, b: dict) -> dict[str, str]:
    """Who of ``a`` is who in ``b``: their boxes overlap by half or more."""
    boxes = [{d["id"]: d["box"] for d in r["detection"]["result"]["detections"]} for r in (a, b)]
    out = {}
    for key, box in boxes[0].items():
        best = max(boxes[1], key=lambda k: _overlap(box, boxes[1][k]), default=None)
        if best is not None and _overlap(box, boxes[1][best]) >= 0.5:
            out[key] = best
    return out


def _margins(result: dict, attack: str) -> tuple[dict[str, dict], dict | None]:
    found = result["attacks"][attack]["result"]
    return ({m["key"]: m for m in found["attackers"]}, found["line"]) if found else ({}, None)


def compare(args: argparse.Namespace) -> None:
    """Every folder's margins against the first's."""
    first, *others = args.folders
    for other in others:
        print(f"\n{first.name} against {other.name}")
        every, verdicts, inside = [], 0, 0
        for path in sorted(first.glob("*.json")):
            if not (other / path.name).is_file():
                continue
            a, b = (json.loads((f / path.name).read_text(encoding="utf-8")) for f in (first, other))
            if "attacks" not in a or "attacks" not in b:
                print(f"  {a['id']}: not finished: {a['problems'] + b['problems']}")
                continue
            same, apart = _same_people(a, b), []
            # The two teams can come out the other way round.
            first_team = [set(_margins(r, "0 left")[0]) for r in (a, b)]
            other_team = set(_margins(b, "1 left")[0])
            there = {same.get(key) for key in first_team[0]}
            swapped = len(there & other_team) > len(there & first_team[1])
            for attack in a["attacks"]:
                t, direction = attack.split()
                (ma, la), (mb, lb) = _margins(a, attack), _margins(b, f"{1 - int(t) if swapped else t} {direction}")
                for key, m in ma.items():
                    n = mb.get(same.get(key, ""))
                    if n is not None and la and lb:
                        apart.append((abs(m["margin_m"] - n["margin_m"]), attack, key, m, n))
            people = [len(r["detection"]["result"]["detections"]) for r in (a, b)]
            if not apart:
                print(f"  {a['id']}: nothing to compare; found {people}, the same {len(same)}")
                continue
            every += [x[0] for x in apart]
            verdicts += sum(m["classification"] != n["classification"] for *_, m, n in apart)
            inside += sum(d <= m["uncertainty"]["range_m"] for d, _, _, m, _ in apart)
            d, attack, key, m, n = max(apart, key=lambda x: x[0])
            print(f"  {a['id']}: found {people}, the same {len(same)}; {len(apart)} margins, "
                  f"{100 * statistics.median(x[0] for x in apart):.1f} cm apart in the middle, {100 * d:.1f} cm at most "
                  f"({key}, attack {attack}: {m['margin_m']:.2f} and {n['margin_m']:.2f} m, "
                  f"±{m['uncertainty']['range_m']:.2f})")
        if every:
            every.sort()
            print(f"  all: {len(every)} margins; middle {100 * statistics.median(every):.1f} cm, "
                  f"90% within {100 * every[int(0.9 * (len(every) - 1))]:.1f} cm, most {100 * every[-1]:.1f} cm; "
                  f"{inside} within the range given; {verdicts} other verdicts")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(required=True)
    r = commands.add_parser("run")
    r.add_argument("clips", type=Path)
    r.add_argument("--out", type=Path, required=True)
    where = r.add_mutually_exclusive_group(required=True)
    where.add_argument("--url")
    where.add_argument("--modal", action="store_true")
    r.add_argument("--app", default=json.loads((Path(__file__).resolve().parents[2] / "app-name.json").read_text(encoding="utf-8"))["id"],
                   help="the app on Modal")
    r.add_argument("--each", type=int, default=2, help="incidents in one session")
    r.add_argument("--sessions", type=int, default=4, help="sessions at a time")
    r.add_argument("--only", nargs="*", help="these incidents alone")
    r.set_defaults(act=run)
    t = commands.add_parser("times")
    t.add_argument("folders", type=Path, nargs="+")
    t.set_defaults(act=times)
    c = commands.add_parser("compare")
    c.add_argument("folders", type=Path, nargs="+")
    c.set_defaults(act=compare)
    args = parser.parse_args()
    args.act(args)


if __name__ == "__main__":
    main()
