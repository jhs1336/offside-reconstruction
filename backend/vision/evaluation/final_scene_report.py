"""The saved incidents' final scenes (``backend.api.scene``): for each one,
which parts the scene has (camera, tracks, bodies, ball, goals, the
offside reference), what its coherence checks say, and how well it redraws
the frame it was made from.

    uv run --no-sync python -m backend.vision.evaluation final-scenes [--approach auto] [--report FILE]
                                                                      [--store] [--incidents ID ...]

A summary, not a benchmark: it measures nothing against ground truth. It
answers whether the reconstruction makes a whole scene from each saved
incident, and what is missing or does not fit where it does not. With
``--store`` each ready scene is also stored (``scene.json`` and a copy of
its meshes), as the 3D viewer's **Store this scene** does.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from backend.api.incident_store import IncidentStore, now_utc
from backend.api.media import REPO_ROOT

DEFAULT_ROOT = REPO_ROOT / "data" / "incidents"


def _row(incident_id: str, status, seconds: float) -> dict:
    if status.state != "ready":
        return {"incident": incident_id, "state": "unavailable", "reason": status.reason}
    scene = status.scene
    reprojection = scene.reprojection
    medians = [p.median_px for p in (reprojection.people if reprojection else []) if p.median_px is not None]
    return {
        "incident": incident_id,
        "state": "ready",
        "video": scene.incident.video_file_name,
        "frame": scene.incident.frame_index,
        "seconds": round(seconds, 2),
        "approach": scene.world.approach,
        "people": sum(o.kind == "person" for o in scene.world.objects),
        "bodies": scene.bodies.count if scene.bodies else 0,
        "components": {c.name: c.state for c in scene.components},
        "checks": [{"kind": c.kind, "severity": c.severity, "keys": c.keys, "detail": c.detail} for c in scene.checks],
        "verdicts": dict(reprojection.verdicts) if reprojection else None,
        "median_px": round(sorted(medians)[len(medians) // 2], 2) if medians else None,
    }


def main(args) -> int:
    from backend.api.scene import _build, store_final_scene_record

    store = IncidentStore(Path(args.root))
    ids = args.incidents or [s.id for s in store.list()]
    rows = []
    for incident_id in ids:
        started = time.perf_counter()
        status = _build(store, incident_id, args.approach, "image")
        rows.append(_row(incident_id, status, time.perf_counter() - started))
        if args.store and status.state == "ready":
            store_final_scene_record(store, incident_id, status.scene)
    ready = [r for r in rows if r["state"] == "ready"]
    print(f"{len(ready)} of {len(rows)} incidents make a scene.")
    names = list(ready[0]["components"]) if ready else []
    print(f"{'incident':10} {'frame':>6} {'bodies':>9} " + " ".join(f"{n[:8]:>8}" for n in names)
          + "  checks (warnings)  median px")
    mark = {"ok": "ok", "partial": "part", "missing": "-"}
    for r in rows:
        if r["state"] != "ready":
            print(f"{r['incident'][:10]:10} unavailable: {r['reason']}")
            continue
        warnings = sum(c["severity"] == "warning" for c in r["checks"])
        bodies = f"{r['bodies']}/{r['people']}" + (f" {r['approach'][0].upper()}" if r["approach"] else "")
        print(f"{r['incident'][:10]:10} {r['frame']:>6} {bodies:>9} "
              + " ".join(f"{mark[r['components'][n]]:>8}" for n in names)
              + f"  {len(r['checks']):>3} ({warnings})        {r['median_px'] if r['median_px'] is not None else '-'}")
    kinds = Counter(c["kind"] for r in ready for c in r["checks"] if c["severity"] == "warning")
    if kinds:
        print("Warnings by kind: " + ", ".join(f"{k} {n}" for k, n in kinds.most_common()))
    if args.report:
        Path(args.report).write_text(json.dumps({"created_at": now_utc().isoformat(), "approach": args.approach,
                                                 "incidents": rows}, indent=2), encoding="utf-8")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("final-scenes", help="Build every saved incident's final 3D scene and summarise it "
                       "(its parts, coherence checks and reprojection).")
    p.add_argument("--approach", default="auto", choices=("auto", "none", "appearance", "geometric", "hybrid"))
    p.add_argument("--root", default=str(DEFAULT_ROOT), help="The incident store.")
    p.add_argument("--incidents", nargs="*", help="Only these incident IDs.")
    p.add_argument("--store", action="store_true", help="Store each ready scene, as the viewer's button does.")
    p.add_argument("--report", help="Write the results as JSON.")
    p.set_defaults(func=main)
