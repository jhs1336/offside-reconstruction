"""How well someone hidden behind another player is rebuilt (``reconstruction.hybrid.hidden``).

Nobody knows the body of a player who is really hidden, so clear ones are hidden here:
in the frame of a saved incident, the cut-out of another player is pasted in front of
someone in full view, over most of their body. Their body from the untouched frame is
the reference. From the covered frame they are rebuilt

- ``as anyone``: by the usual fit, with the joints the pose network gives;
- ``own joints``: the same, without the joints that are the other's (``detection.behind``);
- ``hidden``: with their own height and build too, from frames of their track in which
  they are in the clear, and legs that may bend to where they are out of sight. The
  frames within ``GAP`` of this one are left out, as they would be hidden in them.

All get the same place on the pitch: the tracked one, moved at random as far off as one
drawn across such a gap is. Reported: how far off the height, the drawn height, where
they stand and the joints are, against the reference; the joints also with both bodies
put on the same hips.

Command line: ``python -m backend.vision.evaluation hidden-bodies``. It needs saved
incidents with their tracks and videos, and the body model.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
#: Frames either side in which the person is taken to be hidden as well.
GAP = 8
#: One sigma of the place, along each axis (m): 0.17 m off in the middle.
PLACE_SIGMA_M = 0.144
METHODS = ("as anyone", "own joints", "hidden")
LEGS = ("left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel", "left_big_toe", "right_big_toe")
UPPER = ("nose", "neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist")


def paste(image: np.ndarray, person, other) -> tuple[np.ndarray, list[float], np.ndarray] | None:
    """The frame with ``other`` (a detection with a mask) in front of ``person``: a
    little nearer the camera and to the side. Also their box and mask there."""
    import cv2

    from ..detection.masks import decode

    b, o = person.box, other.box
    x0, y0, x1, y1 = (int(round(v)) for v in o.as_list())
    cut, mask = image[y0:y1, x0:x1], decode(other.mask)[y0:y1, x0:x1]
    size = 1.03 * b.height / max(y1 - y0, 1)
    w, h = max(2, round((x1 - x0) * size)), max(2, round((y1 - y0) * size))
    cut = cv2.resize(cut, (w, h), interpolation=cv2.INTER_AREA if size < 1 else cv2.INTER_CUBIC)
    mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    left = round((b.x_min + b.x_max) / 2 - 0.08 * b.height - w / 2)
    top = round(b.y_max + 0.13 * b.height - h)
    if left < 0 or top < 0 or left + w > image.shape[1] or top + h > image.shape[0]:
        return None
    out, full = image.copy(), np.zeros(image.shape[:2], bool)
    part = out[top:top + h, left:left + w]
    part[:] = (mask[..., None] * cut + (1 - mask[..., None]) * part).astype(np.uint8)
    full[top:top + h, left:left + w] = mask > 0.5
    return out, [float(left), float(top), float(left + w), float(top + h)], full


def _cases(store, most_each: int):
    """``(incident, person, other, track)``: people in full view with both feet seen."""
    from ..detection.masks import decode
    from ..ground_positions.track import crowding

    for folder in sorted(store.root.glob("inc_*")):
        try:
            detections, tracks = store.get_detections(folder.name).result, store.get_player_tracks(folder.name)
            camera, positions = store.get_camera_track(folder.name).track, store.get_track_positions(folder.name)
            calibration = store.get_calibration(folder.name)
        except Exception:  # noqa: BLE001, S112 - not followed, or not on a pitch: not a case
            continue
        frame = tracks.incident_frame_index
        if camera.status != "ok" or camera.frame(frame) is None or calibration.camera is None or calibration.camera.status != "ok":
            continue
        feet = {p.track_id: p.position for p in positions.result.positions if p.frame_index == frame}
        track_of = {o.detection.id: o.track_id for o in tracks.result.at(frame)}
        people = [d for d in detections.detections if d.class_name == "player" and d.confidence > 0.6]
        if len(people) < 4:
            continue
        crowd = crowding(np.array([d.box.as_list() for d in people]))
        clear = [d for d, c in zip(people, crowd) if c == 0 and d.mask is not None and d.box.height >= 70 and d.box.x_min > 5
                 and d.box.x_max < detections.image.width - 5 and decode(d.mask).sum() > 0.2 * d.box.area]
        good = [d for d in clear if (g := feet.get(track_of.get(d.id))) is not None and g.method == "feet" and not g.airborne]
        for k, d in enumerate(good[:most_each]):
            others = [x for x in clear if x.id != d.id]
            if others:
                yield folder.name, d, others[k % len(others)], track_of[d.id]


def main(args) -> int:
    import cv2

    from backend.api.body_sequences import _reader
    from backend.api.body_windows import ground_evidence
    from backend.api.cached_models import CachedBodyModel, body_model_key
    from backend.api.clear_frames import clear_moments, pack_known, read_moments, unpack_known
    from backend.api.ground_positions import projector_of
    from backend.api.incident_store import IncidentStore
    from backend.api.pose_landmarks import LandmarkService
    from backend.api.stage_cache import StageCache

    from ..detection.masks import decode
    from ..pose.estimators import DEFAULT_MODEL
    from ..pose.frame import estimate_frame
    from ..reconstruction.appearance import PersonInput, estimate
    from ..reconstruction.hybrid.fit import HybridSettings, fit
    from ..reconstruction.hybrid.frame import start_targets
    from ..reconstruction.hybrid.hidden import Help, fit_hidden, known_from
    from ..reconstruction.hybrid.offsets import load as load_offsets
    from ..reconstruction.mhr import MHR_INDEX, SUPPORT
    from ..reconstruction.placement import GroundAnchor
    from ..reconstruction.sam3d import DEFAULT_VARIANT, SamBodyEstimator

    store, start = IncidentStore(args.incidents), time.perf_counter()
    model = LandmarkService().model(DEFAULT_MODEL)
    model.load()
    estimator = CachedBodyModel(StageCache(args.cache), body_model_key(DEFAULT_VARIANT), SamBodyEstimator())
    offsets = load_offsets(model.spec.name)
    settings = HybridSettings(landmark_offsets=None if offsets is None else tuple(float(v) for v in offsets), uncertainty=False)
    rng, rows, readers = np.random.default_rng(0), [], {}

    def points(lm) -> np.ndarray:
        return np.array([(np.nan, np.nan, 0.0) if q is None else q for q in lm.points], np.float64)

    def person(d, lm, mask, anchor) -> PersonInput:
        return PersonInput(key=d.id, class_name=d.class_name, box=tuple(d.box.as_list()), mask=mask, landmarks=points(lm),
                           landmark_status=lm.association.status, anchor=anchor)

    for incident, d, other, track in _cases(store, args.each):
        if len(rows) >= args.most:
            break
        image = cv2.cvtColor(cv2.imread(str(store.frame_path(incident))), cv2.COLOR_BGR2RGB)
        pasted = paste(image, d, other)
        if pasted is None:
            continue
        video = store.get(incident).video.video_id
        if video not in readers:
            readers[video] = _reader(store, incident, None)
        if readers[video] is None:
            continue
        camera, tracks = projector_of(store.get_calibration(incident)).camera, store.get_player_tracks(incident)
        found = read_moments(clear_moments(store, incident, {d.id: track}, skip=GAP).get(d.id, []), readers[video], model)
        place = next(p.position for p in store.get_track_positions(incident).result.positions
                     if p.track_id == track and p.frame_index == tracks.incident_frame_index)
        at = np.array(place.pitch_m) + rng.normal(0, PLACE_SIGMA_M, 2)
        variance = PLACE_SIGMA_M ** 2
        ground = {d.id: replace(ground_evidence(place), pitch_m=tuple(at), covariance_m2=((variance, 0.0), (0.0, variance)), planted=(None, None))}
        anchor = GroundAnchor(tuple(at))

        def body(img, who, theirs=ground, own=d.id):
            est = estimate(img, camera, who, estimator)
            targets, _, fallback = start_targets(camera, est, theirs)
            i = [p.key for p in est.people].index(own)
            return est.estimates[i], targets[i], fallback[i]

        def usual(e, t, f):
            return fit(lambda _: estimator.posable([e]), camera, [t], settings, [f]).people[0]

        truth = usual(*body(image, [person(d, estimate_frame(image, [d], model).people[0], decode(d.mask), GroundAnchor(tuple(place.pitch_m)))],
                            {d.id: ground_evidence(place)}))
        covered, box, over = pasted
        front = other.model_copy(update={"id": "front", "box": other.box.model_copy(update=dict(zip(("x_min", "y_min", "x_max", "y_max"), box)))})
        behind, mine = d.model_copy(update={"put_back": "tracks", "mask": None}), decode(d.mask) & ~over
        bodies = {}
        for name, who in (("as anyone", d.model_copy(update={"mask": None})), ("own joints", behind)):
            lms = estimate_frame(covered, [who, front.model_copy(update={"mask": None})], model).people
            bodies[name] = body(covered, [person(who, lms[0], mine, anchor), person(front, lms[1], over, None)])
        kept = args.cache / f"known-{incident[4:12]}-{d.id}-{found[0].frame_index if found else 0}.bin"
        known = unpack_known(kept.read_bytes()) if kept.is_file() else known_from(found, estimator, settings)
        if known is not None and not kept.is_file():
            kept.write_bytes(pack_known(known))
        fits = {name: usual(*b) for name, b in bodies.items()}
        e, t, f = bodies["own joints"]
        fits["hidden"] = fit_hidden(estimator, camera, t, e, f, Help(known, mine | over), settings)
        row = {"incident": incident, "person": d.id, "clear": len(found), "hidden_share": round(1 - mine.sum() / decode(d.mask).sum(), 2)}
        hips = [MHR_INDEX["left_hip"], MHR_INDEX["right_hip"]]
        for name, f in fits.items():
            apart = lambda names, same: float(np.mean(np.linalg.norm(  # noqa: E731
                (f.keypoints - same * f.keypoints[hips].mean(0))[[MHR_INDEX[n] for n in names]]
                - (truth.keypoints - same * truth.keypoints[hips].mean(0))[[MHR_INDEX[n] for n in names]], axis=1)))
            row[name] = {
                "height": f.stature_m - truth.stature_m, "drawn": float(np.ptp(f.vertices[:, 1]) - np.ptp(truth.vertices[:, 1])),
                "stands": float(np.linalg.norm((f.keypoints - truth.keypoints)[list(SUPPORT)][:, [0, 2]].mean(0))),
                "foremost": float(max(abs(f.vertices[:, 0].max() - truth.vertices[:, 0].max()), abs(f.vertices[:, 0].min() - truth.vertices[:, 0].min()))),
                "legs": apart(LEGS, 1), "joints": apart((*LEGS, *UPPER), 0)}
        rows.append(row)
        if args.report is not None:
            args.report.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"  {len(rows)} {incident[4:12]} {d.id} covered {row['hidden_share']:.0%}, {len(found)} clear frames, {time.perf_counter() - start:.0f} s: "
              + "; ".join(f"{m} height {row[m]['height']:+.2f} joints {row[m]['joints']:.2f}" for m in METHODS), file=sys.stderr, flush=True)
    print(format_summary(rows))
    return 0


def format_summary(rows: list[dict]) -> str:
    lines = [f"{len(rows)} players hidden, median error (and 90th percentile)",
             f"  {'':12s}" + "".join(f"{n:>16s}" for n in ("height", "drawn height", "stands", "foremost", "legs", "all joints"))]
    for m in METHODS:
        cells = []
        for k in ("height", "drawn", "stands", "foremost", "legs", "joints"):
            v = np.abs([r[m][k] for r in rows])
            cells.append(f"{np.median(v):.2f} ({np.percentile(v, 90):.2f})" if len(v) else "-")
        lines.append(f"  {m:12s}" + "".join(f"{c:>16s}" for c in cells))
    return "\n".join(lines)


def add_arguments(parser) -> None:
    parser.add_argument("--incidents", type=Path, default=REPO_ROOT / "data" / "incidents")
    parser.add_argument("--each", type=int, default=2, help="People of each incident at most.")
    parser.add_argument("--most", type=int, default=24, help="People in all at most.")
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "reports" / "hidden-bodies-cache")
    parser.add_argument("--report", type=Path, default=None)
