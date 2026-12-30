"""Command line: run evaluations against annotated datasets.

    uv run python -m backend.vision.evaluation markings [--data DIR] [--split dev|test]
        [--per-match N] [--limit N] [--seed S] [--report FILE]

    uv run python -m backend.vision.evaluation semantic [--checkpoint FILE] [--data DIR]
        [--split dev|test] [--per-match N] [--limit N] [--seed S] [--device D] [--report FILE]

    uv run python -m backend.vision.evaluation hybrid [--checkpoint FILE] [--data DIR]
        [--split dev|test] [--per-match N] [--limit N] [--seed S] [--device D] [--workers N]
        [--geometric] [--report FILE]

    uv run python -m backend.vision.evaluation tracking VIDEO --cuts LAST:FIRST,... [--cache FILE]
        [--spacing S] [--window S] [--reference-step N] [--length M --width M] [--checkpoint FILE]
        [--device D] [--report FILE]

``markings`` benchmarks the classical pitch-marking detector, ``semantic``
the learned semantic one and ``hybrid`` the automatic calibration that
combines them, with the camera model behind it scored in 3D on the goal
frames, on SoccerNet camera calibration frames (default folder:
``data/samples/camera-callibration-frames/train``). Tune on ``dev``; report
on ``test``. ``semantic`` and ``hybrid`` use every frame of the split unless
``--per-match`` is given.

    uv run python -m backend.vision.evaluation acceptance SELECTION.json [--held-out TEST.json]
        [--target RATE] [--strict] [--report FILE]

``acceptance`` chooses the rule that accepts automatic calibrations without
a person checking them (``validation.acceptance``) from a ``hybrid`` report
of the ``val`` split, and with ``--held-out`` scores it once on a report of
the ``test`` split (see ``acceptance``).

    uv run python -m backend.vision.evaluation detection [--split valid|test|train] [--step N]
        [--variant RFDETRMedium] [--weights FILE] [--shape H W] [--device D]
        [--rescore REPORT] [--thresholds-from VALID_REPORT] [--report FILE]

``detection`` benchmarks the player/ball detector on SoccerNet Game State
Reconstruction frames (default folder: ``data/samples/soccernet-gsr``):
average precision per class, people regardless of role, the confusion
between roles, and precision and recall by box size at per-class
thresholds. Thresholds are chosen on ``valid`` (best F1) and applied to
``test`` with ``--thresholds-from`` (see ``detection_benchmark``).

    uv run python -m backend.vision.evaluation roles --report REPORT [--thresholds-from PROCESSED]
        [--no-merge] [--no-kit-check] [--no-odd-kit] [--role-limits referee=2] [--out FILE]

``roles`` applies the detector's post-processing (duplicate merging, the
kit check of roles) to a ``detection`` report and scores it match by
match, with the errors that break an offside decision (see
``role_benchmark``).

    uv run python -m backend.vision.evaluation player-tracking [--split valid|test] [--clips held-out|all|NAMES]
        [--trackers bytetrack,botsort,...] [--set KEY=VALUE ...] [--reset-on-cut] [--build [--frames N]]
        [--report FILE]

    uv run python -m backend.vision.evaluation pose coco|gsr|all|report [--models A,B] [--scales 60,100,150,0]
        [--split valid] [--clips NAMES] [--report FILE]

``pose`` compares 2D pose models on COCO-WholeBody people shrunk to broadcast
size (accuracy against truth) and on SoccerNet GSR tracks (jitter, left/right
swaps, coverage, speed); see ``pose_benchmark``.

    uv run python -m backend.vision.evaluation body labelled|report [--model NAME] [--prompts none,worst]
        [--landmarks rtmpose-l-halpe26] [--min-people 30] [--report FILE]

``body`` scores 3D body reconstructions, projected into the frame, on the
hand-labelled incident players, beside the 2D pose models; see
``body_benchmark``.

    uv run python -m backend.vision.evaluation geometric truth|synthetic|labelled [--limit N] [--window 0,3]
        [--report FILE]

``geometric`` measures approach B (geometry-first skeletons): on known 3D
poses (SAM 3D Body's, ``truth``) projected through the incidents' cameras
with noise (``synthetic``), and its projections cached on the
hand-labelled players for ``body report`` (``labelled``); see
``geometric_benchmark``.

    uv run python -m backend.vision.evaluation hybrid-bodies holdout|labelled|report [--variants all]
        [--incidents A,B] [--seed S] [--prompts worst] [--report FILE]

``hybrid-bodies`` measures approach C (SAM 3D Body's mesh fitted to the
geometry): on 2D landmarks held out from the model's prompts and the fit,
and as projected landmarks for ``body report``; see
``hybrid_body_benchmark``.

    uv run python -m backend.vision.evaluation temporal-bodies prepare|holdout|report [--methods all]
        [--designs landmarks,bursts] [--incidents A,B] [--window 8] [--report FILE]

``temporal-bodies`` asks whether reconstructing a person over consecutive
frames (smoothed SAM 3D Body, approach C fitted over the sequence) beats
each frame on its own: on 2D
landmarks held out over the sequence, and on stability and ground contact;
see ``temporal_body_benchmark``.

``player-tracking`` compares the multi-object trackers (``tracking``:
ByteTrack, BoT-SORT and variants) on every frame of SoccerNet GSR clips,
with HOTA, MOTA and IDF1, from detections cached once per frame
(``--build``; see ``tracking_cache`` and ``player_tracking_benchmark``).
Settings are chosen on the held-out ``valid`` clips and scored once on
``test``. ``--embeddings`` adds appearance features of every cached person
(``tracking.appearance``), ``--refine KEY=VALUE ...`` the offline second
pass (``tracking.refine``) and ``--window N`` scores N-frame windows too;
every run also scores the episodes where two people overlap
(docs/experiments/tracking-occlusion.md).

    uv run python -m backend.vision.evaluation reid-train [--build] [--steps N] [--out FILE]

``reid-train`` trains the re-identification head (``tracking.reid_head``)
on SoccerNet GSR ``train`` identities, from DINOv2 features of every
annotated person cached once (``--build``; see ``reid_train``).

    uv run python -m backend.vision.evaluation ball [--split valid|test] [--clips heldout|NAMES]
        [--detector heatmap|rfdetr] [--weights FILE] [--tiles 2x2] [--threshold-from REPORT] [--report FILE]

``ball`` benchmarks a ball detector on SoccerNet GSR frames (one a second),
by centre distance: AP, top-1 scores and misses by size, speed and
whether the ball is at a person (``ball_benchmark``).

    uv run python -m backend.vision.evaluation ball-tracking [--split valid|test] [--candidates heatmap|v2]
        [--ball-cache DIR] [--build] [--settings K=V,...] [--sweep "K=A,B;K2=C,D"] [--report FILE]

``ball-tracking`` scores the ball tracker on the player-tracking cache's
clips, per source of the track's points (detected, flow, interpolated,
predicted), against the detector alone (``ball_tracking_benchmark``).

    uv run python -m backend.vision.evaluation ball-height synthetic|incidents [--trials 40] [--seed 0] [--no-size]

``ball-height`` measures the ball's height at the incident frame from its
path (``world.ball``): synthetic flights through the saved incidents' real
camera tracks, and what the saved incidents' own tracks give
(``ball_height_benchmark``).

    uv run python -m backend.vision.evaluation airborne build|jumps|lifted|ball [--split S] [--hard] [--cameras 3,4]
        [--alone] [--workers 4] [--report FILE]

``airborne`` scores people and balls in the air: jumps judged by eye on real set
pieces, tracked players lifted by a known jump, and the ball's height from one
camera against where two put it (``airborne_benchmark``).

    uv run python -m backend.vision.evaluation final-scenes [--approach auto] [--store] [--report FILE]

``final-scenes`` builds every saved incident's final 3D scene (``api.scene``)
and summarises it: its parts, its coherence checks and how well it redraws
the frame (``final_scene_report``).

    uv run python -m backend.vision.evaluation arm-boundary

``arm-boundary`` works out again which vertices of the body model are arm,
for offside, and compares them with the stored ones (``arm_boundary``).

    uv run python -m backend.vision.evaluation body-look [--check]

``body-look`` makes the file the web app draws the bodies as footballers
with: each vertex's place on the rest body, and how it moves from the
reconstructed body to the drawn one (``body_look``).

    uv run python -m backend.vision.evaluation offside-errors calibration|bodies|incidents [--report FILE]

``offside-errors`` measures the errors the offside margin's uncertainty is
made of, and lists the margins of the saved incidents (``offside_errors``).

    uv run python -m backend.vision.evaluation pass-detection [--split valid|test] [--ball tracker|truth]
        [--stage a|ab] [--rule trajectory|interaction|combined] [--tolerance N] [--settings K=V,...]
        [--sweep "K=A,B;K2=C,D"] [--fit] [--build-poses] [--dump FILE] [--report FILE]

``pass-detection`` scores touch detection (``passes``: breaks in the
ball's path, and the players' feet and heads at them) against the
contacts labelled by hand in the "Contact labels" view, on our ball track
or the annotated ball (``pass_detection_benchmark``).

    uv run python -m backend.vision.evaluation pass-reliability shift|run|score [--windows N] [--report FILE]

``pass-reliability`` runs the app's own pass search where someone would stop
near a pass in three whole matches (SN-PCBAS-2026), and counts the passes it
misses, makes up, and picks rightly by itself (``pass_reliability_benchmark``).

    uv run python -m backend.vision.evaluation contact-marks fetch|find|queue

``contact-marks`` lines up passes of training matches whose exact frame is to
be marked by hand, for the frame model to learn from (``contact_marks``).

    uv run python -m backend.vision.evaluation pass-receiver [--split valid|test] [--fit] [--pipeline] [--report FILE]

``pass-receiver`` scores whom a pass is for (``passes.receiver``) on passes
read from GSR's annotated tracks and ball, and with ``--pipeline`` the passes
the video scan makes of our own detections (``receiver_benchmark``).

    uv run python -m backend.vision.evaluation teams [--split train|valid|test] [--boxes gt|detections]
        [--clips all|held-out|NAMES] [--variants hue,hue_value,...] [--step N] [--window N]
        [--max-distance D] [--report FILE]

``teams`` scores team classification (``teams``: clothing-colour
histograms clustered into two kits) on SoccerNet GSR's team labels, frame
by frame and pooled along tracks, with annotated boxes (``gt``) or the
cached detections and the app's tracker (``detections``; see
``team_benchmark``).

    uv run python -m backend.vision.evaluation team-tracks [--split valid|test]

``team-tracks`` scores the teams of tracked players, and how far the tracks
put an incident frame's teams right, with the app's own classes over the
cached detections and embeddings (see ``team_tracks_benchmark``).

    uv run python -m backend.vision.evaluation line-chance [--split valid|test]

``line-chance`` checks the predicted chance that the line is at the right
person against annotated positions (see ``line_chance_benchmark``).

    uv run python -m backend.vision.evaluation missed-people [--split valid|test] [--every N] [--iou X]

``missed-people`` measures whom the detector misses, whether the offside line
moves without them, and how many the tracks bring back (see
``missed_people_benchmark``).

    uv run python -m backend.vision.evaluation hidden-bodies [--each N] [--most N] [--report FILE]

``hidden-bodies`` pastes a player in front of another in saved incidents and compares
the body of the one behind with the one from the untouched frame (see
``hidden_bodies_benchmark``).

    uv run python -m backend.vision.evaluation ground-positions [--split valid|test] [--clips NAMES]
        [--build [--frames N] [--mask-step N]] [--sweep] [--report FILE]

``ground-positions`` compares ways of putting people on the pitch (their
feet's keypoints, the hips, the mask, the box, gaps filled along tracks)
on SoccerNet GSR's annotated people and tracks, through reference cameras
fitted to the annotated lines, from keypoints cached once (``--build``;
see ``ground_position_cache`` and ``ground_position_benchmark``).

``tracking`` benchmarks the camera tracker (``camera_tracking``) on a
broadcast clip whose shot boundaries are given (``--cuts``: the last frame
of each shot and the first of the next, e.g. ``158:159``; a gradual
transition spans several frames, e.g. ``509:536``), against independent
calibrations of frames the tracker did not use (see
``camera_tracking_benchmark``). ``--cache`` keeps those calibrations
between runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .marking_benchmark import run_benchmark
from .soccernet_calibration import SoccerNetCalibrationSet

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = REPO_ROOT / "data" / "samples" / "camera-callibration-frames" / "train"


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.vision.evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    marks = sub.add_parser("markings", help="Benchmark pitch-marking detection.")
    marks.add_argument("--data", type=Path, default=DEFAULT_DATA)
    marks.add_argument("--split", choices=["dev", "test"], default="dev")
    marks.add_argument("--per-match", type=_positive, default=1, help="Frames sampled per match.")
    marks.add_argument("--limit", type=_positive, default=None, help="Use at most this many frames.")
    marks.add_argument("--seed", type=int, default=0)
    marks.add_argument("--report", type=Path, default=None, help="Write the full report as JSON.")
    sem = sub.add_parser("semantic", help="Benchmark learned semantic marking detection.")
    sem.add_argument("--checkpoint", type=Path, default=None, help="Default: the standard model path.")
    sem.add_argument("--data", type=Path, default=DEFAULT_DATA)
    sem.add_argument("--split", choices=["dev", "test"], default="test")
    sem.add_argument("--per-match", type=_positive, default=None, help="Frames sampled per match.")
    sem.add_argument("--limit", type=_positive, default=None)
    sem.add_argument("--seed", type=int, default=0)
    sem.add_argument("--device", default=None)
    sem.add_argument("--report", type=Path, default=None)
    hyb = sub.add_parser("hybrid", help="Benchmark hybrid automatic calibration.")
    hyb.add_argument("--checkpoint", type=Path, default=None, help="Default: the standard model path.")
    hyb.add_argument("--data", type=Path, default=DEFAULT_DATA)
    hyb.add_argument("--split", choices=["dev", "val", "test"], default="test",
                     help="val: the dev matches the semantic network never trained on (its validation matches).")
    hyb.add_argument("--per-match", type=_positive, default=None, help="Frames sampled per match.")
    hyb.add_argument("--limit", type=_positive, default=None)
    hyb.add_argument("--seed", type=int, default=0)
    hyb.add_argument("--device", default=None)
    hyb.add_argument("--workers", type=_positive, default=4, help="Processes for classical detection and fitting.")
    hyb.add_argument("--geometric", action="store_true",
                     help="Also use the geometric line matcher's starts, and its names alone as a fallback.")
    hyb.add_argument("--report", type=Path, default=None)
    acc = sub.add_parser("acceptance", help="Choose and test the calibration acceptance rule.")
    acc.add_argument("selection", type=Path, help="hybrid report the rule is chosen on (val split).")
    acc.add_argument("--held-out", type=Path, default=None, help="hybrid report the chosen rule is tested on.")
    acc.add_argument("--target", type=float, default=0.02,
                     help="Highest acceptable 95%% upper bound on the share of wrong acceptances.")
    acc.add_argument("--strict", action="store_true", help="Count a pitch turned end for end as wrong.")
    acc.add_argument("--report", type=Path, default=None)
    trk = sub.add_parser("tracking", help="Benchmark camera tracking through broadcast shots.")
    trk.add_argument("video", type=Path)
    trk.add_argument("--cuts", required=True, help="True shot boundaries: LAST:FIRST frame pairs, comma-separated.")
    trk.add_argument("--cache", type=Path, default=None, help="JSON file remembering the frame calibrations.")
    trk.add_argument("--spacing", type=float, default=4.0, help="Seconds between evaluated incident frames.")
    trk.add_argument("--window", type=float, default=4.0, help="Seconds tracked either side of each.")
    trk.add_argument("--reference-step", type=_positive, default=5, help="Frames between reference calibrations.")
    trk.add_argument("--length", type=float, default=105.0)
    trk.add_argument("--width", type=float, default=68.0)
    trk.add_argument("--checkpoint", type=Path, default=None)
    trk.add_argument("--device", default=None)
    trk.add_argument("--report", type=Path, default=None)
    det = sub.add_parser("detection", help="Benchmark player/ball detection on SoccerNet GSR.")
    from .detection_benchmark import add_arguments as _detection_arguments

    _detection_arguments(det)
    rol = sub.add_parser("roles", help="Score duplicate merging and the kit check per GSR match.")
    from .role_benchmark import add_arguments as _role_arguments

    _role_arguments(rol)
    ptr = sub.add_parser("player-tracking", help="Compare player trackers on SoccerNet GSR clips.")
    from .player_tracking_benchmark import add_arguments as _player_tracking_arguments

    _player_tracking_arguments(ptr)
    gps = sub.add_parser("ground-positions", help="Measure ground-position estimates on SoccerNet GSR tracks.")
    from .ground_position_benchmark import add_arguments as _gp_args

    _gp_args(gps)
    tms = sub.add_parser("teams", help="Score team classification by clothing colour on SoccerNet GSR.")
    from .team_benchmark import add_arguments as _team_arguments

    _team_arguments(tms)
    ttr = sub.add_parser("team-tracks", help="Score tracked players' teams, and what they do for the incident frame.")
    from .team_tracks_benchmark import add_arguments as _team_tracks_arguments

    _team_tracks_arguments(ttr)
    lch = sub.add_parser("line-chance", help="Check the predicted chance that the offside line is at the right person.")
    from .line_chance_benchmark import add_arguments as _line_chance_arguments

    _line_chance_arguments(lch)
    mis = sub.add_parser("missed-people", help="Whom the detector misses, and how many of them the tracks bring back.")
    from .missed_people_benchmark import add_arguments as _missed_people_arguments

    _missed_people_arguments(mis)
    hid = sub.add_parser("hidden-bodies", help="How well players hidden behind another are rebuilt, on saved incidents.")
    from .hidden_bodies_benchmark import add_arguments as _hidden_bodies_arguments

    _hidden_bodies_arguments(hid)
    rid = sub.add_parser("reid-train", help="Train the re-identification head on SoccerNet GSR identities.")
    from .reid_train import add_arguments as _reid_arguments

    _reid_arguments(rid)
    bal = sub.add_parser("ball", help="Benchmark a ball detector on SoccerNet GSR frames.")
    from .ball_benchmark import add_arguments as _ball_arguments

    _ball_arguments(bal)
    btr = sub.add_parser("ball-tracking", help="Score ball tracking on SoccerNet GSR clips.")
    from .ball_tracking_benchmark import add_arguments as _ball_tracking_arguments

    _ball_tracking_arguments(btr)
    pdt = sub.add_parser("pass-detection", help="Score pass / touch detection on hand-labelled GSR clips.")
    from .pass_detection_benchmark import add_arguments as _pass_arguments

    _pass_arguments(pdt)

    prl = sub.add_parser("pass-reliability", help="How often the pass search leaves nothing to correct, on whole matches.")
    from .pass_reliability_benchmark import add_arguments as _pass_reliability_arguments

    _pass_reliability_arguments(prl)
    cmk = sub.add_parser("contact-marks", help="Line up passes whose exact frame is to be marked by hand, to learn from.")
    from .contact_marks import add_arguments as _contact_marks_arguments

    _contact_marks_arguments(cmk)
    rcv = sub.add_parser("pass-receiver", help="Score whom a pass is for, on SoccerNet GSR.")
    from .receiver_benchmark import add_arguments as _receiver_arguments

    _receiver_arguments(rcv)
    tst = sub.add_parser("track-start", help="Does starting a low-rated frame's calibration from the camera track help?")
    from .track_start_benchmark import add_arguments as _track_start_arguments

    _track_start_arguments(tst)
    slt = sub.add_parser("shot-lines", help="Does fitting a shot's painted lines together calibrate more of its frames?")
    from .shot_lines_benchmark import add_arguments as _shot_lines_arguments

    _shot_lines_arguments(slt)
    from .pose_benchmark import add_parser as _pose_parser

    _pose_parser(sub)
    from .body_benchmark import add_parser as _body_parser

    _body_parser(sub)
    from .geometric_benchmark import add_parser as _geometric_parser

    _geometric_parser(sub)
    from .hybrid_body_benchmark import add_parser as _hybrid_body_parser

    _hybrid_body_parser(sub)
    from .temporal_body_benchmark import add_parser as _temporal_body_parser

    _temporal_body_parser(sub)
    from .body_confidence_benchmark import add_parser as _body_confidence_parser

    _body_confidence_parser(sub)
    from .ball_height_benchmark import add_parser as _ball_height_parser

    _ball_height_parser(sub)
    from .airborne_benchmark import add_parser as _airborne_parser

    _airborne_parser(sub)
    from .final_scene_report import add_parser as _final_scene_parser

    _final_scene_parser(sub)
    from .arm_boundary import add_parser as _arm_boundary_parser

    _arm_boundary_parser(sub)
    from .body_look import add_parser as _body_look_parser

    _body_look_parser(sub)
    from .offside_errors import add_parser as _offside_errors_parser

    _offside_errors_parser(sub)
    args = parser.parse_args(argv)
    if args.command in ("pose", "body", "geometric", "hybrid-bodies", "temporal-bodies", "body-confidence",
                        "ball-height", "airborne", "final-scenes", "arm-boundary", "body-look", "offside-errors"):
        return args.func(args)
    if args.command == "ball":
        from .ball_benchmark import main as _ball

        return _ball(args)
    if args.command == "ball-tracking":
        from .ball_tracking_benchmark import main as _ball_tracking

        return _ball_tracking(args)
    if args.command == "pass-detection":
        from .pass_detection_benchmark import main as _pass_detection

        return _pass_detection(args)
    if args.command == "contact-marks":
        from .contact_marks import main as _contact_marks

        return _contact_marks(args)
    if args.command == "pass-reliability":
        from .pass_reliability_benchmark import main as _pass_reliability

        return _pass_reliability(args)
    if args.command == "pass-receiver":
        from .receiver_benchmark import run as _receiver

        return _receiver(args)
    if args.command == "reid-train":
        from .reid_train import main as _reid_train

        return _reid_train(args)
    if args.command == "track-start":
        from .track_start_benchmark import main as _track_start

        return _track_start(args)
    if args.command == "shot-lines":
        from .shot_lines_benchmark import main as _shot_lines

        return _shot_lines(args)
    if args.command == "ground-positions":
        from .ground_position_benchmark import main as _ground

        return _ground(args)
    if args.command == "teams":
        from .team_benchmark import main as _teams

        return _teams(args)
    if args.command == "team-tracks":
        from .team_tracks_benchmark import main as _team_tracks

        return _team_tracks(args)
    if args.command == "line-chance":
        from .line_chance_benchmark import main as _line_chance

        return _line_chance(args)
    if args.command == "missed-people":
        from .missed_people_benchmark import main as _missed_people

        return _missed_people(args)
    if args.command == "hidden-bodies":
        from .hidden_bodies_benchmark import main as _hidden_bodies

        return _hidden_bodies(args)
    if args.command == "player-tracking":
        from .player_tracking_benchmark import main as _player_tracking

        return _player_tracking(args)
    if args.command == "detection":
        from .detection_benchmark import main as _detection

        return _detection(args)
    if args.command == "roles":
        from .role_benchmark import main as _roles

        return _roles(args)
    if args.command == "tracking":
        return _tracking(args)
    if args.command == "acceptance":
        return _acceptance(args)

    try:
        dataset = SoccerNetCalibrationSet(args.data)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    def progress(done: int, total: int) -> None:
        if done % 25 == 0 or done == total:
            print(f"  {done}/{total} frames", file=sys.stderr, flush=True)

    if args.command == "semantic":
        return _semantic(args, dataset, progress)
    if args.command == "hybrid":
        return _hybrid(args, dataset, progress)
    result = run_benchmark(
        dataset, args.split, args.per_match, limit=args.limit, seed=args.seed, progress=progress
    )
    report = result.to_dict()
    print(f"{report['split']} split, {report['frame_count']} frames, {report['ms_per_frame']:.0f} ms/frame")
    for kind in ("segments", "junctions"):
        for tol, s in report[kind].items():
            print(f"  {kind:9s} @{tol:>4s}  P={s['precision']:.3f}  R={s['recall']:.3f}  F1={s['f1']:.3f}")
    print(
        f"  {report['segments_per_frame']:.1f} segments and {report['junctions_per_frame']:.1f} "
        f"junctions per frame; field fallback on {report['field_fallbacks']} frames"
    )
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


def _semantic(args: argparse.Namespace, dataset: SoccerNetCalibrationSet, progress) -> int:
    from backend.vision.calibration.semantic_markings.detector import (
        DEFAULT_CHECKPOINT,
        SemanticMarkingDetector,
    )

    from .semantic_benchmark import run_semantic_benchmark

    try:
        detector = SemanticMarkingDetector(args.checkpoint or DEFAULT_CHECKPOINT, device=args.device)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    result = run_semantic_benchmark(dataset, detector, args.split, args.per_match, limit=args.limit,
                                    seed=args.seed, progress=progress)
    report = result.to_dict()
    print(f"{report['split']} split, {report['frame_count']} frames, {report['ms_per_frame']:.0f} ms/frame "
          f"(network + decoding), checkpoint {report['checkpoint']}")
    for tol, s in report["keypoints"].items():
        print(f"  keypoints @{tol:>4s}  P={s['precision']:.3f}  R={s['recall']:.3f}  F1={s['f1']:.3f}  "
              f"median error {s['median_error_px']:.1f}px  confused {s['confused_share_of_predicted']:.1%}")
    for tol, kinds in report["lines"].items():
        text = "  ".join(f"{k} F1={v['f1']:.3f}" for k, v in kinds.items())
        print(f"  lines     @{tol:>4s}  {text}")
    for key, name in (("calibration", "landmarks"), ("calibration_with_lines", "landmarks + line crossings")):
        c = report[key]
        print(f"  calibration from {name}: fitted {c['completeness']:.1%} of frames; markings within "
              + ", ".join(f"{t} {v:.1%}" for t, v in c["line_accuracy"].items())
              + f"; landmark reprojection median {c['keypoint_reprojection_median_px']:.1f}px")
    for kind, table in report["class_agnostic"].items():
        for tol, s in table.items():
            print(f"  class-agnostic {kind:9s} @{tol:>4s}  P={s['precision']:.3f}  R={s['recall']:.3f}  "
                  f"F1={s['f1']:.3f}")
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


def _hybrid(args: argparse.Namespace, dataset: SoccerNetCalibrationSet, progress) -> int:
    from backend.vision.calibration.semantic_markings.detector import (
        DEFAULT_CHECKPOINT,
        SemanticMarkingDetector,
    )

    from backend.vision.calibration.hybrid_calibration.pipeline import HYPOTHESES, HybridSettings

    from .hybrid_benchmark import run_hybrid_benchmark

    try:
        detector = SemanticMarkingDetector(args.checkpoint or DEFAULT_CHECKPOINT, device=args.device)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    settings = HybridSettings()
    if args.geometric:
        # The geometric matcher's starts on every frame, and its names alone
        # where the network's give no start (off by default; see the
        # correspondence write-up).
        settings = HybridSettings(hypotheses=HYPOTHESES + ("geometric",), name_free_fallback=True)
    names = None
    if args.split == "val":
        from backend.vision.calibration.semantic_markings.dataset import training_names

        names = training_names(dataset, "val")
    result = run_hybrid_benchmark(dataset, detector, args.split, args.per_match, limit=args.limit, seed=args.seed,
                                  workers=args.workers, settings=settings, progress=progress, names=names)
    report = result.to_dict()
    ms = report["median_ms"]
    print(f"{report['split']} split, {report['frame_count']} frames; median ms per frame: network "
          f"{ms.get('network', 0):.0f} (batched), classical {ms.get('classical', 0):.0f}, fit {ms.get('fit', 0):.0f}")

    def line(name: str, c: dict) -> str:
        return (f"  {name:28s} fitted {c['completeness']:6.1%} | markings within "
                + " ".join(f"{t} {v:5.1%}" for t, v in c["line_accuracy"].items())
                + " | frames with every marking within "
                + " ".join(f"{t} {v:5.1%}" for t, v in c["frames_all_lines_within"].items()))

    for mode in ("strict", "symmetric"):
        print(f"{mode} (share of all annotated markings / all frames):")
        for variant, label in (("hybrid", "hybrid"), ("network", "network alone (step 2)"),
                               ("ceiling", "ceiling (fit to annotations)"),
                               ("camera_ground", "camera model's ground view")):
            print(line(label, report["calibration"][variant][mode]))
    print("hybrid by confidence (symmetric; accuracy over that level's frames):")
    for level, c in report["by_confidence"].items():
        s = c["symmetric"]
        print(f"  {level:7s} {c['share_of_frames']:6.1%} of frames | markings within "
              + " ".join(f"{t} {v:5.1%}" for t, v in s["line_accuracy"].items())
              + " | frames with every marking within "
              + " ".join(f"{t} {v:5.1%}" for t, v in s["frames_all_lines_within"].items()))
    print(f"  none    {report['no_calibration_share']:6.1%} of frames")
    cam = report["camera"]

    def goal_line(label: str, c: dict) -> str:
        return (f"  {label:28s} fitted {c['completeness']:6.1%} | structures within "
                + " ".join(f"{t} {v:5.1%}" for t, v in c["structure_accuracy"].items())
                + " | frames with every structure within "
                + " ".join(f"{t} {v:5.1%}" for t, v in c["frames_all_structures_within"].items()))

    for mode in ("strict", "symmetric"):
        print(f"camera model, goal posts and crossbars, {mode} (share of all annotated structures):")
        for variant, label in (("camera", "camera"), ("camera_ceiling", "ceiling (fit to annotations)")):
            print(goal_line(label, cam["goal_frames"][variant][mode]))
    print("camera by rating (symmetric; accuracy over that rating's frames with goals):")
    for rating, c in cam["goal_frames_by_rating"].items():
        print(goal_line(f"{rating} ({c['share_of_cameras']:.1%})", c["symmetric"]))
    print(f"  focal length measured by the frame on {cam['focal_measured_share']:.1%} of cameras; "
          f"median field of view {cam['median_fov_deg'] or float('nan'):.1f} deg")
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


def _acceptance(args: argparse.Namespace) -> int:
    from .acceptance import JUDGE_PX, TOLERANCE_PX, choose, evaluate, load, univariate

    split, frames = load(args.selection)
    try:
        rule, curve = choose(frames, args.target, args.strict)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"wrong = a marking the annotations fit to within {JUDGE_PX:g}px is off by more than {TOLERANCE_PX:g}px "
          f"(at 960 wide); {'strict ends' if args.strict else 'either end'}")
    print(f"selection ({split}): best coverage by target upper bound:")
    for c in curve:
        print(f"  <= {c['target']:5.1%}: accepts {c['accepted']:5d} ({c['accepted_share']:5.1%} of frames), "
              f"{c['wrong']} wrong of {c['judged']} judged; rule {c['rule']}")
    print("features (judged frames, wrong share below/above the median):")
    for key, u in univariate(frames).items():
        print(f"  {key:18s} median {u['median']:7.3f}: {u['wrong_below']:6.1%} / {u['wrong_above']:6.1%}"
              f"  (missing {u['missing']})")
    print(f"chosen for target {args.target:.1%}: {rule.as_dict()}")
    report = {"target": args.target, "strict": args.strict, "rule": rule.as_dict(), "curve": curve,
              "univariate": univariate(frames), "selection": evaluate(rule, frames, split)}
    results = [report["selection"]]
    if args.held_out is not None:
        test_split, test_frames = load(args.held_out)
        report["held_out"] = evaluate(rule, test_frames, test_split)
        results.append(report["held_out"])
    for r in results:
        print(f"{r['split']}: {r['frames']} frames, {r['failed']} without a calibration")
        for name in ("accepted", "needs_review"):
            b = r[name]
            lo, hi = b["wrong_rate_95"]
            print(f"  {name:12s} {b['frames']:5d} ({b['share_of_frames']:5.1%}); judged {b['judged']}: wrong "
                  f"{b['wrong']} = {b['wrong_rate']:.2%} [{lo:.2%}, {hi:.2%}]; strict {b['wrong_strict']} = "
                  f"{b['wrong_strict_rate']:.2%}; unjudged {b['unjudged']}")
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


def _tracking(args: argparse.Namespace) -> int:
    from backend.vision.calibration.camera_tracking import HybridKeyframes, ReaderFrames, TrackingSettings
    from backend.vision.calibration.hybrid_calibration.calibrator import HybridCalibrator
    from backend.vision.calibration.models import PitchDimensions
    from backend.vision.calibration.semantic_markings.detector import DEFAULT_CHECKPOINT
    from backend.vision.video import FrameReader, probe_video

    from .camera_tracking_benchmark import CachedCalibrator, IndexedFrames, run_tracking_benchmark

    try:
        cuts = [tuple(int(v) for v in pair.split(":")) for pair in args.cuts.split(",") if pair]
        dims = PitchDimensions(length=args.length, width=args.width)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    try:
        hybrid = HybridCalibrator(args.checkpoint or DEFAULT_CHECKPOINT, device=args.device)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    frames = IndexedFrames(ReaderFrames(FrameReader(probe_video(args.video))))
    settings = TrackingSettings(before_s=args.window, after_s=args.window)
    calibrator = CachedCalibrator(HybridKeyframes(hybrid), frames, dims, args.cache)
    report = run_tracking_benchmark(frames, cuts, calibrator, settings, args.spacing, args.reference_step,
                                    progress=lambda message: print(f"  {message}", file=sys.stderr, flush=True))
    report["video"] = args.video.name
    d = report["shot_detection"]
    print(f"{args.video.name}: {report['frames']} frames at {report['width']}x{report['height']}, "
          f"scanned at {report['scan_ms_per_frame']:.0f} ms/frame")
    print(f"  shot boundaries: {d['matched']}/{d['true']} found, precision {d['precision']:.2f}; "
          f"missed {d['missed']}, spurious {d['spurious']}")
    print(f"  {report['windows']} windows ({report['windows_failed']} failed), "
          f"{report['keyframes_per_window']} keyframes each, {report['seconds_per_window']}")
    for method, s in report["methods"].items():
        if s.get("frames"):
            print(f"  {method:15s} {s['frames']:4d} frames: median {s['median_px']:5.2f}px, p90 {s['p90_px']:6.2f}px, "
                  f"within 5px {100 * s['within_5px']:5.1f}%, within 10px {100 * s['within_10px']:5.1f}%")
    for source, s in report["track_by_source"].items():
        if s.get("frames"):
            print(f"    track, {source:12s} {s['frames']:4d} frames: median {s['median_px']:.2f}px, p90 {s['p90_px']:.2f}px")
    print(f"  uncertainty: {report['uncertainty']}")
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
