# Following a moving broadcast camera

**Date:** 2026-11-24
**Scope:** Phase 5, steps 5–6: treat the camera's pan, tilt and zoom as time-varying through the shot around an incident, and detect shot changes. Before this, the incident frame's calibration was the only camera; a frame a second later, after a pan or a zoom, had none.
**Code:** [`backend/vision/calibration/camera_tracking`](../../backend/vision/calibration/camera_tracking); API in [`backend/api/camera_tracking.py`](../../backend/api/camera_tracking.py); benchmark in [`backend/vision/evaluation/camera_tracking_benchmark.py`](../../backend/vision/evaluation/camera_tracking_benchmark.py).
**Status:** implemented and tested. Since 2026-12-28 the track is also [fitted to the painted lines of all its keyframes together](shot-lines.md); the results below are from before that. The app tracks the camera through the incident's shot on request and draws the pitch through each frame's camera. Analysis is restricted to **one continuous shot around the incident**. Following the camera across shot changes and handling more complex transitions are planned for later.

## Question

Given a broadcast clip and a calibrated incident frame, can every frame of the incident's shot get its own camera that is accurate enough to draw the pitch markings where they are? How much better is that than reusing one calibration, or interpolating between frames calibrated on their own?

## How it works

The package docstrings describe each step in detail. In short:

1. **Scan** the window once. For each frame, compute a colour histogram, the optical flow from the previous frame (grid-spread corners, pyramidal Lucas-Kanade with a forward-backward check, and a MAGSAC homography), and whether the frame repeats the previous one. The broadcast graphics (score box, logos) are found first and masked out, together with the players, because a tracker would otherwise lock onto them and report a still camera mid-pan.
2. **Shot boundaries** come from histogram jumps that the flow cannot follow (cuts), and from runs of frames that change more than usual and follow badly (dissolves, replay logo wipes). The camera is never carried across a boundary.
3. **Movement**: from the flow, each frame is classed as still, panning, tilting or zooming, after a short median filter. A shot with no movement needs one calibration.
4. **Keyframes** are calibrated directly with the hybrid automatic calibration: the incident frame first (or its saved, user-checked calibration, which is never overruled), then frames either side of lost tracking, wherever the picture has moved a quarter of its width or zoomed 15%, near both ends of the shot, and at a fixed interval. Only results rated high or medium are used.
5. **Solve**: one fixed camera centre for the shot and, per frame, rotation, focal length and lens coefficient. These are fitted jointly to the keyframes' ground homographies, the flow between consecutive frames (which constrains rotation and zoom only), and a weak smoothness penalty, through a Cauchy loss. A keyframe the track misses by more than 30 px is rejected and the shot is refitted.
6. **Interpolation** between frames is spherical in rotation and geometric in focal length, so a steady zoom stays steady. `camera_at_time` gives the camera at any instant, for events that fall between frames.

## Data and protocol

No public dataset has ground-truth cameras through broadcast clips. The benchmark checks the tracker against the project's existing single-frame reference: the hybrid calibration of frames that the tracker did not use as keyframes and that are at least two frames from one. Reference frames rated high or medium are scored, and the high-rated ones are also reported separately. The score is the 90th percentile, over the reference's visible pitch, of how far the method puts that pitch from where the reference does (px at 960 wide). It includes the reference's own error, so it is an upper bound on the tracker's error. The synthetic tests measure against the truth.

All methods are compared from the same keyframes:

| Method | What it is |
|---|---|
| `track` | the tracker: keyframes and flow fitted jointly |
| `hold` | the incident's calibration for every frame, as if the camera never moved |
| `nearest` | the nearest keyframe's calibration |
| `keyframes_only` | keyframes interpolated, without flow |
| `flow_only` | the incident keyframe carried by the flow alone |

The two clips are the 60-second samples in `data/samples/smoke/`. Shot boundaries were labelled by eye. Each clip was split into its true shots and tracked in app-sized windows (about 2 s either side of an "incident" every 4 s):

- **Leicester** (1280×720, 1670 frames, 6 hard cuts). This clip was used to develop and tune the tracker.
- **Chelsea** (1920×1080, 1625 frames, 2 hard cuts and 2 replay logo wipes over frames 509–535 and 703–729). This clip was **held out**: the settings were fixed before it was run.

## Tuning (Leicester)

A grid over the solve's flow noise (`flow_sigma_px` 0.35/0.5/1.0), flow weight (`flow_effective` 4/8), keyframe rejection threshold (`reject_px` 12/30) and Cauchy scale (2/3) ran on 15 Leicester windows, using cached calibrations:

- **The rejection threshold matters most.** At 12 px, good keyframes were rejected where the flow had drifted about 20 px across frames 603–676, a stretch with no visible markings. The track's 90th percentile was 17–19 px at 12 px and 12.3–13.8 px at 30 px. The threshold is now meant for gross errors only (misnamed lines, the wrong end), and the robust loss handles smaller disagreements.
- **A stiffer flow drifts further.** With the flow weighted most (σ 0.35 px, 8 effective measurements), the track's 90th percentile was 13.5 px, against 12.5 px at σ 0.5 px and 4 measurements. Between the softer settings the differences were under 0.5 px, so a middle setting was kept: σ 0.5 px, 4 measurements, 30 px rejection, Cauchy scale 2.

## Results

Error in px at 960 wide, against the independent references:

| Clip | Frames | `track` median / p90 | `hold` | `nearest` | `keyframes_only` | `flow_only` |
|---|---|---|---|---|---|---|
| Leicester (tuning) | 188 | **2.9 / 12.5** | 177 / 1389 | 39 / 83 | 11.8 / 48 | 4.6 / 46 |
| Chelsea (held out) | 204 | **5.9 / 15.8** | 127 / 792 | 28 / 93 | 13.0 / 39 | 6.4 / 44 |
| Chelsea, high references only | 47 | **4.9 / 8.9** | 26 / 2286 | 6.8 / 68 | 6.8 / 21 | 2.9 / 44 |

Share of frames within 10 px: Leicester, `track` 86% against 76% for `flow_only` and 44% for `keyframes_only`. Chelsea, 70% against 63% and 42%.

- **One calibration is not enough.** Holding the incident's camera misses by 100+ px at the median on both clips. The cameras pan far enough to point at a different part of the pitch.
- **Flow and keyframes are needed together.** Flow alone has a good median but a long tail: it drifts, with p90 around 45 px. Keyframes alone cannot follow the motion between them. The joint fit brings the 90th percentile down to between a quarter (Leicester) and two-fifths (Chelsea) of either one alone.
- **Shot boundaries:** 6/6 on Leicester and 4/4 on Chelsea, both logo wipes included, with no spurious boundaries.
- **Extrapolation** beyond the first and last keyframes is the weak spot on Chelsea: 8 frames at a 35 px median. On Leicester it was 17 frames at 2.9 px.
- **Failures.** 4 of the 15 Chelsea windows (frames 535–961) found no usable keyframe. Those stretches are replays and close-ups of players with almost no markings in view, so the hybrid calibration cannot rate any frame medium or high. The tracker reports the shot as failed with a reason instead of producing a camera. On Leicester, no window failed.
- **Speed:** the scan runs at 41–43 ms per frame. With calibrations cached, the solve took 1.6 s per window on Leicester and 14 s on Chelsea. Each keyframe calibration adds the hybrid's own time.

### Uncertainty

Each tracked frame reports a one-sigma image uncertainty. On Leicester the median error was 1.07× the reported value. On Chelsea it was 2.34×. Two clips are not enough to set a correction factor, so `uncertainty_inflation` stays at 1.0. Treat the reported uncertainties as possibly under-stated by about 2× on unseen footage.

## Known limitations

- **One continuous shot.** The app tracks only the incident's shot. `track_clip` can calibrate each shot afresh after a cut, but the app does not use it yet. Following the camera across shot changes is planned.
- **Transitions.** Only hard cuts and short wipes or dissolves are recognised. Long dissolves, picture-in-picture and slow wipes over a moving camera are not.
- **Shots without markings** cannot be anchored. Flow can carry the camera through a short gap, but a shot with no calibratable frame fails.
- **Fixed camera centre.** The model assumes a mount that only turns and zooms. Handheld, rail or aerial (spider) cameras break this assumption.
- **The reference is not the truth.** Neighbouring references share much of their error with the keyframes, because they see the same markings, so the benchmark favours methods that follow the keyframes.
- **Two clips.** The tuning and held-out results come from two broadcasts of one era and style.

## Reproduce

```powershell
# Track the shot around a frame; --render draws the pitch through every frame's camera
uv run --no-sync python -m backend.vision.calibration.camera_tracking data/samples/smoke/leicester_60s.mkv --frame 435 --render --out <dir>
# Benchmark (calibrations are cached in --cache, so reruns skip the network)
uv run --no-sync python -m backend.vision.evaluation tracking data/samples/smoke/leicester_60s.mkv --cuts 158:159,184:185,1138:1139,1197:1198,1375:1376,1420:1421 --cache <dir>/leicester_cache.json --report <dir>/leicester.json
uv run --no-sync python -m backend.vision.evaluation tracking data/samples/smoke/chelsea_60s.mkv --cuts 433:434,509:535,703:729,961:962 --cache <dir>/chelsea_cache.json --report <dir>/chelsea.json
```

The parameter sweep was a scratch script that called `evaluate_window` over the cached Leicester calibrations with `SolveSettings` varied. It used the same code path as the benchmark.
