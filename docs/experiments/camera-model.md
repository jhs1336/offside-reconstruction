# Recovering the full camera model

**Date:** 2026-11-22
**Scope:** Phase 5B, recovering the camera behind a calibrated frame, `p ~ K [R | t] P`: intrinsics (focal length, principal point, lens distortion) and extrinsics (position and rotation). The ground calibrations of the earlier steps ([hybrid](hybrid-pitch-calibration.md) and manual) map the pitch plane only; this step adds the camera, so points above the ground can be projected too.
**Code:** [`backend/vision/calibration/camera_model`](../../backend/vision/calibration/camera_model); scoring in [`backend/vision/evaluation`](../../backend/vision/evaluation) (`camera_metrics.py`, `camera_ceiling.py`, additions to `hybrid_benchmark.py`).
**Status:** implemented and tested. Every automatic and manual calibration in the app now comes with a camera, stored in `calibration.json` (schema version 3). Nothing downstream uses the camera yet.

## Question

Can one broadcast frame give a camera good enough to project points above the pitch (a player's head, the crossbar)? And when it cannot fix every parameter, which ones, and does that matter for what the camera is used for?

## The model

- **World axes:** those of the 3D scene: `X` along the pitch from the left goal line, `Y` up, `Z` across from the top touchline. A pitch point `(x, z)` is `(x, 0, z)`.
- **Camera:** OpenCV axes (x right, y down, z forward), `X_cam = R (P − C)`, `t = −R C`.
- **Intrinsics:** `K = [[f, 0, c_x], [0, f, c_y], [0, 0, 1]]`.
- **Lens:** the hybrid's one-coefficient division model about the frame centre.

So `image = distort(K [R | t] P)`. On the ground this is the homography `K [r_X r_Z t]`.

| Parameter | How it is set |
|---|---|
| Focal length `f` | Fitted, with a weak broadcast prior. The result says whether the frame measured it or the prior decided it. |
| Principal point | **Assumed** at the frame centre. |
| Pixel aspect, skew | **Assumed** square, none. |
| Lens distortion `k` | Fitted (automatic calibrations), with the hybrid's prior. 0 for manual calibrations, whose homography has no lens. |
| Position `C`, rotation `R` | Fitted, 6 parameters. Reported also as pan, tilt and roll, with one-sigma uncertainties. |
| Pitch length and width | Those of the ground calibration (the hybrid measures them where the view allows), so camera and calibration share one world frame. |

### Why some parameters are assumed

A homography has 8 degrees of freedom and a pose has 6, so a single view of a plane can fix at most two intrinsic parameters, and only when it shows enough perspective.

- **Broadcast cameras.** They have square pixels, no skew and a principal point near the centre. Freeing these would leave the fit under-determined, and SoccerNet gives no way to check them.
- **What is left.** One focal length (7 numbers for the ground, against the homography's 8). The fit therefore always describes a real camera, instead of catching an impossible homography afterwards.

Even `f` can be undetermined.

- **Overhead views.** Looking straight down, the image plane is parallel to the pitch and `f` trades exactly with the camera's height. The model then reports that the prior decided `f`, and how uncertain the position is (test: `test_an_overhead_view_leaves_the_focal_length_to_the_prior`).
- **Long lenses.** They are near that case: little perspective, so `f` and distance trade off.
- **What still holds.** The image of a short vertical (a player standing anywhere on the pitch) stays well determined, because the same trade-off that hides `f` leaves the ground's image unchanged. A 2.75° lens seen through six clicks with 2 px of noise fixes `f` only to about 10%, but places a 1.8 m vertical to within a pixel (`test_a_long_lens_still_places_a_vertical_precisely`).

The model reports both, and rates the camera on the second.

## How it works (`solve.py`)

1. **Ground homography.**
   - **Automatic:** the hybrid's fit (homography, lens, pitch size), with the evidence it was fitted to.
   - **Manual:** the homography from the clicked ground landmarks.
2. **Initial intrinsics** (`intrinsics.py`). Every focal-length estimate the frame offers:
   - **`given`:** a known value (the API does not pass one yet).
   - **`homography`:** the columns of `K⁻¹H` must be perpendicular and of equal length, which gives two equations in `1/f²`. This is the same constraint as two orthogonal vanishing points.
   - **`vertical`:** the goal posts' common vanishing point with the homography's horizon. The horizon is the polar of the vertical vanishing point under the image of the absolute conic.
   - **`prior`:** a horizontal field of view of 22°, log-normal with σ 0.6, i.e. a factor of 1.8 either way. It is fitted to the validation frames whose focal length the frame measured: 5th–95th percentile 12–51°, median 23°, log-spread 0.55.
3. **Pose** (`pose.py`).
   - **Decomposition.** The homography is decomposed with each estimate: remove `K`, scale the two rotation columns to unit length, complete `r_Y = r_Z × r_X`, take the nearest rotation, and require the camera to be above the pitch.
   - **Nearest camera.** Each decomposed camera is then refined to the camera nearest the homography over the visible pitch, with `f` under its prior.
   - **Choice.** The nearest of these starts step 4.
4. **3D landmarks** (`goal_frame.py`). The goals are the template's structures above the ground:
   - post centrelines 7.32 m + 12 cm apart, standing on the goal line to 2.56 m;
   - the crossbar's centreline at 2.50 m;
   - clickable landmarks at the inside top corners of each goal mouth (2.44 m), straight above the ground template's post bases.

   The semantic network already detects posts and crossbars (step 2 trained them for this). Where it finds one, points along its line are fitted to the image of the structure's centreline. The name's left-right mirror is tried too, as for ground lines.
5. **Joint fit** (`refine.py`). The parameters are `log f`, a rotation vector, the centre's change and the lens. The pitch size is held at the ground calibration's; `CameraSettings.fit_pitch_size` frees it. The residuals are:
   - **Ground markings:** exactly the hybrid fit's residuals (`fit.ground_problem`), through the homography the camera implies, re-assigned per round (gates 6 and 3 px at 960 px wide).
   - **Goal frames:** σ 2 px, under the same Cauchy loss as the ground.
   - **User clicks** on ground or goal landmarks: σ 0.5 px for automatic corrections, 1.5 px under a robust loss for manual clicks, which are placed by eye.
   - **The focal-length prior.**
   - **Optionally, a position prior** from other frames of the same video (see below).
6. **Uncertainty and quality** (`quality.py`):
   - **Parameters:** one-sigma uncertainty of `f` (and the field of view), the position, and pan, tilt and roll.
   - **What was measured:** whether the frame measured `f` (posterior σ under half the prior's) or the prior decided it.
   - **Image uncertainties:** the visible pitch, and the top of a 1.8 m vertical relative to its foot, 90th percentile over the visible pitch, with the pitch size held at its estimate.
   - **Reported only:** the camera's agreement with the free homography (see below).
   - **Rating:** good, usable or poor.

### Calibrating the uncertainty

The fit's formal covariance treats every line pixel as an independent measurement. Pixels along one painted line are not independent: their errors come from the line's width, the lens model and the pitch's flatness.

- **How far off it was.** Against the camera fitted to the annotations (the ceiling, below), the formal standard deviations of `f` and position were about 8 times too small. Median |error| / σ was 5.2–6.5 instead of 0.67, the same for high-, medium- and low-confidence frames.
- **The fix.** Automatic calibrations scale the line evidence's rows of the information matrix by 8 (`CameraSettings.uncertainty_inflation`). Priors and clicks keep their own weight: a parameter the frame does not measure keeps its prior's uncertainty instead of eight times it. Manual clicks are independent, so manual cameras are not inflated.

### Rating

A camera cannot be better than the ground calibration it rests on.

| Rating | Requires |
|---|---|
| `good` | Ground rated high or good; a 1.8 m vertical within 2 px (90th percentile, at 960 px wide); goal frames, if used, within 3 px RMS; `f` measured. |
| `usable` | Ground rated medium; a vertical within 5 px; goal frames within 6 px. |
| `poor` | Otherwise, or ground rated low. |

Agreement with the free homography (90th percentile over the visible pitch) is reported but not rated. On validation it did not predict how well the goal frames were placed: most of the difference lies far from the markings, where both models extrapolate.

## Data and protocol

- **Frames:** SoccerNet Camera Calibration. As for the hybrid, everything was designed and tuned on the 22 validation matches (1,159 frames, 993 with annotated goal frames). The held-out test matches were run once at the end with `python -m backend.vision.evaluation hybrid --split test`.
- **The 3D metric** (`camera_metrics.py`). SoccerNet annotates each post and crossbar as a polyline, usually its two ends. A structure is correct at *t* px when every annotated point lies within *t* px of the camera's image of its centreline.
  - **Strict:** as named.
  - **Symmetric:** the pitch turned end for end is also accepted, with the end chosen on the ground markings and then applied to the goals.
- **Ceiling** (`camera_ceiling.py`). The camera model fitted directly to each frame's annotated ground points and goal frames: what this model reaches with perfect detection and naming.
- **The ground** is scored as before, now also through the camera's own view of the ground.

## What the analysis found (validation)

Calibrated frames, symmetric scoring:

| Camera | Goal structures within 5 / 10 / 20 px | Frames with every structure within 10 px | Median frame's worst structure | Ground markings within 5 px |
|---|---|---|---|---|
| Decomposed homography (steps 1–3 only) | 81.1% / 88.9% / 90.3% | 87.5% | 3.1 px | 83.7% |
| Fitted to the ground only | 82.0% / 89.4% / 90.9% | 87.5% | 2.9 px | 85.6% |
| **Fitted with the goal frames (final)** | **87.0% / 90.4% / 91.3%** | **89.1%** | **2.5 px** | **85.9%** |
| Ceiling (fit to the annotations) | 92.3% / 93.1% / 93.6% | 91.5% | 1.3 px | 86.5% |

- **Step 4 matters.** Fitting to the network's posts and crossbars takes goal structures within 5 px from 82.0% to 87.0%, and the median worst structure from 2.9 to 2.5 px.
- **The ground loses almost nothing.** The final camera fits the ground nearly as well as the free homography, with one parameter fewer: 83.4% of markings within 5 px against 84.0%, strictly, on the same 976 frames. The median frame's worst marking is 5.3 px against 5.2 px.
- **The camera stays close to its ceiling.** The difference is mostly on frames whose ground calibration is itself wrong: goal structures within 5 px are 95% where the hybrid is rated high, 90% medium and 42% low.
- **The focal length was measured on 96% of frames** (938 of 976). The others were rated low by the hybrid and mostly calibrated wrongly (12% of their markings within 5 px). There, no camera fits well and the prior decides.
- **Settings.** A goal-frame σ of 1 or 3.5 px instead of 2 moved the results by under half a point. So did refitting the pitch size with the camera instead of keeping the hybrid's (goal structures within 5 px 87.4% against 87.0%). The size is kept, so the stored camera and calibration agree on where every pitch point is.

**Rating** (validation, frames with annotated goals):

| Camera rating | Share | Goal structures within 5 / 10 px |
|---|---|---|
| good | 59% | 95.6% / 96.9% |
| usable | 23% | 89.1% / 95.2% |
| poor | 18% | 41.2% / 46.3% |

## Final results (held-out test)

Run once with `python -m backend.vision.evaluation hybrid --split test`. 2,972 of the 3,458 frames have annotated goal frames.

**Goal posts and crossbars (3D).** Shares of all annotated structures; a frame without a camera gets none right:

| Camera | Frames with a camera | Structures within 5 / 10 / 20 px, strict | Symmetric | Median frame's worst structure |
|---|---|---|---|---|
| **Camera model** | 81.7% | 71.3% / 73.9% / 74.6% | 74.2% / 77.0% / 77.7% | 2.6 px |
| Ceiling (fit to the annotations) | 82.2% | 78.5% / 79.2% / 79.6% | 78.5% / 79.2% / 79.6% | 1.3 px |

- **On frames with a camera** (symmetric), 89.1% of structures are within 5 px and 92.4% within 10 px, against the ceiling's 93.4% and 94.2%.
- **Posts and crossbars** score alike: 89.7% and 87.8% within 5 px.

**By rating** (symmetric, frames with goal frames):

| Camera rating | Share of cameras | Structures within 5 / 10 px | Frames with every structure within 10 px |
|---|---|---|---|
| good | 56.8% | 96.4% / 98.7% | 96.8% |
| usable | 26.4% | 92.9% / 98.0% | 96.1% |
| poor | 16.8% | 53.9% / 58.5% | 55.6% |

**The ground through the camera.** Shares of all annotated markings, all frames, strict:

| | Frames | Markings within 5 / 10 / 20 px |
|---|---|---|
| Hybrid (free homography) | 86.1% | 75.4% / 82.6% / 84.2% |
| Camera model's view of the ground | 82.1% | 74.9% / 81.8% / 83.5% |

The camera is missing on 4% of frames: those whose homography no real camera above the pitch explains (the camera fit then fails and says so), mostly rated low. Where it exists, it fits the ground about as well as the homography.

**Other figures.**
- The frame measured the focal length for 96.0% of cameras. The median field of view is 21.9°.
- The test results match validation (89.1% against 87.0% of structures within 5 px where there is a camera), so the rating rules were not fitted to noise. On good cameras, 96% of goal structures are within 5 px: what the annotations can show.
- The camera fit took a median 449 ms per frame here, with six worker processes sharing the CPU.

The hybrid's own results are unchanged from its write-up: the camera is computed after it and does not alter it.

## The project's incident frames

The five Leicester–Arsenal frames (1280×720), automatic calibration through the command line:

| Frame | View | Ground | Camera | Focal length | Position (x, height, behind the near touchline) | Goal frame |
|---|---|---|---|---|---|---|
| `inc_31478…` | penalty area | high | good | 4,143 px ± 2% | 48.9 ± 0.9, 13.6 ± 0.4, 30.1 ± 1.3 m | 2.9 px RMS |
| `inc_db1ea…` | penalty area | high | good | 3,934 px ± 2% | 48.7 ± 0.7, 13.5 ± 0.3, 30.7 ± 1.0 m | 1.4 px RMS |
| `inc_dea01…` | penalty area | high | good | 4,143 px ± 2% | 48.9 ± 0.9, 13.6 ± 0.4, 30.1 ± 1.3 m | 2.9 px RMS |
| `inc_28c7a…` | midfield | medium | usable | 4,117 px ± 2% | 52.6 ± 0.1, 14.1 ± 0.3, 31.9 ± 1.6 m | not in view |
| `inc_9c319…` | midfield | medium | usable | 4,047 px ± 3% | 52.7 ± 0.2, 14.3 ± 0.5, 32.7 ± 2.3 m | not in view |

(`inc_31478…` and `inc_dea01…` are the same frame.)

- **Mostly they agree.** All five come from one broadcast camera.
  - **Height, distance and focal length:** the cameras put it 13.5–14.3 m high and 30.1–32.7 m behind the near touchline, with focal lengths of 3,934–4,143 px. The homography-only estimates of step 3 spread over 12.3–14.4 m and 26–34 m.
- **One disagreement, explained since** ([shot-lines.md](shot-lines.md#why-two-views-put-one-camera-38-m-apart)): the midfield views are right, and a single penalty-area frame cannot tell the camera's position from its zoom and lens. As it stood then: along the pitch, the penalty-area views put the camera at 48.7–48.9 m and the midfield views at 52.6–52.7 m. Each claims to be within a metre, so the 3.8 m difference is beyond the stated uncertainty: one kind of view is biased. These frames cannot tell which. Candidates:
  - the assumed principal point;
  - the one-coefficient lens (the midfield frames need *k* ≈ 0.04–0.05, the penalty-area frames 0.015–0.02);
  - the assumed 105 m length. Penalty-area views place the camera relative to a goal line, midfield views relative to the halfway line, at half the assumed length.

- **Goal frames.** The penalty-area views used both posts and the crossbar of the near goal, within 1.4–2.9 px RMS. The midfield views show no goal.
- **Against the manual calibration.** The manual calibration of `inc_db1ea…` (ten clicks, seven kept as inliers) gives 3,947 px ± 4%, at 47.8 m along, 13.0 m high and 29.0 m behind. That is within the uncertainty of the automatic camera for the same frame.

## Other frames of the same camera

A broadcast camera pans, tilts and zooms but stays where it is. When other incidents from the same video have a saved camera rated good or usable, the API builds a position prior:

- **The prior:** their median, with σ the larger of 2 m and their spread.
- **Using it:** the frame is first fitted without the prior. The prior is used only if that fit puts the camera within three combined standard deviations of it; otherwise the frame may be from a different camera, and the result says so.
- **Two uses:** it narrows the camera's distance on views with little perspective, and it decides which end of the pitch is which when the frame cannot (see the [correspondence write-up](correspondence-matching.md)).

## In the app

- **Every calibration has a camera.**
  - **Automatic:** fitted as above, with the user's corrections. Corrections may now include the goal frames' top corners, which the camera alone uses.
  - **Manual:** fitted to the homography's inlier clicks and any goal-corner clicks. The goal-frame landmarks are a separate group in the landmark list; they are not on the pitch diagram, where they would sit on the post bases.
- **The results panel** has a *Camera* section:
  - the rating, with what it means for points above the pitch;
  - focal length and field of view, with uncertainty, and whether the frame measured it or a typical value was assumed;
  - position and pointing, with uncertainties;
  - how precisely a player's head is placed relative to their feet;
  - what the camera was fitted to, and what it assumes.
- **The overlay** draws the goal frames through the camera, dashed orange, so the camera can be checked by eye against the real posts.
- **Storage.** `calibration.json` is schema version 3, with the camera at the top level for both methods: `K`, `R`, `t`, `C`, the lens, the projection matrix, the angles, the uncertainties (with the parameter covariance) and the rating. Versions 1 and 2 are still read, without a camera; saving again adds one. `camera_model.models.camera_of` rebuilds a `Camera` that projects world points (`project`) and casts image points onto any horizontal plane (`to_plane`).

| Route | Change |
|---|---|
| `GET /api/calibration/template` | Adds `goal_landmarks` (with height `y`) |
| `POST /api/calibration/solve` | Returns the manual fit with its `camera` |
| `POST /api/incidents/{id}/calibration/automatic` | The result has `camera`; takes `swap_ends`; uses other incidents' cameras as a prior |
| `PUT /api/incidents/{id}/calibration` | Stores `camera`; takes `swap_ends` for automatic calibrations |

**Speed.** The camera adds 0.3–0.65 s to each automatic calibration and refit, on the same laptop CPU as before, and about 50 ms to a manual fit.

## Known limitations

- **Assumed intrinsics.** The principal point is fixed at the frame centre, with square pixels and no skew. A broadcast camera's principal point can be off-centre by a few pixels, and a frame cropped off-centre would break the assumption badly.
- **Lens.** One radial coefficient, centred, as for the hybrid.
- **Bias the uncertainty does not show.** A single penalty-area frame puts the camera about 4 m off along the pitch, which only fitting [several frames of a shot together](shot-lines.md) corrects. On the incident frames, two kinds of view put the same camera 3.8 m apart along the pitch, each claiming under a metre (see above). The reported uncertainties come from the fit; they cannot include a wrong assumption.
- **Goal frames** help only where the network finds them, and the network's goal lines are good to about 1–2 px. A goalkeeper or the net in front of a post can pull a line off; the robust loss and the 3–6 px rating thresholds catch most of that.
- **The prior from other frames** assumes they come from the same camera. The three-sigma check guards against a different camera, not against a camera that moved slightly.
- **Downstream use is still to come.** Nothing in the project projects players yet. When something does, it should map positions through `camera_of(record.camera)`, lens included, and carry the reported uncertainties.

## Reproduce

```powershell
# Calibrate frames: the overlay now also draws the goal frames through the camera; the camera is printed and in the JSON
uv run --no-sync python -m backend.vision.calibration.hybrid_calibration data/incidents/<id>/frame.png --json --out <dir>
# Held-out results, ground and 3D (goal frames), with the camera's ceiling
uv run --no-sync python -m backend.vision.evaluation hybrid --split test --report report.json
```

The validation comparisons above came from scripts that ran the same `camera_for_hybrid` code on the validation frames' cached detector outputs and hybrid fits, with `CameraSettings` varied. Caching was done for speed; the code path is the one in the package.
