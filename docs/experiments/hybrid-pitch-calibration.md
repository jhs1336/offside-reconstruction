# Hybrid automatic pitch calibration

**Date:** 2026-11-22
**Scope:** Phase 5B, third of three steps towards automatic pitch detection: (1) classical candidate detection ([write-up](classical-pitch-marking-detection.md)), (2) a learned model of semantic pitch markings ([write-up](learned-semantic-pitch-markings.md)), (3) a hybrid of the two. This document covers step 3: classical image processing finds the lines, the learned model says what they are, and both feed one calibration fit.
**Code:** [`backend/vision/calibration/hybrid_calibration`](../../backend/vision/calibration/hybrid_calibration); benchmark in [`backend/vision/evaluation`](../../backend/vision/evaluation) (`hybrid_benchmark.py`, `reference_calibration.py`, additions to `semantic_metrics.py`).
**Status:** implemented and tested, and since step 4 used by the app's Calibration view, where a user can correct it by clicking landmarks (see [In the app](#in-the-app-step-4)). Manual calibration is unchanged and still available. It uses the step-2 weights, which are not committed. Since then the calibration also recovers the full camera ([camera model](camera-model.md)) and can be turned end for end ([correspondence matching](correspondence-matching.md)).

## Question

Can the two detectors be combined into an automatic calibration that is accurate enough to rely on, and that knows when it is not, so that a user who is not an expert can take its result or be told to check it?

## How it works

1. **Candidates (classical).** The step-1 detector's sub-pixel centreline points of thin bright lines (after texture suppression) are where paint is. They are merged on a 3 px grid (`evidence.py`).
2. **Names (learned).** Every merged point takes the bilinear value of each of the network's 26 line heatmaps at its position. A point may carry several names, at junctions for example; the fit decides between them. The network's decoded landmarks and lines are kept as extra, lower-weight evidence.
3. **Starting guesses** (`hypotheses.py`). Up to four are made:
   - `network`: the network's landmarks and line crossings through the manual-calibration solver, which is exactly step 2's calibration.
   - `refined`: the same, after each named straight line is refitted to its classical points and the landmarks on such lines are moved to their crossings.
   - `lines`: one direct linear fit to points *and* lines (a line gives two equations, as a point does), for views with fewer than four points.
   - `circle`: for midfield views that show the centre circle, the halfway line and a touchline but no four landmarks. Pole and polar are preserved by homographies, so this works:
     - the halfway line's crossings with the circle's image, plus the touchline's crossing, fix the image of the centre spot;
     - the polar of that point gives the horizon;
     - the tangents from the halfway direction's vanishing point give the circle's left and right points.
4. **Fit** (`fit.py`). Iterative closest point with names, in three rounds with gates of 12, 6 and 3 px at 960 px wide:
   - **Assign.** Each point goes to the nearest template marking among those it is named as, the left-right mirror name included. It must be inside the gate, within the marking's extent, and running in the marking's direction.
   - **Refine.** Robust (Cauchy) least squares refines the model on:
     - perpendicular pixel distances to straight markings;
     - first-order pixel distances to circles and arcs;
     - the network's landmarks (σ 3 px);
     - points sampled along the network's own line, for markings the classical detector barely sees (σ 3 px).
   - **The model** has three parts:
     - a homography, in a normalised chart;
     - one radial lens coefficient *k* (the division model, see `lens.py`), with prior σ 0.05 and \|*k*\| ≤ 0.15;
     - the pitch length and width, with priors of σ 4 m and 3 m around the given size.
   - **Choosing the start.** Every start runs the first round. The one most evidence agrees with is carried through the rest: supporting points, plus a bonus per network landmark on the projection, minus a penalty per confident one far from it.
5. **Self-checks and rating** (`verify.py`, `calibrator.rate`). None of these use ground truth:
   - **Support:** points on their named marking, and how many distinct markings are seen.
   - **Uncertainty:** the fit's covariance, propagated to where the visible pitch lands in the image (90th percentile, px).
   - **Agreement:** with the network's confident landmarks and lines.
   - **Camera plausibility:**
     - the focal length and camera position implied by the homography, assuming square pixels and a centred principal point;
     - how far the homography is from one a real camera makes;
     - whether the camera is above the pitch.
   - **Rating:** `high`, `medium` or `low`, with every reason it is not higher given as a warning.
6. **Output** (`models.py`), a `HybridCalibration`:
   - homographies, the lens coefficient, and the pitch size (with a flag for whether it was measured);
   - the camera estimate, quality figures, and per-marking evidence;
   - the template drawn through the calibration (lens included), and the landmarks in frame;
   - warnings and timings.

   `pitch_to_image` and `image_to_pitch` apply the full model.

The package uses the classical and semantic packages unchanged, apart from one refactor of the semantic detector: `decode()` was split out of `detect_batch()` so the hybrid runs the network once.

## Data and protocol

- **Frames and splits:** SoccerNet Camera Calibration, as in steps 1 and 2.
  - Everything here was designed and tuned on the 22 **validation** matches (1,159 frames). The network never trained on them.
  - Final results are on the 69 held-out **test** matches (3,458 frames), run once at the end through `python -m backend.vision.evaluation hybrid`.
- **Metric:** step 2's calibration score (`semantic_metrics.CalibrationScore`), extended to calibrations with a lens. An annotated ground marking is correct at *t* px when all its annotated points lie within *t* px of the projected template marking of the same name. Reported:
  - the share of all annotated markings correct, over all frames (a frame without a calibration gets none right);
  - the share of frames with *every* marking within *t*.
- **Strict and symmetric.** A view that shows neither the far touchline nor the halfway line cannot tell the pitch from the same pitch turned end for end. *Symmetric* scoring accepts either, as SoccerNet's own benchmark does; *strict* does not.
- **Ceiling.** SoccerNet annotations carry clicking error, so no calibration scores 100%. `reference_calibration.annotation_fit` fits the hybrid's own model (homography, lens, pitch size) directly to each frame's annotated points. Scored with the same metric, it is what this model reaches with perfect detection and naming.
  - Only the annotated points are used, not the chords between them. Most straight lines are annotated by their two ends, and on a lens-bent line the chord is off the paint.
  - An earlier comparison against a reference fitted to dense chord samples was dropped for this reason: it rewarded ignoring the lens.

## What the analysis found

### The lens matters more than anything else

A homography fitted directly to the annotations (150 validation frames) puts 84.0% of markings within 5 px. Adding one radial lens coefficient raises that to 90.4%, and the frames with every marking within 5 px from 32.7% to 50.0%. Free pitch length and width add about 2 points on top.

The hybrid shows the same: on 300 validation frames, the lens took markings within 5 px (fitted frames) from 81.2% to 88.3%. The median frame's worst marking went from 7.3 to 4.7 px. Broadcast cameras measure *k* ≈ 0.03 (test, high-confidence frames: 5th–95th percentile 0.006–0.053). That is mild pincushion, a few pixels at the frame edges, which no homography can follow.

### Design comparison (validation, all 1,159 frames)

Each row changes one thing in the final pipeline:

Scored strictly:
- *Markings within 5 px* is the share of all annotated markings, over every frame.
- *Calibrated frames only* counts only the frames that got a calibration.
- *Median worst* is the median, over calibrated frames, of each frame's worst marking.

| Pipeline | Frames calibrated | Markings within 5 px | Calibrated frames only: within 5 / 10 px | Frames with every marking within 10 px | Median worst |
|---|---|---|---|---|---|
| Network alone (step 2) | 78.9% | 64.0% | 74.0% / 86.0% | 38.2% | 10.2 px |
| **Final hybrid** | **87.7%** | **76.1%** | **82.1% / 88.9%** | **63.6%** | **5.4 px** |
| No lens coefficient | 87.1% | 69.7% | 75.4% / 87.4% | 57.2% | 7.6 px |
| Pitch size fixed | 87.7% | 75.7% | 81.5% / 88.7% | 63.9% | 5.5 px |
| Homography only (no lens, size fixed) | 87.6% | 69.2% | 74.6% / 86.6% | 55.3% | 7.9 px |
| Network start only | 78.3% | 74.1% | 86.2% / 93.2% | 61.3% | 4.9 px |
| No circle start | 87.2% | 75.9% | 82.3% / 89.1% | 63.5% | 5.4 px |
| No mirrored names | 87.1% | 76.1% | 82.5% / 89.3% | 63.6% | 5.3 px |

- **Classical points with names.** These are worth most of the gain over step 2. Even with a plain homography (no lens, size fixed), the hybrid raises markings within 5 px from 64.0% to 69.2% and calibrates 8.7% more frames. The median frame's worst marking falls from 10.2 to 7.9 px.
- **The lens** adds 6–7 points of markings within 5 px.
- **The extra starts** (`refined`, `lines`, `circle`) calibrate 9.4% more frames. Those frames are harder, which is why *calibrated frames only* looks better for the network start alone: it leaves them out.
- **The circle start** adds 0.5% of frames on SoccerNet, where midfield views are rare. It is what calibrates the midfield incident frames below.
- **Measuring the pitch size and allowing mirrored names** each change the results by under a point. Both are kept: grounds do differ in size, and mirrored names calibrate a few more frames.

- **Settings.** Gates, robust scale, semantic threshold and sigmas all moved the results by under a point (eight variants tried). The fit is not sensitive to them.
- **Choosing the start after one round,** instead of fully refining every start, lost nothing (78.5% within 5 px either way) and cut the fit time by about a quarter.

### Two traps in the uncertainty

The uncertainty figure decides most ratings, so it has to mean what it says:

- **Pitch length and the homography trade off exactly in a view of the right-hand end.**
  - A longer pitch moves every pitch coordinate there, while the visible markings stay put.
  - With the size marginalised, those views reported 78 px of uncertainty although the fit was excellent (incident frames).
  - The uncertainty is now computed with the size held at its estimate. That is the uncertainty of where the visible markings are.
- **A pseudo-inverse of the information matrix gives zero variance in directions the evidence leaves free.**
  - An under-determined fit would then look certain.
  - The covariance now floors the information's eigenvalues instead, so free directions show as huge uncertainty.
  - A test covers this: two parallel lines only.

### Rating rules (tuned on validation)

`high` requires all of:
- uncertainty ≤ 1.5 px (90th percentile over the visible pitch, at 960 px wide);
- at least 4 markings seen;
- at least 80% agreement with the network's landmarks and lines, and no confident landmark far off;
- \|*k*\| ≤ 0.1;
- an axis-angle error ≤ 10°.

`medium` relaxes these:
- uncertainty ≤ 3 px;
- at least 3 markings;
- 60% agreement;
- at most one contradicting landmark;
- axis angle ≤ 20°.

The camera must be above the pitch for either. The axis-angle check is loose on purpose: it measures perspective, which telephoto views have little of. The project's own incident frames (focal length about 4,200 px at 1280 wide) fail a 5° limit despite fitting perfectly.

On validation:

| Confidence | Frames | Markings within 5 / 10 px | Frames with every marking within 10 / 20 px | Ceiling on the same frames (10 px) |
|---|---|---|---|---|
| high | 48.7% | 93.6% / 98.8% | 91.0% / 94.9% | 88.5% |
| medium | 19.2% | 85.8% / 95.7% | 74.4% / 91.0% | 81.6% |
| low | 19.7% | 54.1% / 63.3% | 34.6% / 45.6% | 50.4% |
| none | 12.3% | | | |

(Symmetric scoring.) On high-confidence frames the hybrid scores as well as the fit to the annotations themselves, so what remains there is annotation error, not calibration error.

**Audit of the high-confidence "failures".** 29 validation frames rated high have a marking more than 20 px from its annotation.
- In 26 of them the fit to the annotations misses by more than 20 px too: the annotation is inconsistent with the rest of the frame.
- The other three have no ceiling fit at all.

Nine of the 29 were inspected by eye, overlaying annotation and calibration, including those three. In all nine, the calibration lies on every painted line. The disagreement is naming:
- annotations naming the whole frame as the other end, as if seen from the opposite touchline;
- one marking given the wrong name (a penalty-area edge annotated as the touchline, for example).

## Final results (held-out test, 3,458 frames)

Run once with `python -m backend.vision.evaluation hybrid --split test`. Shares are of all annotated markings, over all frames:

| Calibration | Frames calibrated | Markings within 5 / 10 / 20 px | Frames with every marking within 5 / 10 px |
|---|---|---|---|
| **Hybrid** | **86.1%** | **75.4% / 82.6% / 84.2%** | **33.8% / 63.0%** |
| Network alone (step 2) | 77.5% | 64.0% / 74.6% / 79.5% | 13.1% / 38.8% |
| Ceiling (fit to the annotations) | 81.2% | 81.0% / 86.2% / 87.3% | 46.7% / 68.7% |

That is strict scoring. Symmetric scoring gives 78.1% / 85.5% / 87.2% for the hybrid and 66.0% / 76.9% / 81.9% for the network.

- **The hybrid calibrates more frames than the ceiling.** The ceiling is fitted only where the annotated points pin the model down: a start (four annotated landmarks, or another calibration) and at least eight equations. Many frames have just two or three two-point lines. The hybrid also uses the full length of every painted line, the centre circle and the network's landmarks.
- **Accuracy on frames all three calibrate (2,616 frames).** The median frame's worst marking is:
  - 9.5 px for the network alone;
  - 5.4 px for the hybrid;
  - 4.4 px for the ceiling.

  Every marking is within 10 px in 52.7%, 82.8% and 85.6% of those frames respectively.

**By confidence** (symmetric):

| Confidence | Frames | Markings within 5 / 10 / 20 px | Frames with every marking within 10 / 20 px | Ceiling on the same frames (10 px) |
|---|---|---|---|---|
| high | 47.5% | 91.9% / 98.6% / 99.3% | 89.6% / 95.0% | 88.1% |
| medium | 20.9% | 86.5% / 96.5% / 99.2% | 77.5% / 94.5% | 81.7% |
| low | 17.7% | 57.4% / 67.5% / 72.1% | 37.4% / 48.1% | 48.1% |
| none | 13.9% | | | |

The test results match validation, so the rules were not fitted to noise. Nearly half of all frames are rated high, and on those the calibration is as good as the annotations can show: the median frame's worst marking is 4.8 px.

**Pitch size.** The width was measured on 79% of calibrated frames, with 5th–95th percentile 66.2–70.9 m. The length is rarely visible enough to measure and stays at the given 105 m.

**Speed.** On this laptop's CPU (Core Ultra 5 226V), one 1280×720 frame at a time, the incident frames took 0.54–0.87 s each:
- the network 30–95 ms, after a first call of about 2.5 s that warms it up;
- classical detection 210–280 ms;
- fitting and checking 170–505 ms.

In the benchmark, with five worker processes sharing the CPU, the medians were classical 276 ms and fit 474 ms per frame.

## The project's incident frames

The five Leicester–Arsenal frames (1280×720), run with the command line on the CPU:

| Frame | View | Confidence | Start | Markings seen | Uncertainty | Lens *k* |
|---|---|---|---|---|---|---|
| `inc_31478…` | penalty area | high | lines | 8 | 1.6 px | 0.020 |
| `inc_db1ea…` | penalty area | high | network | 9 | 1.2 px | 0.015 |
| `inc_dea01…` | penalty area | high | lines | 8 | 1.6 px | 0.020 |
| `inc_28c7a…` | midfield | medium | circle | 3 | 1.3 px | 0.039 |
| `inc_9c319…` | midfield | medium | circle | 3 | 2.1 px | 0.049 |

- **Penalty-area views.** The drawn template lies on every painted line, near and far.
- **Midfield views.** These are the two frames step 2 could not calibrate: the circle, halfway line and touchline gave fewer than four landmarks. The circle start calibrates both, with the template on the painted circle, halfway line and touchline. They are rated medium because three markings are few, and because the network also named one false line far off.
- **Consistency.** The five frames come from one broadcast camera, and their independent calibrations agree on where it is:
  - x = 53.4–54.2 m along the pitch (the halfway line is at 52.5 m);
  - 26–34 m behind the near touchline;
  - 12.3–14.4 m above the pitch.
- **Against the user's manual calibrations.** Two of the frames have one, made with the manual tool.
  - At the clicked landmarks, the hybrid and the clicks differ by a median of 3.9 px at 1280×720, about 2.9 px at SoccerNet's 960 px. The largest differences are 9–11 px.
  - The manual fits themselves have 1.4–1.7 px RMS residuals, and one rejected 3 of its 10 clicks as outliers.
  - Zoomed to 8×, the large differences are in two places:
    - Penalty-arc crossings. The arc meets the penalty-area edge at a shallow angle, so the fitted arc's offset of about 2.5 px from the paint moves the crossing about 9 px along the edge.
    - The near (bottom-left) end of the frame, where the painted lines are widest. There the penalty-area corner, the goal-post base and the goal-area corner on the goal line differ by 5–11 px along the lines, and the fitted lines sit 1–2 px off the centre of the paint. Which of the two is closer to the true point is hard to say at this resolution.
  - Elsewhere both lie on the paint.

## Known limitations

- **Unusual cameras** mostly get no calibration or a low rating: goal-mounted fisheye cameras, ground-level and close-up shots, and reverse angles. The network rarely names their lines, and the one-coefficient lens model cannot follow a fisheye.
- **Which end.** Behind-the-goal views cannot tell the left goal from the right. The result warns when the estimated camera is behind a goal line. The user can fix it with *Swap ends*, and other frames of the same camera now choose the end automatically ([correspondence matching](correspondence-matching.md)).
- **Lens model.** One coefficient, centred in the frame. Close to the frame edges at 1280×720, fitted lines can sit 1–2 px off the centre of wide painted lines.
- **Penalty-arc crossings** depend on the arc, which meets the penalty-area edge at a shallow angle. A small offset of the arc moves the crossing by several pixels along the edge. The other landmarks are fixed by straight lines and are more precise.
- **Goal posts** are not used by this fit: they stand above the ground. The template's goal-post landmarks are the posts' inner edges on the goal line. The [camera model](camera-model.md) uses the posts and crossbars.
- **Ground truth.** Annotation error of a few pixels limits what can be measured. Below about 5 px the comparison is between two imprecise references. The manual-click comparison on the incident frames is the same kind of check.

## In the app (step 4)

**What the user sees.** The Calibration view has a **Calibrate automatically** option above the incident list. It is ticked by default and marked *Recommended*; a quieter line says the result can still be adjusted by hand. Opening an incident that has no saved calibration then:

- calibrates the frame and draws the template over it, lens included, with rings where it puts each landmark;
- shows the rating as *High*, *Medium* or *Low confidence*, with what to do in each case, followed by the warnings: every reason the rating is not higher.

Every rating can be saved after the user has looked at the lines; the low-confidence text says not to rely on it without checking. When nothing is found, or the model is not installed, the view says so and offers manual calibration. An incident with a saved calibration opens as it was saved, by either method. Unticking the option, or *Calibrate manually instead*, gives the manual calibration of before, unchanged.

**Corrections.** If a line is off, the user picks a landmark on it, on the diagram or in the list, and clicks where that landmark really is. The frame is refitted with each click as a constraint (`fit.Corrections`):

- **A plain, not robust, residual.** Each click gets σ 0.5 px at 960 px wide, outside the Cauchy loss, so it is never discarded as an outlier. The painted lines keep their robust loss and fix the rest of the model.
- **A new start.** With four or more clicks, the homography through them is added as a start (`corrections_hypothesis`). Clicks can then replace a wrong fit, not only bend it.
- **Choosing the start.** The start whose fit lands on the most clicks wins; the evidence score decides between equals.
- **A missed click is reported.** When the fit misses a click by more than 3 px (at 960 px wide), because the painted lines near it or the other clicks disagree, the user gets a warning naming the landmark. The rating is capped at medium past 5 px and set to low past 15 px.

Why not seed the manual editor with the automatic result's landmarks instead? Those points all agree with each other, so the manual solver's RANSAC would reject a single corrected point as an outlier. The user would have to move many points to fix one error. A plain homography would also lose the lens.

Checked on synthetic frames (`tests/unit/test_hybrid_calibration.py`):

- **One click fixes what the lines cannot show.** In a 65 m-wide pitch with no touchline detected, the fit keeps the prior 68 m and puts the corner about 10 px off. One click on the corner brings every landmark within 0.5 px and measures the width as 65 m.
- **Four clicks replace a wrong fit.** With every network landmark 70 px off, four clicks give a fit within 0.5 px. It is rated low, because the network still disagrees.
- **A click against clear painted lines is reported, not followed.** A click 8 px from a well-observed corner moves the fit under 3 px, warns, and caps the rating at medium. One 25 px off is rated low. An exact click changes nothing.

On the incident frames, a click 3 px from where the fit put a landmark gives:

- on a touchline corner at the frame edge, with little evidence nearby, a fit that follows to within 0.7 px;
- on the midfield frames' halfway-line crossings, a fit that stays with the paint, 2.5 px from the click.

**Drawn lines as corrections (added later).** A user can also draw over the visible stretch of a straight painted line (the manual line tool's lines, same names). Each of the two drawn ends gets a plain residual, its perpendicular distance from the painted line through the model, with the clicks' σ, so a line fixes where its painted line runs but not where it ends. Lines count like clicks toward the four of the corrections start (a direct linear fit to clicks and lines together, `line_solver.linear_homography`), toward choosing the start, and in the warnings (`line_corrections`, "misses your line"). The camera fit takes them too (`LineClick`). Saved automatic calibrations keep them as `lines`.

Checked on synthetic frames: drawing over the stretch of a touchline in view (its corner out of the frame) fixes the 65 m-wide pitch above as the corner click did. Four lines (two each way) replace a wrong fit. A line 8 or 25 px off clear paint is reported, not followed, and the rating is capped the same way.

Measured:

- **The hp Veo frames** (youth game on an American football field, where the network finds too little): the automatic fit fails on all three frames that have the user's manual lines. The same lines as corrections give a fit on two of them. Scored at the user's clicked points, which the fit never sees, with the width entered (59.4 m): inc_8322 gets a median of 9.3 px at 1920 wide, against 18.6 px for a manual fit to the same 5 lines alone. inc_4cb6 gets 27.6 px from 3 lines. Both are rated low, rightly. Without the width they are 34 and 80 px.
- **SoccerNet dev, a simulated user** (657 frames, 3 per match). The automatic fit was right on 225 frames and wrong on 395. A simulated user corrected each wrong frame with its worst-fitting annotated straight line (its two annotated ends, 1 px noise), and the frame was scored on the annotations it did not use. Across all 395 frames, both lines and clicks made the held-out markings worse on average. The worst-fitting annotation is often itself mislabelled or imprecise, so correcting towards it does harm; this hits the clicks as much as the lines. On the 52 wrong frames whose annotations are self-consistent (a homography fitted to all of them reproduces each within 4 px), the corrections help a little: every held-out marking within 5 px went from 38 to 40 frames with one line (3 fixed, 1 made wrong), from 42 to 44 with two lines (none made wrong), and from 14 to 18 with one click (none made wrong). Broadcast frames rarely need it; it is for views where no corner is in sight or the network fails.

**Storage.** `calibration.json` is now schema version 2. For both methods it carries `homography_pitch_to_image`, `homography_image_to_pitch` and `lens_k`; manual calibrations have `lens_k = 0`. An automatic calibration also stores:

- the corrections, as `points`;
- the pitch size the fit settled on;
- the rating and checks, as `automatic`.

Version 1 files are upgraded when read. `hybrid_calibration.models.map_pitch_to_image` and `map_image_to_pitch` apply any stored calibration, lens included; later steps must map positions through them, or apply `lens_k` the same way.

Since the camera model, files are schema version 3: both methods also store the camera (`camera`), and versions 1 and 2 are read without one ([camera model](camera-model.md#in-the-app)).

**Speed** (Intel Core Ultra 5 226V laptop, XPU build of PyTorch, incident frames at 1280×720):

| Step | Time |
| --- | --- |
| Loading the model and its first network pass | about 10–12 s, once per backend run |
| Each new frame, after that | about 1–1.5 s |
| Each refit after a correction | 0.3–1.2 s |

The app hides the load. It asks the backend to load the model in the background when it opens, and keeps the detectors' output for the last eight frames, so a correction only refits.

**API.**

| Route | Purpose |
| --- | --- |
| `GET /api/calibration/automatic` | Whether automatic calibration can run here |
| `POST /api/calibration/automatic/warm-up` | Start loading the model in the background |
| `POST /api/incidents/{id}/calibration/automatic` | Calibrate the stored frame, through `points` (the corrections) if given; nothing is saved |
| `PUT /api/incidents/{id}/calibration` | Save, with `"method": "automatic"` or the default `"manual_correspondences"`. The server fits again itself, so a client cannot store an arbitrary matrix |

**Not done yet.**

- The pitch size cannot be entered in the UI. Automatic calibration starts from 105 × 68 m and measures the size where the view allows; manual calibration uses 105 × 68 m, as before.
## Reproduce

```powershell
# Calibrate frames (overlay and JSON)
uv run --no-sync python -m backend.vision.calibration.hybrid_calibration data/incidents/<id>/frame.png --json --out <dir>
# Held-out results: hybrid, network alone and ceiling, by confidence (about 25 min on the CPU)
uv run --no-sync python -m backend.vision.evaluation hybrid --split test --report report.json
```

The validation analyses above came from scripts that ran the same `fit_frame`, `describe` and `rate` code on the network's and the classical detector's cached outputs for the validation frames. Caching was done for speed; the code path is the one in the package.

## Versions

Python 3.11.9, PyTorch 2.15.0 (CPU build), torchvision 0.29.2, OpenCV 5.0.0, NumPy 2.4.6, SciPy 1.17.1. Run on an Intel Core Ultra 5 226V laptop, Windows 11.
