# Calibration validation and automatic acceptance

**Date:** 2026-11-25
**Scope:** checking every calibration against its frame, showing the check, and deciding from experiment when an automatic calibration may be used without a person looking at it.
**Code:**
- [`backend/vision/calibration/validation`](../../backend/vision/calibration/validation):
  - `measure.py`: the measurements;
  - `acceptance.py`: the rule and its measured reliability;
  - `overlay.py`: the debug image;
  - `validate.py`: putting them together;
  - `__main__.py`: the command line.
- [`backend/vision/evaluation/acceptance.py`](../../backend/vision/evaluation/acceptance.py): the experiment. The benchmark records its inputs (`hybrid_benchmark.py`).
- API: [`backend/api/calibration_validation.py`](../../backend/api/calibration_validation.py) and the routes in `backend/api/calibration.py`.
- UI: `apps/web/src/calibration/ValidationPanel.tsx`, `CalibrationOverlay.tsx` (the layers) and `CalibrationEditor.tsx`.

**Status:** implemented and tested.
- **Thresholds:** set on the validation matches with a 2% target, then tested once on held-out matches.
- **Held-out result:** the accepted calibrations were wrong 2.08% of the time (95% interval 1.41–2.95%), so the 2% bound is not confirmed. 29 of the 30 wrong ones miss by 10–17.5 px. Details below.

## Question

Every calibration, automatic or manual, should come with a visual check and numbers: what was detected, what the calibration predicts, and how far apart they are. When may an automatic calibration be accepted without a person checking it? The thresholds must come from experiment, not be picked and assumed reliable. When confidence is not enough the user must be able to correct the calibration, and manual correction must work even when automatic detection fails.

## What every calibration now carries

`CalibrationValidation` (`validation/models.py`) measures a calibration against what the detectors found in the frame. It does not care how the calibration was made: it takes a mapping (`distort(H [x, z, 1])` with the lens and pitch size, and the camera if any) and the detections.

| Measurement | Against | Needs the network |
|---|---|---|
| **Landmark reprojection** | the network's confident landmarks (≥ 0.5) against where the calibration puts the same landmark | yes |
| **Click reprojection** | the user's points (corrections or manual correspondences) against the calibration; goal-frame points through the camera | no |
| **Named line residuals** | classical line points the network names as a marking (≥ 0.5) against that marking, or its left-right twin if the fit used a mirrored name; per marking and overall | yes |
| **Any-line residuals** | every classical line point on the grass against the *nearest* predicted marking, whatever its name; the share within 3 px (at 960 wide) is the *explained share* | no |
| **Predicted coverage** | the share of predicted paint, inside the frame and on the grass, with detected paint within 3 px. A calibration that puts lines where there are none scores low even if every detection lies on some line | no |
| **Fit uncertainty** | the automatic fit's own one-sigma image uncertainty, 90th percentile over the visible pitch | automatic only |

Distances are measured exactly, in the real (distorted) image, to the predicted markings drawn as dense polylines.

Without the network, the classical detector alone supplies line points (`classical_detections`). A manual calibration can therefore still be checked against the painted lines when the model is not installed, or when automatic calibration found nothing.

### The visual check

Both the debug image (`overlay.py`, saved as `calibration_debug.png` next to `calibration.json`) and the UI's overlay draw the same layers:

- **Detected field lines:** the classical segments. Paint farther than 10 px from every predicted line is drawn as dots: players, adverts, or a misplaced line.
- **Predicted field lines:** the template through the calibration, with the goal frames through the camera.
- **Known pitch landmarks:** where the calibration puts them (rings), and the landmarks the network found (crosses).
- **Reprojected world coordinates:** the pitch grid every 5 m, labelled `x,z` every 10 m. In the UI the cursor also shows the pitch position under it.
- **Calibration residuals:** a vector from each detected landmark, named line point or click to where the calibration puts it, coloured by length.
- **Numbers:** the decision and its reason, reprojection error (n, RMS, median, p90, max) for landmarks, named and all line points and clicks, the explained share, the coverage, and the fit uncertainty.

## When to accept automatically: the experiment

### Data and what "wrong" means

The benchmark (`python -m backend.vision.evaluation hybrid`) now records, for every frame, the validation features and every annotated marking's error under the calibration, under the same calibration turned end for end, and under the *ceiling* (the model fitted to the frame's own annotations).

- **Selection split:** `val`, the 1,159 frames of the dev matches the semantic network never trained on (its own validation matches).
- **Held-out split:** `test`, 3,458 frames of matches no part of the system was tuned on. It was scored once, with the rule frozen.

SoccerNet annotations are hand-clicked, and some disagree with any pitch: markings are misnamed, or points sit off the paint. Judging a calibration against them would count those as calibration errors. So:

- A marking **judges** a calibration only when the ceiling fits it to within **5 px**. The annotation then agrees with the pitch model.
- A frame needs at least **two** judging markings. Accepted frames that cannot be judged are reported, not counted as right, and were inspected by eye (below).
- A calibration is **wrong** when some judging marking is more than **10 px** from where the calibration puts it, at 960 px wide. This is SoccerNet's middle tolerance.
- **Geometry** errors allow the pitch turned end for end, as SoccerNet's own benchmark does. **Strict** errors do not. The rule is chosen on geometry. Strict is reported, and choosing on strict gives the same rule.

### Choosing the rule

A rule is a conjunction of thresholds on the features:

- automatic confidence ∈ {high} or {high, medium};
- fit uncertainty, worst landmark error, named line p90, explained share and coverage, each from a grid of values or unused;
- optionally, the camera beside the pitch.

That gives 36,288 rules. A missing feature fails its check: the experiment cannot vouch for what it did not measure.

The target is a bound on risk, not on a measurement. Among the rules whose **one-sided 95% Clopper-Pearson upper bound** on their share of wrong acceptances is at most the target, the one accepting the most frames is kept. Among those within 2% of that coverage, the one with the fewest checks wins. The bound penalises rules that look clean only because they accept few frames.

### Results on the selection split (val)

Of 1,159 frames, 1,014 were calibrated and 919 can be judged; 96 of those are wrong.

Best coverage reachable for each target, 95% upper bound on the wrong share:

| Target | Accepted | Wrong / judged | Rule |
|---|---|---|---|
| ≤ 0.5% | 0 | – | none possible with this many frames |
| ≤ 1% | 306 (26.4%) | 0 / 304 | high, uncertainty ≤ 1.25 px, worst landmark ≤ 5 px |
| **≤ 2%** | **477 (41.2%)** | **4 / 473** | **high, uncertainty ≤ 1.25 px, worst landmark ≤ 12 px** |
| ≤ 3% | 608 (52.5%) | 9 / 604 | high or medium, worst landmark ≤ 8 px |
| ≤ 5% | 699 (60.3%) | 22 / 693 | high or medium, worst landmark ≤ 12 px |
| ≤ 10% | 786 (67.8%) | 47 / 778 | high or medium |

Against the existing ratings, on the same split:

| Accepting | Accepted | Wrong (geometry) | Wrong (strict) |
|---|---|---|---|
| confidence high | 559 (48.2%) | 13 / 554 = 2.35% [1.26, 3.98] | 23 |
| confidence high or medium | 786 (67.8%) | 47 / 778 = 6.04% [4.47, 7.95] | 61 |
| high + uncertainty ≤ 1.25 px only | 513 (44.3%) | 7 / 508 = 1.38% | 17 |
| high + worst landmark ≤ 12 px only | 521 (45.0%) | 9 / 517 = 1.74% | 9 |
| **chosen rule** | **477 (41.2%)** | **4 / 473 = 0.85% [0.23, 2.15]** | **4** |

What each feature tells, on the val frames that can be judged (wrong share below / above the feature's median):

| Feature | Median | Below | Above |
|---|---|---|---|
| fit uncertainty | 0.87 px | 3.7% | 17.2% |
| worst landmark error | 4.9 px | 1.6% | 15.7% |
| named line p90 | 0.99 px | 3.9% | 16.4% |
| explained share | 0.62 | 12.8% | 8.1% |
| coverage | 0.87 | 17.8% | 3.1% |

**Findings:**

- The fit's own confidence of high is not enough on its own: 2.35% of those frames were wrong, and 23 had the ends swapped.
- **The landmark check removes the end-for-end errors.** Landmarks are named per end, so a calibration turned the wrong way has its landmarks far from the network's. Strict errors among accepted frames fall from 23 to 4.
- **The uncertainty check removes loose fits.**
- Line residuals, explained share and coverage separate right from wrong too, but add nothing once those two checks are made. The parsimony rule drops them. They stay in the validation as numbers for people to read, and as advice on manual calibrations.
- The 4 wrong acceptances are near misses, not gross failures. In each, one marking is 10.1–13.6 px off (three times the goal line at the frame edge, once a penalty arc), and every other marking is within about 5 px.
- The 4 accepted val frames that the annotations cannot judge (05426, 07457, 13508, 13693) were checked by eye on their debug images: all four calibrations sit on the painted lines.

**The rule:** at the 2% target (`TARGET_WRONG_RATE`), accept when the automatic confidence is high, the fit uncertainty is at most 1.25 px and every confident network landmark is within 12 px of the calibration (pixels at 960 wide, scaled to the frame). This is `DEFAULT_RULE`. A frame where the network found no landmark is never accepted automatically.

### Held-out test

The rule was frozen before the test split was scored, and it was scored once (`data/reports/validation-acceptance.json`). Of 3,458 frames, 471 got no automatic calibration.

| Decision | Frames | Wrong / judged (geometry, 10 px) | 95% interval | Strict |
|---|---|---|---|---|
| accepted | 1,453 (42.0%) | 30 / 1,443 = **2.08%** | 1.41–2.95% | 44 = 3.05% |
| needs review | 1,534 (44.4%) | 240 / 1,280 = 18.75% | 16.65–21.00% | 297 = 23.20% |

Accepted frames by tolerance (wrong share among the judged ones):

| Tolerance | val, geometry | test, geometry | test, strict |
|---|---|---|---|
| 5 px | 23.5% | 33.5% | 34.4% |
| 10 px | 0.85% | 2.08% | 3.05% |
| 20 px | 0 / 473 | 1 / 1,443 (0.07%) | 15 (1.04%) |

At 5 px the annotations themselves are the limit: a marking judges a calibration only when the model fits its annotation within 5 px.

**The 2% target is not confirmed on held-out matches.**
- **The bound does not hold.** The accepted wrong share is 2.08%, about at the target, but its upper bound is 2.95%, and the target was a bound, not an estimate. The selection split's 0.85% was optimistic. It comes from picking the best of many rules on 919 judged frames, and from match-to-match variation; neither shows in a bound computed after selection.
- **The rule still does what it is for.** It accepts the same share of frames as on val (42%), and keeps the wrong share well below the 18.75% of the frames it sends to review.

What the test errors are:

- **29 of the 30 geometry errors are near misses.** One marking is 10–17.5 px off, and the others are within about 5 px. Almost half are the far touchline at the top of the frame, where one pixel covers the most pitch and the lens bends most.
- **The one gross failure is not one.** On 06034 the annotation names the right-hand penalty area "left". Its debug image shows the calibration on the paint.
- **The 14 extra strict errors are end conventions.** Examples are 12864 and 10282: frames whose left/right labels disagree with the main-camera convention the calibration uses (the camera beyond the near touchline). Seen from the other side of the ground, the image alone cannot tell, and four come from one match. In the app, other frames of the same video and the *Swap ends* button decide the ends.

**What the app reports.**
- An accepted calibration is shown with the held-out figure: on 1,443 frames, 2.1% (1.4–3.0%) wrong.
- A calibration sent to review is shown with 18.8% wrong.
- These figures are measured, not the target (`RELIABILITY`).

A stricter rule is available from the same selection. The 1% target accepted 26% of val frames with none wrong, keeping a worst landmark of 5 px instead of 12. It was not scored on test: choosing between rules on test would leave no held-out estimate. Adopting it, or another target, needs either new held-out matches or the remaining options below.

**If 2% at 10 px is not enough**, the options in order of cost:
1. Re-run the selection with a stricter target (`--target 0.01`) and accept less.
2. Choose by cross-validation over val and test together, grouped by match. That uses all 4,617 frames, at the price of a fresh held-out split.
3. Add a check aimed at the far touchline, the commonest near miss.

## How the app uses it

- **Automatic, no corrections:** the rule decides.
  - *Accepted automatically:* the panel shows the held-out reliability of that decision.
  - *Needs your review:* the panel gives the reasons. *Correct it* selects the landmark the network found farthest from the calibration. *Calibrate manually* switches method.
  - *No calibration* (nothing found): the panel offers manual calibration.
- **Automatic with corrections, or manual:** a person placed points, so the rule, which was tuned without them, only advises (`basis: "user"`). Checks that could not be measured are left out: a manual fit has no fit uncertainty, and without the model there are no landmarks. The user decides by saving.
- **Manual fits are validated too.** `POST /api/incidents/{id}/calibration/solve` fits for the stored frame and checks the fit against its detected lines: both detectors when the model is installed, the classical detector alone when not. Manual calibration therefore works, and is checked, even when automatic detection fails or is unavailable.
- **Saving** stores the validation (without its overlay) in `calibration.json`, schema version 4 (version 3 records are read with no validation), and writes `calibration_debug.png`, served at `GET /api/incidents/{id}/calibration/debug.png`.

Command line, for any frame:

```powershell
uv run --no-sync python -m backend.vision.calibration.validation frame.png [--points clicks.json [--manual]] [--at U,V]
```

It prints:
- the pitch-plane mapping (homography and lens);
- the camera;
- the field coordinates of image points;
- the decision with its held-out reliability;
- the reprojection errors.

It writes `<name>.validation.png` and `.validation.json`.

Reproduce the experiment:

```powershell
uv run --no-sync python -m backend.vision.evaluation hybrid --split val --report data/reports/validation-val.json
uv run --no-sync python -m backend.vision.evaluation hybrid --split test --report data/reports/validation-test.json
uv run --no-sync python -m backend.vision.evaluation acceptance data/reports/validation-val.json --target 0.02 --held-out data/reports/validation-test.json --report data/reports/validation-acceptance.json
```

## Limits

- **The experiment covers automatic calibrations of single frames without corrections.** It does not cover manual calibrations or corrected ones, which is why the rule only advises there. Nor does it cover the camera prior from other frames of a video, which can only help with the ends.
- **"Right" means within 10 px at 960 wide on the markings the annotations get right.** That is not a guarantee in metres: a pixel far from the camera covers more pitch than one near it. The validation's grid and residuals show where on the pitch an error lands.
- **The rule needs the network's landmarks.** Views without a confident landmark (some close-ups, the middle of the pitch) always go to review.
- **Missing features fail.** A frame without landmarks is sent to review rather than accepted on the other checks alone.
