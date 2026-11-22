# Learned semantic pitch-marking detection

**Date:** 2026-11-21
**Scope:** Phase 5B, second of three steps towards hybrid automatic pitch detection: (1) classical candidate detection ([write-up](classical-pitch-marking-detection.md)), (2) a learned model of semantic pitch markings, (3) a hybrid in which classical processing proposes candidate lines and points and the learned model names them. This document covers step 2 only. It is separate from the classical detector: no code is shared beyond the SoccerNet loader and the evaluation metrics.
**Code:** [`backend/vision/calibration/semantic_markings`](../../backend/vision/calibration/semantic_markings), benchmark in [`backend/vision/evaluation`](../../backend/vision/evaluation) (`semantic_metrics.py`, `semantic_benchmark.py`).
**Status:** implemented, trained and tested. Weights are not committed. The detector is not connected to the API or the UI, and manual calibration is unchanged.

## Question

The classical detector finds white lines but cannot say what they are. Can a network trained on the SoccerNet calibration annotations name what it sees in the terms of the project's pitch template (touchline, goal line, halfway line, each penalty-box edge, centre circle, goal posts, and the landmarks where they meet) well enough to match a frame to the template without clicks?

## What the model predicts

Everything is named in template terms (`pitch_model.py`), so a detection is already a correspondence; see `classes.py`.

- **26 line classes.**
  - Touchlines (top, bottom), goal lines (left, right) and the halfway line.
  - Each of the three edges of both penalty areas and both goal areas (`penalty_area_left_top`, `..._front`, `..._bottom`, ...), each tied to its template polyline and edge index.
  - The centre circle and both penalty arcs.
  - The goal frames: two posts and the crossbar per goal. They stand above the ground, so they have no template geometry, but they are strong cues and useful for a later full camera model.
- **32 keypoint classes.** These are the template landmarks the annotations can locate:
  - all four corners;
  - the halfway line × touchlines;
  - the centre circle × halfway line;
  - per side: the penalty-area and goal-area corners and their goal-line ends, the penalty arc × penalty-area front, and both goal-post bases.
  - SoccerNet does not annotate the penalty and centre spots, and the circle's side edges are not crossings, so those five template landmarks are not predicted.

**Conventions.** These are checked against the data on 3,000 random frames.

- SoccerNet's "left", "right", "top" and "bottom" match the template's, with the camera on the bottom touchline side: 98.3% of frames with both touchlines have the top one higher in the image.
- SoccerNet names goal posts as seen by someone on the pitch facing the goal, so the left goal's "left post" is the template's bottom post. With that mapping, the four goal-line points (goal-area top, post top, post bottom, goal-area bottom) come out in template order in 99.5% of the 1,221 frames that show all four. The arc's crossings fall between the penalty-area corners in all 642 frames that show all of them.
- In about 2% of frames the top and bottom labels are the other way round, as if seen from the opposite side (probably other camera angles). The model is trained on them as labelled.

## Labels

SoccerNet has line polylines but no point annotations, so each keypoint is **derived** as the crossing of its two lines (`labels.py`):

- Straight lines are intersected locally: the polyline segment of each line nearest the crossing, which follows the slight bend lens distortion puts in a long line.
- A crossing counts only if it is inside the frame, the lines meet at ≥ 10°, and both annotated polylines reach within 20 px of it, so long extrapolations are not labelled.
- Line × curve crossings (circle × halfway line, arc × penalty-area front) are named first/second along the straight line's template direction. That direction comes from landmarks already found on the line, or failing that from the image's downward direction. A single visible crossing is named by which side of it the curve lies on.
- On 3,000 frames this gives 7.7 keypoints per frame, and 84% of frames have at least 4 (enough for a homography). Rare classes: bottom corners (~1% of frames), halfway × bottom touchline (~1%).

**Targets** (`targets.py`) are one heatmap per class at half the network's input resolution, i.e. 320×180 for a 640×360 input, so one heatmap pixel is 3 source pixels. A line's heatmap is exp(−d²/2σ²) of the *exact* distance to the annotated polyline (σ = 1 heatmap px); a keypoint's is a Gaussian (σ = 1.5 heatmap px). Exact distances keep sub-pixel positions, which rasterised targets would lose at this resolution.

## Data and protocol

- **Frames:** SoccerNet Camera Calibration `train` folder (14,513 frames at 960×540, 289 matches), as in step 1.
- **Split:** the step-1 per-match split is kept, so the 69 `test` matches (3,458 frames) stay held out from everything here. The 220 `dev` matches are split again by a hash of the match name into **train** (9,896 frames) and **validation** (22 matches, 1,159 frames). 600 validation frames are used for per-epoch checkpoint selection and for tuning the decoding thresholds.
- **Metrics** (`semantic_metrics.py`), in source pixels at 960×540:
  - *Keypoints:* a predicted landmark is correct when within *t* px of the derived landmark of the same name. A wrong one that lands on another landmark counts as *confused*, which separates naming errors from localisation errors.
  - *Lines:* pixel precision and recall within *t* px, per class, against that class's annotation only.
  - *Calibration:* the detected landmarks go through the manual-calibration solver (`solver.solve`, which uses RANSAC from 6 points). Each annotated ground marking is then correct at *t* when all its annotated points lie within *t* px of the projected template marking of the same name, in the spirit of SoccerNet's accuracy at 5/10/20 px. A frame without a fit gets nothing right. This is reported from the landmarks alone, and again with the crossings of detected lines added as correspondences (`detector.line_crossings`).
  - *Class-agnostic:* the step-1 segment and junction metrics, computed on the same frames, so the two detectors can be compared on equal terms.
- **Caveats:** derived keypoints inherit annotation error (a few px), so scores at 5 px understate accuracy. Annotations run through players. About 2% of frames carry rotated labels (see above).

## Model and training

- **Network** (`network.py`): an ImageNet-pretrained ResNet encoder, then 2 transformer layers over the stride-32 features (whole-frame context: which end, which box edge), then a U-Net decoder back to stride 2, ending in one logit map per class (58). The input is 640 px wide; height follows the aspect ratio.
- **Loss:** quality focal loss (the focal loss generalised to soft targets) on every heatmap, normalised separately for lines and keypoints by target mass. Plain BCE is swamped by empty background, and CenterNet's focal loss needs exact-1 peaks, which sub-pixel targets do not have.
- **Augmentation** (`dataset.py`):
  - left-right mirroring, which swaps every left/right class (the vocabulary's flip map is tested against template symmetry);
  - random zoom up to 1.5×, sometimes with ±3° rotation, never showing outside the frame;
  - colour, contrast, blur and noise jitter.
- **Optimisation:** AdamW, lr 1e-3 for the decoder, context block and head, 2.5e-4 for the encoder, weight decay 1e-4, 300 warm-up steps then cosine decay, batch 8, bf16 autocast on the GPU. Each epoch is validated, the best is kept, and its thresholds are tuned on validation.
- **Decoding** (`decode.py`), channel by channel:
  - *Keypoints:* the channel's peak, refined by a centroid.
  - *Straight lines:* weighted RANSAC plus least squares, with the heatmap halo trimmed off interior ends.
  - *Circle and arcs:* an ellipse fit kept where the pixels support it, with chord binning as the fallback.

### Hardware notes

Training ran on the laptop's Intel Arc 130V integrated GPU through PyTorch's XPU backend, in a separate `uv sync --extra xpu` environment (the project environment was left on CPU). ResNet-34 trained at about 14–15 images/s.

The integrated GPU takes its memory from system RAM, which caused two problems:

- Worker *processes* for data loading each load a copy of PyTorch, so samples are prepared by a thread pool instead (`ThreadedLoader`; OpenCV and NumPy release the GIL).
- Other programs can still briefly starve the GPU. A training step that runs out of device memory is now skipped instead of ending the run, and `--resume` continues from the last finished epoch. The final run was resumed once after such a crash.

## Design comparison

Three-epoch runs on a fixed 4,000-frame training subset, scored on the same 600 validation frames at the tuned thresholds (0.4 for all three):

| Network | Keypoint F1 @5px | Line F1 @5px | Val loss | Speed |
|---|---|---|---|---|
| ResNet-18, no context block | 0.792 | 0.808 | 0.393 | 17.9 img/s |
| ResNet-18 + context | 0.793 | 0.812 | 0.383 | 16.4 img/s |
| ResNet-34 + context | **0.801** | **0.821** | **0.368** | 15.0 img/s |

- The context block's effect is within noise at this length (+0.001 keypoint F1, +0.004 line F1, slightly lower loss).
- The larger encoder helps a little on every measure.
- The final model is ResNet-34 with context, trained on all 9,896 training frames for 12 epochs (24.5 M parameters, 98 MB checkpoint). Training took about 2 h 50 min, including one resume. The best validation epoch was 11. At the tuned thresholds (0.4 for both heads) it scored keypoint F1 0.825 and line F1 0.853 on validation.
- Input resolution (960 vs 640 px) was not compared: at 2.5× the cost per step it did not fit the time available.

### Left/right consistency in decoding

The first test-set analysis showed where line precision was lost:

- Of the predicted pixels that missed their own class's annotation, almost none lay past the annotated end of that line.
- Most of them lay on a line annotated under the *mirrored* class name. Across 500 test frames, 13.6% of all predicted line pixels were a left/right mirror of the annotated class, against 0.2% for top/bottom swaps.
- Often the network outputs both names for one line: the left and the right penalty area's front edge, both goal lines, both arcs, both crossbars. These are the classes whose left/right identity rests on perspective alone. SoccerNet's own benchmark also scores left/right-mirrored predictions, because the convention is ambiguous for some cameras.

`decode.resolve_mirrors` therefore keeps, wherever a class and its mirror overlap, the one on the side most of the frame's other detections agree on. Measured on the 1,159 validation frames:

| Decoding | Line P | Line R | Line F1 | Fitted (with line crossings) | Markings within 10 px |
|---|---|---|---|---|---|
| Both names kept | 0.793 | 0.930 | 0.856 | 78.0% | 72.8% |
| Mirror resolved (default) | 0.854 | 0.856 | 0.855 | 78.6% | 74.0% |

Keypoints were unaffected. For lines, precision rises about as much as recall falls: in roughly half of the overlapping cases, the annotation uses the minority side's name. The step is kept because one consistent name per line is what template matching needs, and the fit improves slightly. `DecodeSettings(resolve_mirrors=False)` turns it off.

## Final results

Held-out `test` split: all 3,458 frames from the 69 test matches, which played no part in training, checkpoint selection or tuning. Network and decoding take 34 ms per frame on the Arc GPU (batches of 8) and about 240 ms per frame on the CPU.

**Keypoints** (32 named landmarks):

| Tolerance | Precision | Recall | F1 | Median error of hits |
|---|---|---|---|---|
| 5 px | 0.795 | 0.817 | 0.806 | 1.6 px |
| 10 px | 0.877 | 0.901 | 0.889 | 1.7 px |

6.3% of predicted landmarks land on a *different* landmark, so they are named wrongly. By group, at 5 px:

| Landmarks | Precision | Recall | Annotated | Named wrongly |
|---|---|---|---|---|
| Penalty-area corners | 0.86 | 0.88 | 3,100 | 119 |
| Goal-area corners | 0.80 | 0.86 | 4,862 | 476 |
| Goal-line ends of the areas | 0.76 | 0.78 | 6,900 | 389 |
| Goal-post bases | 0.81 | 0.90 | 5,052 | 633 |
| Penalty arc × front edge | 0.76 | 0.70 | 4,279 | 59 |
| Pitch corners, top | 0.81 | 0.84 | 1,931 | 17 |
| Pitch corners, bottom | 0.64 | 0.53 | 70 | 11 |
| Halfway line × touchlines | 0.84 | 0.75 | 190 | 3 |
| Centre circle × halfway line | 0.82 | 0.66 | 395 | 24 |

**Lines.** Precision and recall at 5 px against the same class's annotation:

- all classes 0.859 / 0.867, F1 **0.863**;
- straight 0.877 / 0.880;
- circle and arcs 0.840 / 0.837;
- goal frame 0.749 / 0.799.

At 10 px, F1 is 0.871. By class, F1 at 5 px:

| Class | F1 |
|---|---|
| Halfway line | 0.94 |
| Centre circle | 0.93 |
| Penalty-area top/bottom edges | 0.93–0.95 |
| Touchlines | 0.89 (bottom) – 0.96 (top) |
| Goal-area top/bottom edges | 0.88–0.90 |
| Goal lines | 0.86 |
| Penalty-area front edges | 0.84 |
| Penalty arcs | 0.81–0.82 |
| Goal posts | 0.79–0.82 |
| Goal-area front edges | 0.78–0.79 |
| Crossbars | 0.73–0.74 |

**Calibration.** Homographies are fitted by the manual-calibration solver. "Markings within *t*" is the share of all annotated ground markings (over every frame) whose annotated points all lie within *t* px of the projected template marking of the same name. The ceiling rows feed the same solver and metric with the *ground-truth* landmarks, i.e. a detector that never errs:

| Correspondences | Frames fitted | Within 5 px | Within 10 px | Within 20 px |
|---|---|---|---|---|
| Detected landmarks | 71.7% | 61.9% | 72.1% | 76.4% |
| Ground-truth landmarks (ceiling) | 76.0% | 61.9% | 74.0% | 79.8% |
| Detected landmarks + line crossings | 77.5% | 64.0% | 74.6% | 79.6% |
| Ground truth + line crossings (ceiling) | 80.9% | 65.0% | 77.2% | 83.6% |

- On the frames it fits from landmarks, 76.0% / 88.5% / 93.7% of markings are within 5 / 10 / 20 px. Landmarks reproject with a median error of 2.3 px, and 78% of them land within 5 px.
- The detector nearly reaches the ceiling of landmark-based fitting. What stops more frames from being fitted is the fitting method, not detection:
  - 16.5% of test frames do not show 4 annotated landmarks at all (e.g. midfield views with only the circle, halfway line and a touchline);
  - 6% show landmarks that all lie on one pitch line, usually the goal line in close views of the goal;
  - even perfect landmarks put only 73% of markings within 5 px, because a homography cannot model lens distortion and the annotations have a few pixels of noise.
- Adding the crossings of detected lines (`--fit --lines`) fits about 6 points more frames.

**Against the classical detector, on equal terms.** These are the class-agnostic step-1 metrics, which ignore names, on the same 138 test frames (2 per match, seed 0) used for step 1's final results:

| Detector | Segments P / R / F1 @5px | Junctions P / R / F1 @5px | Segments F1 @10px | Junctions F1 @10px |
|---|---|---|---|---|
| Classical (step 1) | 0.757 / 0.748 / 0.752 | 0.504 / 0.500 / 0.502 | 0.793 | 0.591 |
| Learned (this step) | 0.987 / 0.974 / **0.980** | 0.779 / 0.849 / **0.812** | 0.987 | 0.907 |

The comparison is fair on data, because neither detector saw these matches. It flatters the learned model on conventions, though: it was trained on annotations that run through players and stop where the annotators stopped, and it reproduces both. The classical detector can only find paint it can see. It also has no names, which is the main difference.

## Behaviour on the project's incident frames

The project's five Leicester–Arsenal incident frames (1280×720), run with `predict --fit` on the CPU:

- **Penalty-area views** (three frames): every line is named correctly, including:
  - the goal-area and penalty-area edges, the arc, and the far touchline;
  - top versus bottom goal posts and the crossbar;
  - the far top-left corner where the goal line meets the touchline.

  Landmarks sit on the crossings. The solver gives a *good* fit (8 of 9, 9 of 11 and 8 of 9 landmarks kept as inliers), and the projected template lies on the painted lines.
- **Midfield views** (two frames): the centre circle (fitted as an ellipse), halfway line and top touchline are named correctly, along with the circle's top and bottom crossings. But that is only 2–3 landmarks, and the halfway line and touchline cross at a landmark already found. No point-based fit is possible, with or without line crossings. These views need the circle itself as a constraint (below).
- **False positives:** a few short spurious fragments at the frame edge, e.g. a stub of "penalty area top" on the far touchline.

## Known failure modes

- **Left/right identity** of lines whose shape is the same at both ends: front edges, goal lines, arcs and crossbars. This is the largest naming error. It is partly the dataset's own ambiguity (see the left/right consistency results above).
- **Goal frame:** posts and crossbars are the weakest line classes (F1 0.73–0.82), and goal-post bases are the landmarks most often named wrongly (633 of 5,052).
- **Rare classes:** the bottom pitch corners (70 annotated in test) and the halfway line × bottom touchline (35) are seen in about 1% of training frames, and score lowest.
- **Arc crossings:** the arc × front-edge landmarks have the lowest recall among common landmarks (0.70). The annotated arcs are coarse polylines, so their derived crossings are noisier too.
- **Under-constrained views:** the detector names what is there, but midfield, goal-line-only and close-up views do not contain 4 usable points.
- **Domain:** trained on SoccerNet broadcast frames (six competitions, seasons 2014–15 to 2016–17, mostly the main camera, 960×540). Other camera types, very different stadiums, and footage with heavy overlays have not been tested beyond the incident frames.

## Implications for step 3

- **What the learned model is good at:** naming, and, in annotation terms, finding the markings as well. Class-agnostic F1 is 0.98 against 0.75 for the classical detector on the same frames. Step 3 may therefore gain less from having the network name classical candidates than from *geometric refinement*: using classical sub-pixel positions of visible paint where they agree with a named line. It may also gain from *consistency checks* between the two.
- **Left/right resolution** belongs in matching. Fit both labelings and keep the one with more inliers. The decoder's vote is a cheap stand-in.
- **The main gap is fitting, not detection.** Conic (circle) constraints, line-to-line fitting instead of points, and a lens-distortion term would reach frames that point correspondences cannot. Line crossings already gain about 6 points of completeness.
- **Confidence is available per class**, so automatic calibration can be gated, falling back to manual clicks when the fit is poor or under-constrained, as the plan requires.

## Reproduce

```powershell
# Optional: a GPU environment (Intel Arc shown), kept apart from the project's .venv
$env:UV_PROJECT_ENVIRONMENT = "<somewhere>\venv-xpu"; uv sync --extra xpu
# Train (just under 3 h on an Arc 130V): best checkpoint at models/semantic_markings/semantic_markings.pt
uv run --no-sync python -m backend.vision.calibration.semantic_markings train --backbone resnet34 --epochs 12
# The design comparison runs
uv run --no-sync python -m backend.vision.calibration.semantic_markings train --out <dir>\a.pt --epochs 3 --train-limit 4000 --backbone resnet18 [--no-context]
# Held-out results
uv run --no-sync python -m backend.vision.evaluation semantic --split test --report report.json
uv run --no-sync python -m backend.vision.evaluation semantic --split test --per-match 2   # the step-1 comparison frames
```

## Versions

Python 3.11.9, PyTorch 2.15.0 (XPU build for training; the CPU build in the project environment runs inference), torchvision 0.29.2, OpenCV 5.0.0, NumPy 2.4.6. Trained on an Intel Arc 130V (Core Ultra 5 226V, 16 GB shared RAM), Windows 11.
