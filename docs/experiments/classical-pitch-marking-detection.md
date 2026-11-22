# Classical pitch-marking detection

**Date:** 2026-11-21
**Scope:** Phase 5B, first of three steps towards hybrid automatic pitch detection: (1) classical candidate detection, (2) a learned model of semantic pitch markings, (3) a hybrid in which classical processing proposes candidate lines and points and the learned model names them. This document covers step 1 only.
**Code:** [`backend/vision/calibration/marking_detection`](../../backend/vision/calibration/marking_detection), benchmark in [`backend/vision/evaluation`](../../backend/vision/evaluation).
**Status:** implemented and tested as a standalone candidate detector. It does not identify which pitch line a segment is, and it is not connected to calibration, the API or the UI.

## Question

Which combination of classical techniques (colour segmentation, brightness/saturation thresholds, morphology, Canny, Hough, line-segment detection, and others) best finds pitch-marking pixels, straight segments and line junctions in broadcast frames?

## Data and protocol

- **Frames:** SoccerNet Camera Calibration `train` folder (14,513 frames at 960×540, 289 matches, 6 competitions), with line annotations as normalised polylines per class (`Side line top`, `Big rect. left main`, `Circle central`, `Goal left crossbar`, ...).
- **Split:** per match, by a hash of the match name: 220 `dev` matches for all tuning and 69 `test` matches held out until the end. Frames never cross the split.
- **Samples:** stage comparisons used 150 `dev` frames (one per match, seed 0, first 150 by name). Final results use all 220 `dev` frames (1 per match) and 138 `test` frames (2 per match).
- **Metrics** (see `marking_metrics.py`):
  - *Pixels/segments:* precision is the share of detected pixels (segments drawn 1 px wide) within *t* px of an annotated marking; recall is the share of annotated marking pixels within *t* px of a detection. Reported at *t* = 5 px (SoccerNet's own calibration benchmark uses 5/10/20 px at this size) and 10 px.
  - *Junctions:* annotated junctions are crossings of two straight annotated lines that both polylines actually reach (within 10 px), at ≥ 15°. Detected junctions are scored against them at 5 and 10 px.
  - Detections within *t* px of an annotated goal post or crossbar are ignored: they are real white structures but not ground markings.
- **Caveats:** annotations run straight through players who hide a line, so recall can't reach 1. Straight lines are annotated with two points, so lens curvature is not captured. Arcs are coarse polylines, so arc scores are understated. Unannotated but visible markings count as false positives.

## Results by stage

### 1. Field (grass) mask

Measured as the share of annotated marking pixels inside the mask, against the share of the frame kept.

| Variant | Markings inside | Frame kept |
|---|---|---|
| Fixed HSV green, raw | 0.921 | 0.714 |
| Fixed HSV + fill holes | 0.974 | 0.733 |
| Fixed HSV + convex hull | 0.990 | 0.768 |
| Adaptive hue (window around the dominant hue) + hull | 0.988 | 0.774 |

- An adaptive hue window fails on sun/shade splits: in one frame, sunlit grass had hue 37 and shaded grass hue 62 (OpenCV units). A broad fixed range (28–95) covers both.
- The convex hull keeps the most markings but sweeps in crowd and boards. Once texture filtering was added (stage 3), filled holes plus a 1% dilation gave higher end-to-end F1 than the hull (0.695 vs 0.689). Filled holes was chosen.
- A dark, desaturated pitch produced no grass at all. When grass covers < 15% of the frame, the whole frame is searched instead and a warning is raised.

### 2. Line-pixel detectors

Best threshold per row, inside the hull field mask, pixel level at 5 px.

| Detector | Best channel | P | R | F1 |
|---|---|---|---|---|
| Global white threshold | gray | 0.21 | 0.62 | 0.31 |
| White top-hat, 15 px | min(B,G,R) | 0.24 | 0.92 | 0.38 |
| White top-hat, 25 px | min(B,G,R) | 0.22 | 0.91 | 0.36 |
| Thin-line test (brighter than both sides at τ = 3/6/10 px) | min(B,G,R) | 0.32 | 0.89 | 0.48 |
| Hessian ridge, multi-scale, without blob suppression | min(B,G,R) | 0.29 | 0.82 | 0.43 |
| **Hessian ridge, multi-scale, blob-suppressed** (`−λ1 − |λ2|`) | **min(B,G,R)** | **0.34** | **0.86** | **0.48** |

- A global threshold fails under shadows: lines in shade are darker than grass in sun.
- **min(B,G,R)** was the best or joint-best channel for every local detector (B alone was equal, gray/V/L were worse). It is high only where all channels are high, so green grass and coloured kits go dark while white paint stays bright.
- Ridge and thin-line test tied on F1. The ridge was chosen because it also gives each pixel a normal direction and a sub-pixel centre, which the later stages use.
- At this stage recall is already high. **The problem is precision.** The remaining false positives were crowd and boards inside the mask, player outlines, goal nets and broadcast graphics.

### 3. Removing non-markings

Ridge on min(B,G,R), t = 8, pixel level at 5 px.

| Variant | P | R | F1 |
|---|---|---|---|
| Ridge mask, hull field | 0.336 | 0.863 | 0.483 |
| Ridge mask, filled-holes field | 0.397 | 0.854 | 0.542 |
| Sub-pixel centreline (Steger) | 0.314 | 0.864 | 0.460 |
| Zhang–Suen thinning instead | 0.326 | 0.844 | 0.471 |
| Centreline + density suppression (window 25, 2.5 lines) | 0.579 | 0.720 | 0.642 |
| Centreline + component length ≥ 20 px | 0.461 | 0.768 | 0.577 |
| Centreline + density + length | 0.741 | 0.644 | 0.689 |
| Same, filled-holes field + 1% dilation | 0.740 | 0.655 | 0.695 |

Crowds, nets and text are dense textures, while a marking is an isolated thin line on grass. Counted on one-pixel centrelines, a line contributes about one window-width of pixels to a window whatever its painted width, so centreline density separates the two cleanly. This was the largest single precision gain.

### 4. Segment extraction

Segment level, 150 `dev` frames.

| Method | Seg P@5 | Seg R@5 | Seg F1@5 | Junction P@5 | Junction R@5 | Segments/frame |
|---|---|---|---|---|---|---|
| Canny → HoughLinesP (gray, in field) | 0.42 | 0.76 | 0.54 | 0.09 | 0.52 | 166 |
| LSD raw (gray, in field) | 0.52 | 0.91 | 0.66 | 0.08 | 0.71 | 184 |
| LSD, antiparallel edges paired into centrelines | 0.68 | 0.54 | 0.60 | 0.09 | 0.22 | 53 |
| **Ridge centreline → HoughLinesP → collinear merge** | **0.80** | 0.64 | **0.71** | **0.59** | 0.32 | **22** |

- Canny and LSD respond to *edges*, so each painted line gives two parallel responses, and players, boards and crowd give many more. LSD has the highest recall, but its candidates are 8× more numerous and mostly not markings.
- Pairing LSD's two edges into a centreline raised precision but lost thin distant lines, where LSD sees only one edge.
- The ridge centreline is already one line per marking, so Hough on it gives few, well-placed segments.

### 5. Refinements to the ridge pipeline

Segment level, 150 `dev` frames, junction reach 15 px.

| Change | Seg F1@5 | Junction F1@5 | Note |
|---|---|---|---|
| Baseline from stage 4 (t = 8, component length ≥ 20) | 0.703 | 0.447 | |
| No component-length filter (Hough does the filtering) | 0.711 | 0.434 | Touchline recall was being lost to fragmentation |
| + Hysteresis 4/8 | 0.722 | 0.432 | Faint far ends of lines survive |
| + Orientation-aware texture score instead of plain density | 0.728 | **0.532** | Crossing lines no longer look like texture |
| + Background contrast gate (8 grey levels above a 31 px median) | 0.742 | 0.543 | Removes the sunlit gap between long player shadows |
| + Two-pass refit before clipping | **0.748** | **0.547** | Bug fix: long lines lost their far ends |

- **Recall tracing.** For touchlines, recall fell from 0.74 to 0.60 at the component-length filter alone: touchline centrelines come out fragmented next to boards. Hough's `maxLineGap` already bridges collinear fragments, so the component-length filter was replaced by a speck filter (6 px).
- **Orientation-aware texture score.** The score is `N − |Σ (cos 2θ, sin 2θ)|` over a window. Pixels sharing one orientation cancel, so one line scores ≈ 0 and two crossing lines score ≤ 2W, while texture keeps most of its count. Segment F1 was the same as plain density (variants landed within ±0.015, about the sampling noise), but junction F1 rose by 0.10. Junctions are the calibration's most useful output.
- **Shadow gaps.** These were found on the project's own Leicester v Arsenal frames: low sun casts two thin leg shadows per player, and the grass between them is locally a bright ridge. Real paint is brighter than the grass in general; that gap is not. The contrast gate trades 0.004 recall for 0.035 precision on SoccerNet `dev`, and removes almost all such false positives on the incident frames.
- **Refit bug.** Hough directions are good to ±0.25°, which puts the far end of a 450 px line about 2 px off. The first refit collected points within ±1.5 px of the Hough line and then clipped the segment to them. The refit now gathers in a wide band, fits, re-gathers in the narrow band around the fitted line, and clips last.

## Final pipeline and defaults

```
frame → resize to 960 px wide (coordinates mapped back to source pixels at the end)
      → field mask: HSV hue 28–95, S ≥ 30, V ≥ 25 → open 5 → close 2% → keep large regions → fill holes → dilate 1%
                    (whole frame if grass < 15% of it)
      → channel min(B,G,R) → Hessian ridge, σ ∈ {1.0, 1.6, 2.6}, strength σ²·max(0, −λ1 − |λ2|)
      → hysteresis 4/8 inside the field → keep pixels ≥ 8 grey levels above the 31 px median
      → Steger sub-pixel centreline → orientation-aware texture suppression (35 px window, 1.5 lines) → drop fragments < 6 px
      → HoughLinesP (threshold 15, length 20, gap 6) → collinear merge (2°, 2.5 px, gap 25)
      → two-pass least-squares refit → merge → refit → keep segments ≥ 25 px
      → junctions: crossings at ≥ 15°, within 15 px of both segments' ends, merged within 4 px, typed L/T/X
```

All defaults are in `DetectionSettings` (`models.py`), in pixels at the 960 px working width.

## Final results

| Split | Segments P / R / F1 @5 px | F1 @10 px | Junctions P / R / F1 @5 px | F1 @10 px | Segments/frame | Junctions/frame | ms/frame |
|---|---|---|---|---|---|---|---|
| dev (220 frames, 220 matches) | 0.750 / 0.747 / 0.749 | 0.790 | 0.528 / 0.552 / 0.539 | 0.609 | 26.7 | 5.4 | 215 |
| **test (138 frames, 69 held-out matches)** | **0.757 / 0.748 / 0.752** | **0.793** | **0.504 / 0.500 / 0.502** | **0.591** | 26.2 | 4.9 | 213 |

Held-out results match `dev`, so the tuning did not overfit. Timing is single-threaded Python on the development machine.

Recall by marking group on `test`, segments at 5 px:

| Marking group | Recall | Annotated px |
|---|---|---|
| Penalty area | 0.82 | 132k |
| Goal area | 0.75 | 83k |
| Circles and arcs (as chains of short segments) | 0.74 | 44k |
| Touchlines and goal lines (`Side line *`) | 0.68 | 129k |
| Halfway line | 0.56 | 6k (small sample) |

## Behaviour on the project's incident frames

On the five stored incident frames (1280×720, Leicester v Arsenal):
- **Penalty-area views:** every box line, the goal-area lines and the near touchline are found, and junctions land on the box corners (L) and where the box lines meet the goal line (T).
- **Midfield views:** the centre circle comes out as a chain of short segments, alongside the halfway line and the far touchline.
- **Remaining false positives:** mostly green advertising boards and the broadcaster's logo inside the grass-coloured region, plus an occasional white-kit leg.

## Known failure modes

- **Things that look like paint:** green advertising boards (grass-coloured, so inside the field mask), board and crowd edges along the far touchline, white kits and socks, goal frames and the edges of nets, and broadcast graphics over the pitch. Telling these apart from markings needs knowledge of what a line *is*: that is step 2/3 work.
- **Touchlines beside boards** are the weakest straight markings (recall 0.68): ad text sits inside the texture window and fragments the line.
- **Curves** are represented as chains of straight segments. There is no explicit ellipse or arc model.
- **Junctions** are only found where both lines are detected near the crossing. Junctions hidden by players, or at a line leaving the frame, are missed.
- **Very dark or desaturated pitches** fall back to searching the whole frame.

## Implications for steps 2 and 3

- In the hybrid, the learned model can reject a bad candidate but cannot recover a missed one. **Candidate recall, not precision, is the binding constraint.** This pipeline sits at a balanced point, and `DetectionSettings` can move it towards recall: lower `ridge_low`/`min_contrast`, raise `texture_max_lines`, or reduce `min_segment_length_px`. On `dev`, raising the texture threshold traded about 0.04 precision for 0.02–0.03 recall.
- LSD has much higher raw recall (0.91 vs 0.75). It may be worth offering LSD segments as an extra low-confidence candidate source in step 3.
- Junction types (L/T/X), segment support and segment angles are cheap features for matching to the pitch template: a penalty-area corner is an L, a box line meeting the goal line is a T.
- The SoccerNet loader, per-match split and metrics in `backend/vision/evaluation` are reusable for evaluating steps 2 and 3 on the same frames and splits.

## Reproduce

```powershell
uv run --no-sync python -m backend.vision.evaluation markings --split dev --per-match 1
uv run --no-sync python -m backend.vision.evaluation markings --split test --per-match 2 --report report.json
uv run --no-sync python -m backend.vision.calibration.marking_detection data/incidents/<id>/frame.png --stages
```

The final-pipeline numbers are reproducible with these commands. The comparison tables for alternatives (top-hat, thin-line test, LSD, Canny, plain density and so on) came from throwaway experiment scripts that are not in the repository.

## Versions

Python 3.11.9, OpenCV 5.0.0 (opencv-python, no contrib modules), NumPy 2.4.6, Windows 11.
