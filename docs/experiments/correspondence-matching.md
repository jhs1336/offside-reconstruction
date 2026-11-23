# Automatic correspondence matching

**Date:** 2026-11-22
**Scope:** Phase 5B, deciding which pitch line each image line is. Finding lines is not enough: two parallel lines might be the halfway line and a penalty-area edge, or the two sides of the goal area.
**Code:**
- [`backend/vision/calibration/correspondence`](../../backend/vision/calibration/correspondence): `lines.py`, `matcher.py`, `symmetry.py`.
- How the calibration uses it: `hybrid_calibration/pipeline.py` and `calibrator.py`.
- The API's camera prior: `backend/api/calibration.py`.

**Status:** implemented and tested.
- **On:** turning the pitch end for end (a *Swap ends* button), choosing the end from other frames of the same camera, and the geometric matcher while the user is correcting a calibration.
- **Off by default, with reasons below:** geometric starts on every frame, and calibrating from geometry alone.

## Question

The hybrid calibration ([write-up](hybrid-pitch-calibration.md)) already matches lines to the pitch automatically, through the semantic network's names. Can the pitch's own geometry do it too? Each technique asked for gets an explicit use:

- relative line lengths;
- intersections;
- parallelism;
- symmetry;
- known pitch dimensions;
- goal locations;
- previously identified landmarks.

Where does geometry help, and where do the learned names already do better?

## How correspondences were made before this step

- **The network names everything.** It names every line (each edge of each area separately) and landmark from the image. It learned relative position, length and context from 10,000 annotated frames.
- **Classical points carry the names.** The fit assigns each point to the nearest marking its name allows (left/right mirror included), so geometry decides between candidate names.
- **Wrong matches are caught.** Several starts compete, and checks flag a wrong match: support on enough distinct markings, agreement with the network, and a real camera above the pitch.

**Gaps:**
- everything rested on the network's names;
- behind-the-goal views could not tell the two ends apart, and the only fix was four clicks;
- nothing used other frames of the same camera.

## What was added

### 1. A geometric matcher (`lines.py`, `matcher.py`)

It names the classical detector's lines without the network:

| Technique | How it is used |
|---|---|
| **Parallelism** | Segments are merged into lines, with no limit on the gap, since players break them. The lines are grouped by vanishing point into families; the two directions of the pitch give two. Up to four families are found, because advertising boards and the like make spurious ones, and every ordered pair is tried as along/across. |
| **Known pitch dimensions** | Lines through one vanishing point cut any line through the other. Along that transversal, a 1D projective coordinate that sends the other vanishing point to infinity is *affine* in the lines' pitch positions: `s = αx + β`. Spacing ratios can then be compared with the template's (0, 5.5, 16.5 m … from a goal line; ±9.16, ±20.16 m about the centre line; the touchlines), for every ordered assignment, both ways round. The length and width enter linearly and are fitted when four or more lines constrain them. |
| **Relative line lengths** | With both families matched, every point has pitch coordinates, so each line's visible extent is known in metres. It must fit its template line, so a 40 m line cannot be a goal-area side. |
| **Intersections** | Where a line visibly ends on another (an L or T junction inside the frame), the template lines must end there too. Agreeing junctions raise a match's rank; contradicting ones lower it. |
| **Symmetry** | The mirror image of a match puts the camera under the pitch and is rejected. A match and its twin turned end for end fit equally well; the twin with the camera on the near side is kept by convention, and the caller chooses with whatever can tell them apart. |
| **Goal locations** | Goal-post feet found by the network (positions, not names) must lie on a goal line, 7.32 m apart about its centre. |
| **Previously identified landmarks** | Matches that disagree with the user's clicked landmarks, or with the camera position from other frames, are penalised. |
| Camera plausibility | The homography must be one a real camera above the pitch makes (2–80 m high, axes nearly perpendicular). |

**Scoring.** The surviving matches are scored on the classical evidence with no names: line pixels on the projected template, less template length that falls on visible grass with no line under it. The best few distinct ones are returned as homographies.

### 2. Which end is which (`symmetry.py`)

Every marking and landmark has a twin under the half turn `(x, z) → (L − x, W − z)`. Renaming a detection to its twins (`turned_detection`, `turned_evidence`) turns the calibration end for end; the rest of the fit is unchanged.

- **The user's choice.** In the app, *Swap ends* does this for automatic calibrations, and the choice is saved. It is for behind-the-goal views, where nothing in the frame says which goal is which.
- **Other frames.** When other incidents from the same video have a saved camera (see the [camera write-up](camera-model.md)), their median position is a prior. If the fitted camera is far from it and its turned twin is near it (within 15 m, and 10 m nearer), the frame is refitted turned. The result says so: `ends: "swapped_to_match_other_frames"`.

### 3. Geometry while the user corrects

The user's clicks are the strongest "previously identified landmarks". While there are corrections, the matcher's two best hypotheses, anchored by the clicks, are added to the hybrid's starts. This can replace a misnamed fit with fewer than the four clicks the existing correction start needs.

## Results (validation, 1,159 frames)

**Synthetic views.** Four views, two draws of segments each: main camera, behind the goal, right end, wide. All eight are named correctly before refinement, with homographies within 2–13 px. The views include broken lines and an advertising-board distractor.

**Geometry alone** (no network names: unnamed classical points, refined with every point free to go to any marking; strict scoring):

| | Frames | Markings within 5 / 10 / 20 px |
|---|---|---|
| Calibrated | 70.8% | 48.1% / 51.6% / 52.7% (over all frames) |
| Rated medium (at most, without names) | 45.7% | 84.0% / 89.5% / 91.1% |
| Rated low | 25.1% | 10.7% / 12.8% / 14.0% |

The pitch's geometry alone names the lines well on almost half the frames, and the rating separates those from the rest. It needs two or more lines in each direction, so midfield views (circle, halfway line, touchline) are out of reach.

**Geometry with the network** (strict scoring):

| Pipeline | Frames calibrated | Markings within 5 / 10 / 20 px | Frames with every marking within 10 px |
|---|---|---|---|
| Hybrid as before | 88.0% | 78.9% / 85.3% / 86.9% | 63.4% |
| + geometric starts on every frame, and geometry alone where the network gives no start | 91.9% | 78.9% / 85.4% / 87.0% | 63.3% |

- **No gain on frames the hybrid already calibrates.** Where both a network-named and a geometry-only calibration exist, the geometry is never more accurate, whichever ratings the two have.
- **The extra 3.9% of frames are wrong.** They are frames the network could not start on, and the geometry mostly gets them wrong too: 5% of markings within 5 px. They are rated low (41 of 45). The fallback would only add wrong calibrations, so it is **off**.
- **Geometric starts cost time without adding accuracy** (about 1.5 s more per frame in this run, with six processes sharing the CPU), so on uncorrected frames they are **off**.

**With the user's corrections.** On the 316 frames the hybrid gets wrong (some marking more than 10 px off) or misses (66 of them), clicks were simulated at the annotated landmarks, chosen far apart:

| Clicks | Corrections alone: every marking within 10 px | With geometric starts |
|---|---|---|
| 1 | 9.5% | 9.8% |
| 2 | 14.2% | 15.2% |
| 3 | 18.4% | 20.3% |

A small gain, at a few tenths of a second per refit, so geometric starts are **on** while correcting. Four clicks remain the reliable fix: they replace the fit outright (the correction start of step 4).

**Choosing the end from other frames.** For each validation frame, a prior was built from the other frames of the same match whose cameras were rated good or usable. The rule never turned a frame: 0 of 974. SoccerNet matches mix several cameras, so a frame's twin is rarely near the others, and the network's ends were already consistent with them. The rule is therefore safe on SoccerNet. Its use is the app's case of many incidents from one broadcast, where it is tested on synthetic frames (`tests/unit/test_correspondence.py`).

**Speed.** The matcher takes 0.15–0.6 s on a laptop CPU, most of it scoring candidates against the evidence.

## Decisions

| Setting (`HybridSettings`) | Default | Why |
|---|---|---|
| `"geometric"` in `hypotheses` | off | no gain on validation, about 1.5 s more per frame |
| `geometric_with_corrections` | **on** | +0.3 to +1.9 points of fixed frames while correcting |
| `name_free_fallback` | off | the frames it adds are mostly wrong |

`python -m backend.vision.evaluation hybrid --geometric` turns the first and the third on, to reproduce the comparison. A geometry-only result is flagged `names_from: "geometry"`, rated at most medium, and warns the user.

## Known limitations

- **At least two lines in each direction** are needed. The matcher does not use the centre circle or the penalty arcs; the hybrid's circle start covers midfield views with the network's names.
- **Spurious families.** Advertising boards and stands can form vanishing-point families. They usually fail the plausibility checks, but they cost time.
- **Lens distortion bends long lines near the frame edges**, which can split a touchline into two lines a few pixels apart.
- **Behind-the-goal views** without other frames of the same camera still cannot tell the ends apart. *Swap ends* is the fix.
- **Timing.** Geometry was measured on validation only. The held-out test run uses the defaults, under which it changes nothing for uncorrected frames.

## Reproduce

```powershell
# Held-out benchmark with the defaults, and with the matcher on every frame plus the geometry-only fallback
uv run --no-sync python -m backend.vision.evaluation hybrid --split test --report report.json
uv run --no-sync python -m backend.vision.evaluation hybrid --split test --geometric --report report-geometric.json
```

The validation comparisons above (geometry alone, simulated corrections, choosing the end from other frames) came from scripts that ran the same `fit_frame`, `name_free_fit`, `hypotheses` and `choose_end` code on the validation frames' cached detector outputs. Caching was done for speed; the code path is the one in the packages.
