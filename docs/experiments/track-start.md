# Starting a low-rated frame's calibration from the camera track

**Date:** 2026-12-01
**Scope:** the Calibration tab calibrates the incident frame on its own. Where that frame shows little of the pitch (say, only the 18-yard line and the arc), the automatic fit is rated low and can be hundreds of pixels off, while the [camera track](camera-tracking.md) of the same shot still knows roughly where the camera points. This adds the track's prediction as one more start for the frame's own fit.
**Code:** `fit_prepared(..., track_start=...)` and `pipeline.moved_px` in [`hybrid_calibration`](../../backend/vision/calibration/hybrid_calibration); `camera_tracking.ground_start`; the trust checks in [`backend/api/camera_tracking.py`](../../backend/api/camera_tracking.py) (`incident_track_start`) and their use in [`backend/api/calibration.py`](../../backend/api/calibration.py); benchmark in [`backend/vision/evaluation/track_start_benchmark.py`](../../backend/vision/evaluation/track_start_benchmark.py).
**Status:** implemented and tested. Since 2026-12-28 a weak frame is [calibrated as the camera fitted to the whole shot sees it](shot-lines.md); starting from the track, as described here, is still used with the user's corrections and with tracks made before.

## Question

When a frame's own automatic calibration is rated low or fails, does a fit that starts where the camera track puts the pitch, and then follows the frame's painted lines, do better? Can it make anything worse?

## How it works

1. The frame is calibrated on its own, as before. Nothing changes when the result is rated high or medium.
2. When it is rated **low or fails**, and the incident has a camera track that can be trusted at the frame, the frame is fitted again with the track's camera at that frame (`ground_start`) as **one more start**, named `track`. The track can be trusted when:
   - it is the latest track of the incident's video and is not stale (the saved calibration has not changed since it was made);
   - it found a camera and contains the incident frame;
   - the incident frame was **not** anchored by the saved calibration. Otherwise the track would only repeat that calibration, and a start from it would look like independent confirmation.
3. Every start, the track's included, goes through the existing contest: one fitting round each, then the start the frame's own evidence agrees with most is carried through the remaining rounds. **The track's start wins only on the frame's own lines and landmarks**; otherwise the result is exactly the frame's own fit.
4. **Runaway limit:** a winning fit from the track's start that moved the pitch more than 200 px (at 960 wide, worst point over a grid across the frame) from the track's prediction is dropped, and the frame falls back on its own starts. Where the lines leave directions unpinned, a fit can wander off from any start (`test_a_track_start_that_runs_away_is_dropped`: a start 9 px off ends more than 50 px off).
5. A result won by the track's start says so: `hypothesis` `"track"` ("Started from: the camera track" in the tab's technical details) and a leading warning. Its rating stays the frame's own (usually low): the rating rules know nothing of the track.

Not done when the user swaps the ends, since the track then disagrees with them about which end is which.

## Data and protocol

SoccerNet GSR annotates the pitch lines in every frame of its 30 s broadcast clips, so this can be measured against ground truth, unlike the camera tracker itself (see [camera tracking](camera-tracking.md)).

- **Clips:** the first 30 clips of `valid`, for choosing (the runaway limit), and the first 30 of `test`, held out (different matches).
- **Tracks** as the app makes them: `track_incident` with 4 s either side of an "incident" at 8 s and at 22 s, keyframes every second, no saved calibration. 4 of 120 windows found no track (no calibratable keyframe).
- **Frames:** every 10th frame of each window, 2,436 in all. Each is calibrated on its own (`own`), with the track's start (`track start`), and the track's prediction is scored as it stands (`track alone`).
- **Score:** the frame's worst annotated marking, its largest distance from the projected template marking of the same name (px at 960 wide). Reported with the names as annotated (strict) and with the pitch turned end for end when that fits better (symmetric). The two agree here to within a point, so the symmetric numbers are shown.
- **The population that matters** is the frames where the app would use the track: own fit rated low or failed. A frame without a calibration counts as wrong at every tolerance.
- **Better/worse:** the worst marking moved by more than 2 px either way (a new fit where the own fit failed counts as better).

Nothing reads the annotations before scoring, and the track's keyframes are the hybrid's own calibrations.

## Results

### Choosing the runaway limit (`valid`: 1,239 frames, 285 rated low or failed, 26 failed)

| Method | Calibrated | Worst marking within 5 / 10 / 20 / 50 px | Median | Better / worse than own |
|---|---|---|---|---|
| Own fit (before) | 90.9% | 34.4% / 67.4% / 77.2% / 85.3% | 7.3 px | — |
| Track alone | 100% | 13.3% / 56.1% / 86.7% / 95.4% | 9.4 px | 63 / **152** |
| Track start, limit 40 px | 95.8% | 39.6% / 73.3% / 83.2% / 90.5% | 6.4 px | 19 / 0 |
| Track start, limit 100 px | 99.6% | 42.1% / 77.2% / 87.4% / 94.4% | 6.1 px | 32 / 0 |
| **Track start, limit 200 px** | **100%** | **42.5% / 77.9% / 88.1% / 95.1%** | **6.0 px** | **34 / 0** |
| Track start, no limit | 100% | 42.5% / 77.9% / 88.1% / 95.1% | 6.0 px | 34 / 0 |

- **The track's start never made a frame worse** on `valid`. It won on 87 of the 285 frames and changed the result on 86.
- **Every limit only threw gains away.** A fit from a good start moves the far edge of the frame a long way, because that is where the track is least sure. On the Leicester incident that motivated this (`inc_daaec…`), the good fit moved 69 px while landing within 1–14 px of the user's clicks. That is as much as the synthetic case where the fit slid along parallel lines to 36–49 px off. Movement cannot tell the two apart, so the limit is set only against runaways: 200 px, the smallest limit that lost nothing here.
- **The track alone is no substitute.** It is better than a failed or far-off own fit, but worse than the own fit on 152 frames: following the frame's lines matters.

### Held out (`test`: 1,197 frames, 389 rated low or failed, 61 failed)

| Method | Calibrated | Worst marking within 5 / 10 / 20 / 50 px | Median | Better / worse than own |
|---|---|---|---|---|
| Own fit (before) | 83.5% | 49.9% / 58.4% / 64.8% / 71.7% | 5.0 px | — |
| Track alone | 100% | 39.3% / 59.6% / 81.2% / 90.5% | 6.7 px | 134 / **143** |
| **Track start (limit 200 px)** | **97.4%** | **63.5% / 74.0% / 81.7% / 87.9%** | **3.4 px** | **73 / 4** |
| Track start, no limit | 100% | 65.6% / 76.3% / 84.1% / 90.2% | 3.2 px | 83 / 4 |

- **Within 10 px: from 58% to 74% of the frames that needed it**; within 5 px from 50% to 64%.
- **The 4 frames made worse** are 4 neighbouring frames of one clip (SNGS-133, frames 250–280) where every method is wrong by thousands of pixels (own about 2,000, track about 2,900, track start about 3,900). One broken calibration was replaced by another, which matters no more than before.
- **Where the frame's own fit failed** (77 frames over both splits), the track start gave a calibration on 77. 69 were within 10 px, all within 50 px; the worst were 39 px and 30 px.
- **The limit, held out:** it dropped 10 fits on `test`, 9 of them good (1–7 px) and 1 bad (85 px). That is a cost, but the limit was chosen on `valid` and is kept rather than tuned on `test`.

### Cost

One more fit of the same prepared frame (the detectors are not run again), only when the frame's own fit rates low or fails: well under a second.

## Known limitations

- **Only with a trusted track.** No track, a stale one, or one whose incident keyframe was the saved calibration: the tab behaves as before. An incident that already has a saved calibration needs a track that does not rest on it: `use_saved: false` when starting the camera track (since 2026-12-22). The app does this by itself: a frame whose own fit is low or fails has the camera followed from the frames around it alone, and is then fitted again. When the track's start does not win, the result says it was tried.
- **Agreement with the track says little about a fit.** Checked on these records (2026-12-22): of the low-rated fits within 3-6 px of the track's prediction, 64% (`valid`) and 53% (`test`) are within 10 px of the truth; of those 10-20 px away, 53% and 81%. So a weak fit that the track agrees with keeps its low rating.
- **The rating does not know about the track.** A fit started from the track keeps the frame's own rating, usually low, even where it is accurate.
- **No pull towards the track inside the fit.** Directions the frame's lines leave free are held only by where the fit started. A weak prior towards the track (weighted by its uncertainty) would hold them on purpose; it was not needed to avoid harm here and was not added.
- **Some far-off fits remain.** On `test`, within 50 px: track alone 90.5%, track start 87.9%. On a few frames the frame's own wrong start still outscores the track's on the frame's evidence, although the track was closer. The track alone cannot simply be preferred there, since it is worse than the own fit on 143 frames. Choosing would need a signal of which is right that the frame's evidence does not give.
- **GSR only:** two splits of one dataset, 60 clips, mostly main-camera views.

## Reproduce

```bash
# Records (JSON lines, resumable), then the summary; about 2 h per split on the XPU
uv run --no-sync python -m backend.vision.evaluation track-start --split valid --records data/reports/track-start-valid.jsonl --report data/reports/track-start-valid.json
uv run --no-sync python -m backend.vision.evaluation track-start --split test --records data/reports/track-start-test.jsonl --report data/reports/track-start-test.json
# Summarise existing records only
uv run --no-sync python -m backend.vision.evaluation track-start --summarise --records data/reports/track-start-test.jsonl
```
