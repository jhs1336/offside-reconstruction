# Ball tracking: following the ball, and saying when it was not seen

**Date:** 2026-12-02
**Scope:** follow the ball from frame to frame through the frames around an incident, from the ball detector's candidates ([ball-detection.md](ball-detection.md)). Where the ball is not detected, keep an estimated position, but mark it as such and never present it as reliable as a detection.
**Code:**
- [`backend/vision/ball`](../../backend/vision/ball):
  - `kalman.py`: the motion filter (constant velocity, camera motion taken out) and the RTS smoother;
  - `flow.py`: following the ball by optical flow;
  - `tracker.py`: association, kicks, flow, coasting, segments and the labels;
  - `pipeline.py`: detector, camera motion and tracker over video frames, giving a `BallTrack`; the measured reliability and uncertainty;
  - `models.py`: `BallTrackPoint`, `BallTrack`.
- [`backend/vision/evaluation/ball_tracking_benchmark.py`](../../backend/vision/evaluation/ball_tracking_benchmark.py): the `evaluation ball-tracking` command.
- API: [`backend/api/ball_tracking.py`](../../backend/api/ball_tracking.py), `ball_tracking_models.py`; saved as `ball_track.json` beside the incident.
- UI: `apps/web/src/video/BallTrackPanel.tsx`, `BallTrackOverlay.tsx`, in the **Frame sequence** view.

**Status:** implemented and tested.

- **Tracking finds more of the ball than the detector alone.** On three unseen GSR matches (`test`, scored once) the track has the ball right in 80.6% of the frames that have one, against 75.0% for the detector's best candidate alone, at a precision of 83.5% against 86.4% (F1 82.0 against 80.3). Its detected points alone are more precise than the detector alone (87.9%), because the tracker rejects candidates that do not fit the ball's path.
- **Every point says how it was obtained:** *detected* (a detection was associated in that frame), *flow* (followed by optical flow from the frame before), *interpolated* (bridged between two detections by the smoother) or *predicted* (extrapolated after the last detection). On the held-out `valid` clips they were within 10 px of the ball 91%, 76%, 74% and 33% of the time; on `test` 88%, 53%, 59% and 25%. Each point carries the `valid` share as its `reliability` (which overstates flow and interpolated points on unseen matches), and an uncertainty calibrated on the same clips.
- **The hard cases are kicks and clutter.** A kicked ball leaves a constant-velocity gate at once, and the detector's weak candidates (a sock, a head, a line) are near the prediction. A kick rule and a high association threshold took interpolated points from 43% right (association 0.2, no kick rule) to 78%.

## Design

For each frame, in order (`tracker.py`):

1. **Motion prediction.** A Kalman filter with state `x, y, vx, vy` in image pixels, the velocity being the ball's own. The broadcast camera's motion between the frames (a similarity from `tracking.gmc`, the same estimate BoT-SORT uses for the players, with the people's boxes masked when they are known) is applied to the state: position′ = M(position + velocity) + t, velocity′ = M·velocity. A still ball under a panning camera is therefore predicted to move with the picture. Process noise: a random acceleration of 6 px/frame².
2. **Association.** Candidates scoring at least 0.4, within the gate (squared Mahalanobis distance ≤ 13.8, the 99.9% point for 2 degrees of freedom, or within 10 px), are considered. The one with the best log(score) − d²/2 updates the filter.
3. **Kicks.** If nothing is in the gate, the most confident candidate scoring at least 0.3 within 80 px of the prediction is taken, after widening the velocity's uncertainty by 30 px/frame. A kicked or deflected ball leaves the gate at once; without this the track coasts on in the old direction, then latches on to clutter.
4. **Optical flow.** If there is still nothing, the ball's last position is followed into this frame with pyramidal Lucas–Kanade (`flow.py`) on a window twice the ball's size, starting from the prediction. The result must survive a forward-backward check (1.5 px), have a small patch error, and fall in the gate. It updates the filter with 8 px noise (a detection: 2 px), at most 2 frames in a row.
5. **Coasting.** Otherwise the prediction stands. The segment ends when the ball has gone 8 frames without a detection, the uncertainty passes 80 px or the prediction leaves the picture. While coasting, a candidate elsewhere scoring at least 0.8 starts a new segment.
6. **Starting.** With no segment running, the best candidate scoring at least 0.5 starts one. A segment with fewer than 3 detections is dropped.
7. **Smoothing.** At the end each segment is smoothed backwards (Rauch–Tung–Striebel, with the same camera-motion transitions), so a frame's position uses the detections after it too.
8. **Labels.** Unmeasured frames between two detections of a segment become *interpolated*; those after its last detection stay *predicted*. A cut (the first frame of a new shot, from the incident's camera track) ends the segment.

**What each point carries** (`BallTrackPoint`): position, source, `uncertainty_px` (the filter's standard deviation × a per-source factor), `reliability` (measured accuracy, below), velocity, size, the associated detection (detected points only), frames since or to the nearest detection, and its segment. Every frame's raw candidates are kept too.

**In the app** the ball is drawn so a prediction cannot pass for a detection: a solid amber ring only for a detected ball; dashed rings in other colours for flow, interpolated and predicted positions, each with a dotted circle of two standard deviations and a label such as "ball? predicted +4f". The panel lists how many frames of each kind the window has, and for the frame on screen the source, position ± uncertainty and reliability.

## Method

- **Clips:** the player-tracking cache's clips ([player-tracking.md](player-tracking.md)): the 15 held-out `valid` clips (750 frames each, 11,250 frames, 10,491 with a ball) for tuning; `test` (49 clips, the first 375 frames of each) once. The camera motion per frame comes from the same cache.
- **Candidates:** the ball network's (3 frames), run once on every frame and cached (`--build`). The role detector's ball detections, already in the player-tracking cache, were used for a first look.
- **Scores:** a point is right when within 10 px of the annotated ball (as in detection). **Recall:** right points / annotated balls. **Precision:** right points / points. Both for detected points alone and for every point. Beside them, the **detector alone**: each frame's best candidate at the display threshold (0.41), as the app showed it before tracking.
- **Per source:** points, share right, median error, points in frames with no annotated ball, share of errors within twice the reported uncertainty (86.5% expected of a round Gaussian), and accuracy by frames from a detection.
- **Tuning** on `valid` only, by all-points F1 (ties to the more accurate interpolated points).

## Experiments on `valid`

### First look: the role detector's candidates

With the starting settings, tracking the role detector's ball detections took recall from 60% (best detection per frame at its threshold) to 70%. Interpolated points, though, were right only 56% of the time, and even straight-line interpolation between the raw detections on either side got only 54% (62% for slow balls). The gaps were mostly inside segments that had followed something that was not the ball: the detector's precision limits the tracker.

### Annotation noise on fast balls

In GSR the annotated centre of a fast ball jumps about: along a pass at 30 px/frame the detections move smoothly (1082, 1020, 991, 961, 929 …) while the annotation goes 1051, 991, 987, 955, 898. Some fast-ball "errors" over 10 px are the annotation's, for every method alike.

### Association, kicks and motion noise

With the ball network's candidates (about 18 per frame at its 0.05 keep threshold) the starting association threshold of 0.1 let clutter in. Interpolated points were right 29% of the time: the tracker followed a weak candidate near the prediction while the kicked ball's detection lay outside the gate.

| association | kicks | acceleration | start | all P / R / F1 | interpolated right | predicted right |
|---|---|---|---|---|---|---|
| 0.2 | off | 6 | 0.5 | 82.7 / 80.3 / 81.5 | 43% | 17% |
| 0.3 | off | 6 | 0.5 | 84.9 / 80.6 / 82.7 | 62% | 23% |
| 0.4 | off | 6 | 0.5 | 86.6 / 80.3 / 83.3 | 73% | 32% |
| 0.2 | 80 px | 6 | 0.5 | 84.0 / 81.7 / 82.8 | 52% | 28% |
| 0.3 | 80 px | 6 | 0.5 | 85.4 / 81.5 / 83.4 | 68% | 32% |
| **0.4** | **80 px** | **6** | **0.5** | **86.5 / 80.7 / 83.5** | **78%** | 35% |
| 0.4 | 80 px | 10 | 0.5 | 86.0 / 80.1 / 82.9 | 70% | 53% |
| 0.4 | 80 px | 6 | 0.6 | 88.7 / 78.5 / 83.3 | 78% | 36% |

(24 combinations were run, restart threshold 0.6, no flow; a selection is shown.) The F1 is flat within a point across much of the grid; the chosen row has the best F1 and the most accurate interpolation.

### Flow, coasting and restarting

| flow | flow noise | flow frames in a row | restart | all P / R / F1 | flow right | interpolated right |
|---|---|---|---|---|---|---|
| off | | | 0.6 | 86.5 / 80.7 / 83.5 | | 78% |
| off | | | 0.8 | 87.1 / 81.1 / 84.0 | | 78% |
| on | 4 px | 5 | 0.8 | 86.3 / 82.1 / 84.1 | 65% | 75% |
| on | 4 px | 2 | 0.8 | 86.4 / 82.2 / 84.3 | 74% | 73% |
| **on** | **8 px** | **2** | **0.8** | **86.4 / 82.3 / 84.3** | **76%** | 74% |
| on | 16 px | 5 | 0.8 | 86.5 / 82.3 / 84.3 | 69% | 77% |

- **Optical flow helps a little:** +1.2 points of recall for −0.6 of precision. Long runs of flow drift (on to a player's leg when the ball goes behind it), so at most two frames in a row are used.
- **The coasting limit** (8, 12 or 25 frames) made no difference: the uncertainty limit (80 px) ends a lost segment first.
- **Smoothing** matters for the gaps: without it, interpolated points are right 56% of the time instead of 74%, and F1 falls from 84.3 to 83.6.

### Chosen settings on `valid`

| | precision | recall | F1 |
|---|---|---|---|
| detector alone (best candidate ≥ 0.41) | 87.2 | 74.8 | 80.5 |
| tracker, detected points | 89.4 | 77.9 | 83.2 |
| tracker, every point | 86.4 | 82.3 | 84.3 |

| source | points | right | median error | in frames without a ball | within 2 × uncertainty (filter alone) |
|---|---|---|---|---|---|
| detected | 9,137 | 91% | 1.9 px | 169 | 67% |
| flow | 284 | 76% | 4.0 px | 32 | 64% |
| interpolated | 314 | 74% | 5.1 px | 30 | 65% |
| predicted | 255 | 33% | 16.3 px | 53 | 62% |

### Reliability and uncertainty, measured

The filter is overconfident: two of its standard deviations covered only 62–67% of the errors, where 86.5% is expected. The ball is kicked, which the constant-velocity model does not foresee, and the annotation has its own error of a pixel or two. The reported uncertainty is therefore the filter's times a factor per source that makes two of them cover 86.5% of the `valid` errors: detected 2.4, flow 3.2, interpolated 2.6, predicted 6.0 (`pipeline.UNCERTAINTY_SCALE`).

`reliability` is the share of such points right on `valid` (`pipeline`):

| detected, by score | right | | not detected, by frames from a detection | flow | interpolated | predicted |
|---|---|---|---|---|---|---|
| ≥ 0.7 | 99% | | 1 | 80% | 73% | 54% |
| 0.6–0.7 | 94% | | 2 | 69% | 77% | 48% |
| 0.5–0.6 | 79% | | 3 | | 73% | 43% |
| 0.4–0.5 | 73% | | 4 | | 75% | 30% |
| < 0.4 (kicks) | 73% | | 5 / 6 / 7–8 | | | 25% / 23% / 17% |

Interpolated points are given 0.74 whatever the gap (it hardly changes); predicted points fall with every frame. A predicted point is never as reliable as a detection: at best 0.54, against 0.73–0.99.

## Result on `test` (scored once)

| | precision | recall | F1 |
|---|---|---|---|
| detector alone (best candidate ≥ 0.42) | 86.4 | 75.0 | 80.3 |
| tracker, detected points | 87.9 | 76.4 | 81.7 |
| tracker, every point | 83.5 | 80.6 | **82.0** |

49 clips, 18,375 frames, 17,418 with a ball.

| source | points | right | median error | in frames without a ball | within 2 × reported uncertainty | right by frames from a detection |
|---|---|---|---|---|---|---|
| detected | 15,135 | 88% | 1.9 px | 102 | 85% | |
| flow | 499 | 53% | 7.8 px | 23 | 62% | (1–2) 53% |
| interpolated | 683 | 59% | 6.5 px | 38 | 71% | (1–2) 64%, (3–5) 36% |
| predicted | 506 | 25% | 134 px | 85 | 79% | (1–2) 27%, (3–5) 28%, (6–8) 20% |

**Readings:**

- **The tracker helps, less than on `valid`:** +5.6 points of recall for −2.9 of precision (`valid`: +7.5 and −0.8). The gain comes from bridging gaps and from rejecting candidates off the ball's path.
- **The ordering of the sources holds,** and it is what the app shows: detected points are right 88% of the time, flow and interpolated ones about 55–60%, predicted ones a quarter. A predicted position is never as good as a detection.
- **The reliability measured on `valid` overstates flow and interpolated points on unseen matches** (`valid` 76% and 74%, `test` 53% and 59%). The detected and predicted figures moved less (91% → 88%, 33% → 25%). The reliability is a guide to the order of the sources, not a calibrated probability for new footage.
- **The uncertainty of detected points is calibrated** (85% within two reported standard deviations; 86.5% expected). Flow and interpolated points' is still too small (62%, 71%); a prediction's error is often huge (median 134 px: the ball was kicked or the segment was on something else) and its large uncertainty covers 79%.
- **Optical flow did worse on `test`** (53% right) than interpolation of the same kind of gap, and its gain on `valid` was a fraction of a point. It is kept, as asked and as chosen on `valid`, but a later look should weigh turning it off.

## Remaining problems

- **One hypothesis at a time.** The tracker decides each frame as it comes; a wrong association early in a segment (clutter near a kicked ball) is not undone later, only smoothed. Choosing the whole path at once over all frames' candidates (e.g. by dynamic programming over candidates with the motion model as the cost) could recover more of the kicks.
- **The ball in the air** is tracked in the image only. A lofted pass curves in the image even though it travels straight on the pitch; the constant-velocity model sees that as acceleration. Height comes later.
- **Predicted points after the ball is lost** are right only a third of the time; they are kept (marked, with large uncertainty) because they say where the ball probably went, but nothing downstream should treat them as positions.
- **Tuning used `valid` clips from the ball detector's training matches.** The `test` figures above are the honest ones.

## Reproducing

```powershell
# Cache the ball network's candidates on every frame of the held-out valid clips, then tune
uv run --no-sync python -m backend.vision.evaluation ball-tracking --split valid --weights models/ball/ball-heatmap-f3.pt --ball-cache data/reports/ball/cache-f3 --build --threshold 0.4149
uv run --no-sync python -m backend.vision.evaluation ball-tracking --ball-cache data/reports/ball/cache-f3 --threshold 0.4149 --settings use_flow=false,restart_threshold=0.6 --sweep "associate_threshold=0.2,0.3,0.4;kick_radius_px=0,80;acceleration_px=6,10;start_threshold=0.5,0.6"
uv run --no-sync python -m backend.vision.evaluation ball-tracking --ball-cache data/reports/ball/cache-f3 --threshold 0.4149 --report data/reports/ball/tracking-f3-valid.json
# test, once
uv run --no-sync python -m backend.vision.evaluation ball-tracking --split test --weights models/ball/ball-heatmap-f3.pt --ball-cache data/reports/ball/cache-f3 --build --threshold 0.4173 --report data/reports/ball/tracking-f3-test.json
```
