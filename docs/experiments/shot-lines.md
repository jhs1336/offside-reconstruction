# Fitting a shot's painted lines together

**Date:** 2026-12-28
**Scope:** the [camera track](camera-tracking.md) rested on keyframes: frames whose own calibration was rated high or medium. It used each one's finished mapping and dropped the rest. This fits one camera to the painted-line pixels of all keyframes at once, those too weak to be calibrated alone included, and uses it to calibrate a weak incident frame.
**Code:** [`camera_tracking/shot_lines.py`](../../backend/vision/calibration/camera_tracking/shot_lines.py), called from [`pipeline.py`](../../backend/vision/calibration/camera_tracking/pipeline.py); `hold_prepared` in [`hybrid_calibration/calibrator.py`](../../backend/vision/calibration/hybrid_calibration/calibrator.py); `incident_shot_view` in [`backend/api/camera_tracking.py`](../../backend/api/camera_tracking.py); benchmark in [`shot_lines_benchmark.py`](../../backend/vision/evaluation/shot_lines_benchmark.py).
**Status:** implemented and tested; used by the app.

The idea of tracking one tripod camera on its line pixels is from [BroadTrack](https://arxiv.org/abs/2412.01721). Its code, whose licence is for research only, was not used or read.

## Result

Held-out SoccerNet GSR clips (`test`), frames whose own calibration is rated low or fails:

| Method (446 frames, 30 clips) | Calibrated | Within 5 / 10 / 20 px | Median | 90th percentile |
| --- | --- | --- | --- | --- |
| The frame alone | 87.2% | 52.9% / 61.2% / 71.7% | 4.4 px | none |
| What the app did before (track start) | 98.0% | 64.8% / 74.2% / 85.7% | 3.3 px | 25.1 px |
| **The shot's lines** | **100%** | **72.2% / 86.8% / 94.4%** | **2.7 px** | **13.5 px** |

- **Better by more than 2 px than the frame alone on 158 frames, worse on 9.**

- **On a real incident:** at frame 1647 of the Leicester clip the frame's own fit was up to 696 px off at the user's five clicks. The shot's camera is within 6 px at all of them.
- **The camera's position is now consistent.** Two different Leicester shots put it at (52.5, 14.8, 104.3) and (52.6, 15.0, 103.9) m. This settles the [3.8 m disagreement](#why-two-views-put-one-camera-38-m-apart).
- **It does not help on the Veo clip.** The network misnames the lines there, the fit notices, and the track goes on without it.

## How it works

1. Keyframes are chosen and calibrated as before, and the first track is solved from the reliable ones. Each keyframe also hands over what the detectors found in it, so nothing more is detected.
2. **One model for the shot:** a camera centre, a lens coefficient that changes linearly with the log of the focal length, and the pitch's length and width; and per frame a rotation and a focal length, tied to the next frame by the optical flow.
3. **Three rounds** with gates of 12, 6 and 3 px (at 960 wide). Each names and gates every frame's pixels under its current camera, as the single-frame fit does, then refines all parameters together (sparse Levenberg-Marquardt, Cauchy loss).
4. **Weights.** Pixels along one line share their errors, so a marking counts as 4 measurements per frame however long it is. A keyframe's own mapping, made from the same pixels, keeps a tenth of its weight.
5. **A calibration the user saved** weighs four times what it did, its frame's pixels are left out, and its pitch size is held.
6. **A shot with no reliable keyframe is rescued.** Up to six weak calibrations are each tried as the only anchor, and the one whose camera the shot's pixels agree with most is kept. The track says so.
7. **When the names are wrong, the fit is dropped.** At least 80% of the paint the network named must lie on its marking.

**A weak incident frame** is then calibrated as the shot's camera sees it. It is not fitted again: its pixels are in the shot's fit already, and on their own they would let it slide. It is rated medium when the lines hold the camera **firmly** (95% of the named paint over the shot, and 90% in the frame, on its marking), otherwise low. With corrections by the user, the frame is still fitted through them, starting from the track.

## Data and protocol

- **Clips:** the first 30 of `valid`, for every choice, and the first 30 of `test`, scored once at the end. Two windows of 8 s per clip, every 10th frame.
- **Score:** the frame's worst annotated marking, px at 960 wide, with either end allowed. Only markings whose annotation is consistent count, as in [the acceptance experiment](calibration-validation.md): a fit to the annotations themselves must meet them within 5 px. Frames with fewer than two are left out.
- **Compared:** the frame's own calibration (`own`), the old track (`track`), what the app did before (`track start`: the frame fitted again from the track), and the new one (`shot`).
- **On the safe side:** an evaluated frame's own pixels are usually not in the fit. In the app the incident frame is always a keyframe.

## Choices on `valid`

Weak frames (305 of 1,258):

| Method | Calibrated | Within 5 / 10 / 20 px | Median | 90th percentile |
| --- | --- | --- | --- | --- |
| Own | 91.5% | 37.4% / 73.8% / 82.6% | 6.5 px | 773 px |
| Old track | 93.1% | 14.1% / 55.7% / 83.9% | 9.4 px | 34 px |
| Track start (before) | 100% | 45.6% / 83.6% / 92.8% | 5.4 px | 14.3 px |
| **Shot** | **100%** | **53.4% / 85.6% / 94.8%** | **4.6 px** | **12.2 px** |

- **Firm or not** (chosen here): 164 firm frames are within 10 px 93% of the time and within 20 px always; the other 141, 77% and 89%.
- **Frames that did well alone** gain a little too: 92.4% within 10 px against 88.8% for their own calibrations. For those rated medium it is 92% against 83%. The app keeps their own; see [below](#not-done).
- **The settings are on a plateau** (one window of each clip, within 10 px, weak / other frames, scored before inconsistent annotations were left out, so lower than above): 4, 8 and 64 measurements per marking gave 85 / 89%, 85 / 88% and 82 / 84%; no keyframe weight 84 / 86%; a wider first gate 84 / 87%; the pitch size held 80 / 85%.
- **More frames did not help.** Adding every tenth frame to the keyframes changed nothing beyond noise, so the app detects nothing extra.

## Held out (`test`)

The weak frames are in the table at the top. The rest was less clear-cut than on `valid`:

- **Firm says less:** 328 firm frames are within 10 px 88% of the time, the other 118, 83% (before this work: 84% and 48%). Over both sets it is 90% and 80%. That is still what a medium rating means (88% for frames rated medium on their own), so the rule stays.
- **Rescued shots:** 3 windows, 61 frames, all within 10 px. Before, 34%.
- **Frames that did well alone** (808) gain nothing: 92.1% within 10 px against 92.2%.
- Every window's lines passed the 80% check, on both sets.

## Why two views put one camera 3.8 m apart

[Penalty-area and midfield frames](camera-model.md) of the Leicester clip put the same camera at 48.7 and 52.6 m along the pitch. One shot pans over both (frames 285 to 1034), so it was fitted as a whole, and in parts:

| Fitted | Camera along / up / across (m) | Median error at the user's clicks, frames 736 and 812 (px of 1280) |
| --- | --- | --- |
| Whole shot | 52.5 / 14.8 / 104.3 | 3.7 and 2.6 |
| Penalty-area frames only, together | 52.2 / 14.7 / 104.1 | 3.6 and 3.7 |
| Midfield frames only, together | 52.5 / 15.0 / 104.8 | 8.4 and 7.7 |
| Whole shot, no lens | 52.5 / 14.8 / 104.6 | 5.2 and 4.7 |
| Whole shot, pitch held at 105 x 68 m | 52.6 / 14.8 / 105.2 | 4.2 and 5.5 |
| Old track (keyframes and flow) | 52.3 / 14.9 / 104.5 | 7.0 and 6.9 |

So the midfield views were right and the single penalty-area frames wrong, and neither the pitch length nor the lens model is the cause. **One penalty-area frame cannot tell the camera's position from its zoom and lens**; several of a panning shot can. The mapping of the ground was good all along (3.9 px at the same clicks). What suffers in a single frame is the camera itself, and with it heights above the ground.

## Known limitations

- **It needs names.** On footage the network cannot read (Veo), it changes nothing. See [the options](../veo-calibration-options.md).
- **A camera that moves.** One centre is assumed for the shot.
- **Few rescued shots.** 4 of 120 windows had no reliable keyframe. All 82 weak frames in them came out within 10 px, but that is too few shots to call them firm.
- **Saved single-frame cameras keep their bias.** A track through a saved calibration follows it, position included.
- **Time:** on the laptop, the whole solve of a 5 s shot took 1.3 s, and 2.6 s with the check of a saved automatic calibration ([second opinion](second-opinion.md)). A 30 s shot took 19 s, with other work running.

## Not done

- **Medium-rated incident frames could use the shot too,** but only one of the two sets says it helps: 83% to 92% within 10 px on `valid`, 91% to 91% on `test`. The app would also have to follow the camera before saving the pitch, about half a minute more for every such incident.

## Reproduce

```bash
# Fill the cache (about 40 s a window; --part i/n shares the work), then score it
uv run --no-sync python -m backend.vision.evaluation shot-lines --split test --cache data/reports/shot-lines-cache --build
uv run --no-sync python -m backend.vision.evaluation shot-lines --split test --cache data/reports/shot-lines-cache --report data/reports/shot-lines-test.json
```
