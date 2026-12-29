# Ground positions from the feet

**Date:** 2026-11-29
**Scope:** put every detected or tracked person on the pitch where they actually stand, from their feet rather than the bottom of their box. This is the first link between player detection ([player-detection.md](player-detection.md)) and pitch calibration ([camera-model.md](camera-model.md)). It must not pretend that the visible feet of a person in the air are where they stand.
**Code:**
- [`backend/vision/ground_positions`](../../backend/vision/ground_positions), a separate component:
  - `pose.py`: 2D body keypoints on each person's box (SynthPose ViTPose-B, half precision on a GPU, DARK sub-pixel decoding);
  - `networks.py`: which pose network is used, and each one's settings;
  - `skeleton.py`: which keypoints are feet, and their heights above the pitch when the foot is flat;
  - `projection.py`: image points to the pitch at a height, and the height of a point over a known pitch spot (full camera, or homography and image scale);
  - `contact.py`: one frame: feet, hips, mask and box estimates, their measured error models, the choice;
  - `temporal.py`, `track.py`: along a track: hidden feet filled in, the ground path, lifted feet, jumps;
  - `frame.py`, `observe.py`: one frame's detections; keypoints collected while the tracker reads frames;
  - `models.py`: the stored result; `overlay.py`, `__main__.py`: debug drawing and the command line.
- [`backend/vision/evaluation/ground_position_cache.py`](../../backend/vision/evaluation/ground_position_cache.py) and [`ground_position_benchmark.py`](../../backend/vision/evaluation/ground_position_benchmark.py): the `ground-positions` command.
- API: [`backend/api/ground_positions.py`](../../backend/api/ground_positions.py), `ground_position_models.py`; the tracking job (`player_tracking.py`) estimates the tracked people's keypoints.
- UI: `apps/web/src/ground/`, used by the **Player detection** view (incident frame) and the **Frame sequence** view (tracks).

**Status:** implemented and tested. Since 2026-12-22 the keypoints come from RTMPose-l instead of SynthPose-B ([Experiment 5](#experiment-5-rtmpose-l-instead-of-synthpose-b)); the figures below are SynthPose-B's.

- **The box is systematically off.** On three unseen matches (GSR `test`, scored once), where both feet are seen, the box's bottom centre lands a median **0.51 m** from the feet, and **0.52 m nearer the camera on average**. Its bottom edge sits a median 5 px (5% of the person's height) below where the feet meet the pitch: the nearer foot's lowest pixel plus the box's slack.
- **The feet are no noisier than the detector's boxes** frame to frame: median 0.065 against 0.062 m, 90th percentile 0.227 against 0.229 m, on `test`.
- **Hidden feet:** one foot, the hips and the mask land a median 0.23, 0.24 and 0.35 m from the two-feet position. A gap filled along the track lands 0.02 m off for one hidden frame and 0.10 m for a whole second. Every position carries a covariance from these errors; on `test`, 40-45% of errors fall inside the one-sigma ellipse (39% expected), so the stated uncertainty is right or slightly cautious.
- **Along tracks**, 95% of positions come from the feet, 4% from filled gaps, and 1.5% from the hips, mask or box.
- **Jumps** are found along tracks and kept apart: the ground position follows the straight line from take-off to landing, and the feet are placed above it at their measured height (exact on synthetic jumps to a few cm). Of the 9 jumps flagged in the 44 `valid` and `test` clips, 5 are clear headers, 2 are players turning on the spot and 2 are unclear. Recall is not measured: real headers in a crowd can be missed.
- **What is not measured:** there is no truth for where a broadcast player's feet are, so everything is measured against the feet themselves, against smoothness, or by eye.

## Question

The bottom centre of a person's box is the usual ground position, and it is wrong in ways that matter at broadcast distance:

- the box's bottom is the lowest pixel of either foot, or of a leg stretched towards the camera: the nearer foot, not the person;
- boxes, drawn by people or by a detector, are loose by a few pixels. Along the view, one pixel is 5 to 20 cm on the pitch;
- a lifted foot (a stride, a kick, a jump) is above the pitch, and its pixel taken as on the pitch lands too far from the camera, by its height times the camera's distance over its height (2.5 to 5 for a main camera). A 0.4 m jump moves the person 1 to 2 m.

The task asked for: (1) 2D body keypoints; (2) the visible ankle and foot keypoints; (3) the ground-contact point from them; (4) that point through the calibration; (5) the pitch coordinates stored. Hidden feet were to fall back on the mask's lower boundary or a temporal estimate, with lower confidence. An airborne player's horizontal ground projection was to be tracked separately from their elevated feet.

## Method

**1. Keypoints.** COCO's 17 keypoints stop at the ankle, which is 7 to 9 cm up and over the back of the foot. The pose network is SynthPose (`stanfordmimi/synthpose-vitpose-base-hf`, Apache-2.0): ViTPose-B fine-tuned on synthetic people to give 52 keypoints. Besides the COCO ones, these include both malleoli, the heel (calcaneus), the fifth metatarsal head, the second toe and the big toe of each foot. It loads with `transformers` (already installed for RF-DETR), so no new dependency. Each box is cropped to the network's 192×256 input (padded by a quarter, widened to 3:4). Heatmap peaks are refined with DARK (a Taylor step on the log of the blurred heatmap, ViTPose's own test setting). On the Arc GPU, half precision runs about 180 people a second, against 25 in single precision. A 17-person frame takes 0.2 s with cropping and decoding.

**2. Visible feet.** A keypoint is seen when its heatmap peak is at least 0.5. A foot is used when any of its seven points is seen.

**3. Ground contact.** Each seen foot point is on the ray through its pixel at its height above the pitch with the foot flat (assumed, in a boot: malleoli 8-9 cm, heel marker 4 cm, forefoot markers 3 cm). The ground under it is where that ray meets that height, dropped to the pitch. The ankle points and the sole points are averaged separately, and the foot is the mean of the two. The person is midway between their feet, or at the one foot seen.

**4. Through the calibration.** With the calibration's camera (`camera_model`; calibrations carry one), a point at height `h` is exact: the ray meets the plane `y = h`. With a homography alone, `h` is turned into pixels with the local image scale across the view and the point moved down by that much. That is close for centimetres and is said in the result.

**5. Stored:** pitch metres (`x` along from the left goal line, `z` across from the top touchline), the image point, the method, the feet (each with its pitch point and, along tracks, its world position and height), a covariance, the worst one-sigma error and a confidence (`high`: both feet; `medium`: one foot, hips, mask, or a gap filled along the track; `low`: box, or a long gap).

**Hidden feet.** Every fallback that the frame supports is made, and the one with the smallest predicted error for this person is kept:

- **hips**: their midpoint, at their usual height (0.89 m, measured below);
- **mask**: the lowest 4% of the person's segmentation mask (the bottom band's mean column, at each column's lowest pixel), taken as on the ground;
- **box**: the bottom centre.

Along a track, a gap is filled by interpolating between the nearest frames with feet, up to 1 s apart, and carried on at the track's velocity for 0.4 s at its ends. That is kept when its predicted error is smaller than the frame's own fallback's.

**Error models.** Each method's error was measured against the two-feet position of people whose feet were seen. It is modelled as a part proportional to the person's height in pixels (through the calibration's local scale, so it grows with distance) plus a part in metres. The two coefficients were fitted to the squared errors. They were then scaled together so that 39% of errors fall inside the one-sigma ellipse, as for a Gaussian in 2D, since the long tail pulls a squared-error fit up.

**Along a track: lifted feet and jumps.** One frame cannot tell a lifted foot from a planted one. A track can, because a lifted foot only ever looks further from the camera than it is:

1. *Ground path.* For each frame, the foot nearer the camera is the better guess of a planted foot. A local straight-line fit over ±0.5 s goes through those points. Points beyond it away from the camera by more than 1.5 sigma get little weight, so lifted feet do not pull it out.
2. *Foot heights.* Each seen foot's height is where its ray passes over the path, at the path's depth. A foot 0.15 m or more up is lifted. Its horizontal position is its ray at the path's depth (not where the ray meets the pitch), and its world position is that point at its height. The person's ground position is midway between their feet's horizontal positions, so a lifted swing foot no longer drags it away from the camera.
3. *Jumps.* A run of frames is airborne when every seen foot is at least 0.2 m up for at least 0.16 s, with both feet seen at least once, **and** the hips and shoulders are at least 0.3 m above their usual height in the track. Keypoints that wrongly land on another player's feet, or in a motion blur, lift the feet but not the body. The run is grown out to where the lower foot is back below 6 cm, so take-off and landing are the last and first frames on the ground. A jump also cannot lift the lower foot much beyond the ballistic `g T²/8` plus a tuck of the legs (0.35 m).
4. *In the air* nothing pushes a person sideways. Their horizontal ground projection moves in a straight line at constant speed from take-off to landing: the path is fitted again without the flight's frames and interpolated across them. Their feet are measured over that line, so the feet are stored with their heights and the ground position is not taken from them. This needs the full camera; a homography has no heights to trust.

## Data and protocol

There is **no ground truth for where a broadcast player's feet are**. GSR's own pitch positions (`bbox_pitch`) are the annotated box's bottom centre through GSR's camera, smoothed along each track: the very estimate this replaces. So the protocol measures what can be measured:

1. **Agreement with the feet.** Where both feet are seen, how far each other estimate lands from the feet, and in which direction. This gives every fallback's error and the box's bias, assuming the feet are right.
2. **Frame noise.** A person's ground position moves smoothly. Along each annotated track, each frame's estimate is compared with a quadratic fitted to the frames within ±0.5 s, itself left out. Every estimate meets the same reference cameras, so the cameras' own jitter is common to all.
3. **Geometry**, exactly, on synthetic people seen through a known camera: standing, a lifted foot, a 0.5 m header jump, hidden feet (`tests/unit/test_ground_positions.py`).
4. **Jumps**, by eye: candidate jumps in set pieces, labelled from the frames.

**Data.** SoccerNet GSR (25 fps, 1080p), annotated boxes, track IDs and pitch lines. The annotated boxes keep detection errors out. Each clip's first 200 frames (8 s, the app's tracking window) are used:

- `valid`, for every choice: 26 clips from all three matches (SNGS-021 to 032 of match 2, and every third clip of matches 3 and 5). That is 5,200 frames and 86,341 people. The segmentation detector ran on every fifth frame.
- `test`, scored once with the chosen settings: every third clip of each of its three matches (18 clips).
- `train`, for the jumps only: windows of 6 s centred on the annotated action of the 12 corner, clearance and free-kick clips, where headers happen.

**Reference cameras.** Each frame's camera is fitted to its annotated pitch lines and goal frames (`camera_ceiling.annotation_camera`, started from the homography GSR's box positions imply). Fitted alone, cameras jumped from frame to frame. So the clip's camera centre is fixed at the median of the frames' centres, each frame's rotation and focal length are refitted with it to reproduce that frame's own view, and those are smoothed over ±6 frames. A frame is left out when the people's offset from GSR's own positions jumps by more than 0.15 m against the frames around it. The two calibrations differ by a steady half metre at times (pitch size), which does not matter here.

**Detector boxes.** The annotated boxes are smoother than any detector's (annotators interpolate). For the frame-noise comparison, the detector's own boxes come from the player-tracking cache, on the 6 valid clips it holds.

## Experiment 1: the box against the feet (`valid`)

Where both feet are seen (61,383 people):

- the box's bottom centre lands a median **0.45 m** from the feet (RMS 0.59, 90th percentile 0.88 m);
- it is **nearer the camera**: mean radial offset −0.47 m, median −0.43 m. It is never the other way on average: the box's bottom is the lower (nearer) foot's lowest pixel, and the box's slack is below the feet, never above;
- in the image, its bottom edge is a median **5.0 px** below where the feet meet the pitch (10th-90th percentile 1.9-10.3 px), or 5% of the person's height (2-9%). At these distances a pixel along the view is 5 to 20 cm on the pitch.

## Experiment 2: frame noise and keypoint settings (`valid`)

RMS, median and 90th percentile of each estimate's distance from its track's local fit, on the same 40,141 frames (those where every compared estimate exists):

| Estimate | RMS (m) | Median | P90 | Both feet seen |
|---|---|---|---|---|
| feet, confidence ≥ 0.5 (chosen) | 0.134 | 0.068 | 0.197 | 71% |
| feet, ≥ 0.3 | 0.134 | 0.068 | 0.197 | 77% |
| feet, ≥ 0.7 | 0.138 | 0.068 | 0.202 | 58% |
| ankles only (as COCO gives) | 0.138 | 0.070 | 0.207 | 69% |
| sole points only | 0.134 | 0.067 | 0.194 | 69% |
| the foot nearer the camera, not the midpoint | 0.198 | 0.110 | 0.322 | 71% |
| annotated box, bottom centre | 0.106 | 0.050 | 0.153 | |
| GSR's own positions (smoothed along tracks) | 0.020 | 0.008 | 0.027 | |

On the 6 clips with the detector's own boxes (14,960 frames):

| Estimate | RMS (m) | Median | P90 |
|---|---|---|---|
| feet | 0.141 | 0.066 | 0.197 |
| **detector box**, bottom centre | 0.161 | 0.066 | 0.220 |
| annotated box | 0.094 | 0.047 | 0.138 |

- The feet are **no noisier than the detector's boxes**: the same median, and smaller tails. The annotated boxes are smoother still, because annotators interpolate boxes between keyframes. The app never has those.
- Some of the feet's noise is real motion: the midpoint of the feet moves with the stride. Taking the nearer foot instead switches feet at every step and is much noisier (0.11 m median), so the midpoint is used.
- **Confidence threshold.** On each setting's own frames, 0.3 adds 6 points of coverage at a noise cost (RMS 0.200 against 0.164 at 0.5); 0.7 loses 13 points for a small gain (0.138). 0.5 is kept.
- **Which foot points.** All seven points per foot and the sole points alone are equivalent; the ankles alone are slightly noisier and cover fewer people. All are used: more coverage.

## Experiment 3: fallbacks when the feet are hidden (`valid`)

Distance from the two-feet position, on people whose feet were seen. *Radial*: along the view, positive away from the camera.

| Estimate | Median (m) | RMS | P90 | Radial mean / median | Inside one sigma |
|---|---|---|---|---|---|
| one foot (each foot alone) | 0.238 | 0.344 | 0.483 | 0.00 / 0.00 | 39% |
| hips, at 0.89 m | 0.244 | 0.465 | 0.711 | −0.06 / −0.01 | 40% |
| mask, lowest 4% | 0.325 | 0.766 | 0.809 | −0.12 / −0.24 | 39% |
| box, bottom centre | 0.452 | 0.592 | 0.878 | −0.47 / −0.43 | 39% |

The fitted error models (one sigma, per axis: a share of the person's height in pixels, through the local scale, plus metres): one foot 0.020 and 0.177 m; hips 0.022 and 0.123 m; mask 0.040 and 0.092 m; box 0.044 and 0.181 m. Two feet have no reference to be scored against. They get 0.006 and 0.06 m, from their frame noise, which also holds the stride's real motion and the cameras' jitter.

Mask bands (share of the box height taken as the bottom): 2% lands a median 0.36 m off (radial mean −0.16), 4% 0.33 m (−0.12), 8% 0.28 m (−0.05). The app uses 4%, the band the error model and `test` were measured with. 8% may be slightly better.

Filling a gap along the track (interpolating between the frames either side of `g` hidden frames, scored at the middle one):

| Hidden frames | 1 | 3 | 5 | 10 | 15 | 25 (1 s) |
|---|---|---|---|---|---|---|
| Median (m) | 0.025 | 0.043 | 0.061 | 0.095 | 0.103 | 0.121 |
| RMS | 0.083 | 0.112 | 0.127 | 0.170 | 0.185 | 0.215 |

- **The hips are the best single-frame fallback**, better than the mask: a hip pixel is found well even in a crowd, and an upright person's hips are over their feet. Their usual height was measured on the same people: median **0.89 m** (quartiles 0.84 and 0.93), used instead of the 0.92 first assumed.
- **The mask** is worse than the hips here (0.33 m), with these people's feet visible, which is the mask's best case. When a foot is hidden behind someone, the mask ends at the occluder and lands further off. Neither fallback was measured on truly hidden feet, which have no reference.
- **Filling along the track** beats every single-frame fallback for gaps up to a second (above), so it is used when its predicted error is smaller. Its error model is fitted to the table: 0.2 m times the square root of the gap's length in seconds, at its middle.
- Without the feet, the method kept is the one with the **smallest predicted error** for this person. The error models make that depend on the person's size and distance, rather than on a fixed order.

## Experiment 4: lifted feet and jumps

> **Replaced on 2026-12-29:** jumps are now found from gravity and the whole body, with a probability ([airborne.md](airborne.md)). On real set pieces that finds 26 of 32 clear jumps where the rule below found 19.

**Noise floor (`valid`).** Over 61,181 grounded frames with both feet seen, the lower foot's measured height over the ground path is within ±5 cm half the time:

| Percentile | 1 | 5 | 25 | 50 | 75 | 95 | 99 | 99.5 | 99.9 |
|---|---|---|---|---|---|---|---|---|---|
| Lower foot (m) | −0.10 | −0.05 | −0.02 | 0.00 | 0.02 | 0.07 | 0.15 | 0.18 | 0.28 |

8% of seen feet are lifted (0.15 m or more): strides and kicks.

**Jumps in set pieces (`train`).** A loose rule (lower foot at least 0.15 m up for 0.12 s, nothing else) found 55 candidates in 12 set-piece windows. Each was labelled from its frames:

- one is certainly a jump: a goalkeeper leaping for a cross, 0.53 m;
- two are plausibly headers in a crowd;
- the rest are walking or running players whose foot keypoints landed on a neighbour's feet, slipped in a motion blur, or caught a stride.

Requiring the feet alone, or keeping crowded frames out (another person over the lower half of the box), did not separate them: the real jumps happen in crowds. The **body rise** did. In the false candidates, the hips and shoulders rose 0.24-0.28 m at most (keypoint slips); in the goalkeeper's leap and the plausible header, 0.34-0.35 m. With the chosen rule (0.3 m body rise), the only jump kept is the goalkeeper's (precision 1 of 1). Both plausible headers are missed. This threshold was chosen on six labelled examples, so it is a careful setting, not a measured operating point.

A missed small jump does limited harm. Its feet are still measured over the ground path and marked lifted, and the ground position is taken from their horizontal positions. It is only the airborne flag and the straight flight line that are lost.

**Jumps in ordinary play (`valid`).** With the chosen rule, 4 jumps were flagged in the 26 clips: 2 are clear headers, and 2 are players turning on the spot (false).

## Experiment 5: RTMPose-l instead of SynthPose-B

**Date:** 2026-12-22. **Outcome:** RTMPose-l is now the default. Experiments 1-4 and the results on `test` below were measured with SynthPose-B.

RTMPose-l already gave the 2D body landmarks, and did better on feet there ([pose-2d.md](pose-2d.md)). It has four points a foot (ankle, heel, big and small toe) against SynthPose's seven. The question here is narrower: does it put *people* in better places?

**Against true feet.** The point that matters is midway between the feet. Each network's constant offset is removed, and 95% intervals come from resampling people (COCO) or shots (3DSP).

| People | Measured | Median error (% of height), SynthPose → RTMPose | Off by over 5% | Difference in that share |
|---|---|---|---|---|
| 535 from COCO, shrunk to 100 px | feet | 1.20 → **0.93** | 4.9% → **1.7%** | −3.2 points [−4.9, −1.7] |
| 535 from COCO, shrunk to 60 px | feet | 1.53 → **1.36** | 10.1% → **5.4%** | −4.7 [−7.5, −2.1] |
| 4,000 real broadcast shooters (3DSP, 200 shots) | ankles | 2.67 → **2.32** | 33.6% → **23.3%** | −10.3 [−12.2, −8.4] |

- COCO's foot points are defined as RTMPose learned them, which favours it. The ankle is the same point for both, and on ankles alone it still leads: over 5% off falls from 13.3% to 7.4% at 100 px.
- **On this project's hand-labelled players the two are a tie:** only 17 have both feet fully labelled. Against SAM 3D Body run without either network's points, on 100 players, they also tie.

**On SoccerNet tracks.** Same people and frames: nine `valid` clips to choose the settings, and nine `test` clips (the first three of each match) held out.

| | `valid`: SynthPose | RTMPose | `test`: SynthPose | RTMPose |
|---|---|---|---|---|
| Both feet seen | 88.6% | **93.1%** | 90.4% | **93.5%** |
| Frame noise on the same frames, median / RMS (m) | 0.079 / 0.152 | **0.076 / 0.140** | 0.057 / 0.162 | **0.053 / 0.147** |
| Along tracks, positions straight from the feet | 94.2% | **96.2%** | 95.8% | **97.0%** |

The hips, mask and box fallbacks land about as far from the feet with either network.

**Settings that belong to RTMPose** (`networks.py`):

- **Seen** at confidence 0.4 (SynthPose 0.5): more people with both feet, and no noisier.
- **Foot heights:** ankle 10.5 cm, heel 4 cm, toes 3 cm. That is where annotators put these points, plus how much higher the network does.
- **Hips** at 0.85 m, not 0.89 m, with their own error.
- **Jumps** need a body rise of 0.27 m, not 0.3 m. At 0.3 m it missed two real headers on `valid` that SynthPose found. At 0.27 m it finds both, and it rejects the false jump that SynthPose flagged in a standing wall. In the nine `test` clips it flags four: two that SynthPose also flagged, one that looks like another player of the same jumping free-kick wall, and one false (a standing player half hidden at the frame's edge). This rests on a handful of jumps.
- **Stray foot points are dropped.** RTMPose finds a point's column and row separately, so now and then one lands far away and still looks sure. In inc_bba5 a toe landed above a clearly visible player's head and moved him 0.9 m. A point over 0.2 of the person's height from the middle of its foot is now ignored. That is 0.4-0.5% of people; 99% of feet lie within 0.11.

**On the saved incidents** (copies of 16, 221 people, appearance bodies):

- Both feet are seen on 191 people instead of 168. 17 instead of 28 are placed without feet.
- The body stands a median 7 cm from the feet along the pitch instead of 10.5 cm (difference −3.4 [−7.1, −0.8]). The bodies are fitted to RTMPose's landmarks too, so this shows consistency, not accuracy.
- Ranges shrink where feet and body now agree: 9af1 ± 51 → ± 39 cm, c454 ± 59 → ± 42 cm, c9f6 ± 46 → ± 31 cm. One grew: 5e86, ± 61 → ± 78 cm. One borderline verdict changed: a bba5 attacker without a body, from +146 ± 136 (offside) to +131 ± 132 cm (indeterminate).
- Of the 12 people moved furthest, looked at by eye, RTMPose is plainly closer on about four, where SynthPose used the player in front or one foot of two. It was plainly wrong on one, the stray toe above, since fixed. The rest are unclear, mostly hidden feet.

**Cost.** About the same on an incident frame (0.23 against 0.24 s for 11 people). On tracks RTMPose handles 57 people a second against 74.

**Not settled.** There is still no truth for where a broadcast player stands. The `test` clips were scored before the stray-point rule was added and again after it; the figures in the table did not change. Whole tracks were not run again on the saved incidents.

**Going back.** Set `DEFAULT_NETWORK = "synthpose-b"` in `networks.py`, or `OFFSIDE_GROUND_POSE=synthpose-b` for one run of the backend. Saved records name their network and are read with its settings, so nothing needs converting either way. Saved incidents keep the positions they have until they are worked out again.

## Results on `test`

Scored once, with the settings chosen on `valid`: 18 clips (every third of each match), 3,600 frames, 54,702 people.

**The box against the feet** (38,085 people with both feet seen): median distance **0.51 m** (RMS 0.65, P90 0.96), radial mean **−0.52 m** (median −0.49): nearer the camera, as on `valid`. The box's bottom edge is a median 5.1 px (4.8% of the height) below where the feet meet the pitch.

**Frame noise** (32,176 frames with the detector's boxes too):

| Estimate | RMS (m) | Median | P90 |
|---|---|---|---|
| feet | 0.175 | 0.065 | 0.227 |
| detector box | 0.185 | 0.062 | 0.229 |
| annotated box | 0.110 | 0.046 | 0.157 |

**Fallbacks** against the two-feet position:

| Estimate | Median (m) | RMS | P90 | Radial mean | Inside one sigma |
|---|---|---|---|---|---|
| one foot | 0.232 | 0.338 | 0.466 | 0.00 | 45% |
| hips | 0.240 | 0.484 | 0.742 | −0.08 | 45% |
| mask, lowest 4% | 0.353 | 0.860 | 0.883 | −0.15 | 44% |
| box | 0.512 | 0.654 | 0.960 | −0.52 | 40% |

Gaps filled along the track: median 0.024 m for one hidden frame, 0.081 m for 10, 0.100 m for 25 (RMS 0.09, 0.18, 0.20). The hips' height was again 0.88 m (median). Along the tracks, 94.7% of positions came from the feet, 3.7% from filled gaps, 0.7% from the hips, 0.1% from the mask and 0.7% from the box.

**Lifted feet and jumps.** The lower foot's noise floor matches `valid` (99th percentile 0.16 m, 99.9th 0.31 m); 6% of seen feet were lifted. Five jumps were flagged in the 18 clips:

- three are clear headers, two of them the two players of one aerial duel;
- one is a player turning on the spot (false);
- one is unclear: a group of players celebrating, possibly bouncing.

## Use in the app

- **Incident frame** (Player detection view): *Find where they stand* runs the pose network on the saved detections (their masks too) and puts each person on the pitch through the frame's calibration (its camera when it has one). Saved as `ground_positions.json`, tied to the detections and calibration used; `GET` says `stale` when either changed. One frame cannot tell who is in the air, so `airborne` is `null` there.
- **Tracks** (Frame sequence view): the tracking job also runs the pose network on every tracked frame's people while the frame is at hand (about 0.2 s a frame), saved as `player_track_poses.json`. With a camera track, the track positions are computed at the end of the job, or as soon as the view finds them missing or stale (`player_track_positions.json`). There are no masks along tracks (the tracker's detector runs without them), so hidden feet fall back to the gap, the hips or the box.

## Limits and next steps

- **No truth for the feet.** Everything above measures against the two-feet position or against smoothness. The feet's own systematic error (the assumed foot-point heights, the network's bias on small players) is not measured. A few hand-placed foot contacts on real frames, or a multi-view dataset with 3D poses (FIFA's WorldPose, on request), would measure it.
- **Jumps** are found reliably only when the body visibly rises 0.3 m: real headers in a crowd are sometimes missed, and the rule rests on a handful of labelled examples. A pose network trained on football (or a 3D pose prior) would help most.
- **Each foot is placed at the body's depth** when lifted. Feet 0.2 m apart along the view put each lifted foot's height a few cm off (the synthetic jump: ±3 cm).
- **Keypoints on detector boxes** were not measured; the benchmark uses annotated boxes. The app runs the network on the detector's boxes.
- **Hidden feet** were not measured as hidden: the fallbacks are scored on people whose feet are visible.

## Reproduce

```powershell
# Experiment 5: run RTMPose-l on the cached people of a split, and score it like SynthPose
uv run --no-sync python -m backend.vision.evaluation ground-positions --split valid --network rtmpose-l-halpe26 --build --clips SNGS-021,...
# Cache keypoints and reference cameras (valid: the clips listed above; test: every third clip per match)
uv run --no-sync python -m backend.vision.evaluation ground-positions --split valid --build --clips SNGS-021,... --frames 200 --mask-step 5
# Choose on valid (keypoint settings, mask bands, error models)
uv run --no-sync python -m backend.vision.evaluation ground-positions --split valid --sweep --report data/reports/ground-positions-valid.json
# Score once on test with the chosen settings
uv run --no-sync python -m backend.vision.evaluation ground-positions --split test --report data/reports/ground-positions-test.json
```

Reports: `data/reports/ground-positions-valid.json` (with the sweep), `-valid-final.json` (the chosen settings), `-test.json`.
