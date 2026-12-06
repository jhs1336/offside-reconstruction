# 3D bodies over consecutive frames

**Date:** 2026-12-05/06
**Scope:** approaches A, B and C reconstruct each person from one frame (B can add neighbours). The question here is whether **using a sequence of frames gives more stable and more geometrically consistent bodies than reconstructing each frame on its own**, and which way of using it does that best.

**Code:**

- [`backend/vision/reconstruction/temporal`](../../backend/vision/reconstruction/temporal), with these modules:
  - `sequence`: the per-person input and output, a Kalman smoother;
  - `placement`: one size per person, the depth along the ray;
  - `smoothing`: the SAM-Body4D recipe;
  - `fit`: approach C over a sequence;
  - `methods`, `metrics`;
  - `frame`: the app's use.
- The lifters (VideoPose3D, MotionBERT) were measured below and then **removed** from the code: they lost clearly. Their results stay here as the negative result.
- API: approach C with `frames=N` (`backend/api/body_sequences.py`). UI: style C's **Neighbouring frames** option.
- Evaluation: [`temporal_body_benchmark.py`](../../backend/vision/evaluation/temporal_body_benchmark.py) (`temporal-bodies prepare|holdout|labelled|report`).

**Status:**

- Built and measured on 5 incidents (65 tracked people, 978 person-frames) against held-out 2D landmarks, with stability and ground measures.
- Unit-tested on a stand-in walking body; the API is tested, and the app path was run on a real incident.
- **Hand labels:** projections are cached for the 24 sample people on tracked incidents. Only 7 of them are labelled so far: a first look, not a result (below).

## Video methods looked at

| Method | What it is | Used? |
|---|---|---|
| VIBE (2020), TCMR (2021), GLoT (2023) | Image features per frame and a temporal network, regressing SMPL | No. They need the SMPL body model, which is behind a registration (non-commercial licence), and they give SMPL, not the MHR mesh the other approaches share. They regress a camera-frame body, so they would need the same placement as A. |
| WHAM (2024) | ViTPose 2D sequence and image features into SMPL motion, foot contact, world trajectory via SLAM | No, for the same SMPL reason. Its world trajectory and contacts are what our calibration, camera track and ground positions already give, more directly. Worth running if SMPL is registered: it is the strongest published temporal mesh method. |
| **VideoPose3D** (Pavllo et al. 2019) | Temporal convolutions over 243 frames of 2D keypoints, to the 17 Human3.6M joints | **Yes**, the COCO-keypoint checkpoint |
| **MotionBERT** (Zhu et al. 2023) | Spatio-temporal transformer over up to 243 frames of 2D keypoints and confidences, to the 17 Human3.6M joints | **Yes**, the Human3.6M fine-tuned checkpoint. The in-the-wild one is only on OneDrive. |
| **SAM-Body4D** (Gao et al., Dec 2025) | SAM 3D Body per frame, consistent masks from SAM 3, occlusion inpainting, shape and scale fixed to one frame's, Kalman smoothing of the pose | **Yes, the smoothing part** (our masks come from the detector and tracker; no inpainting). Its paper reports no stability numbers. |
| **Motion retargeting via SAM 3D Body** (Tu et al., Dec 2025) | SAM 3D Body per frame, shape and scale averaged over the track, then sliding-window optimisation of the MHR latents with velocity and acceleration penalties | **Yes, as the idea behind the temporal fit**. Ours fits in the world through the calibrated camera, with C's ground and prior terms, not in the latent space alone. Its paper reports no numbers either. |

## The methods compared

Every method gets the same per-frame inputs, along each person's player track:

- the camera track's camera of each frame;
- the track's box;
- the tracked ground position;
- RTMPose-l's landmarks, run on the track's box in every frame;
- SAM 3D Body's estimate in each frame of the window, prompted with the box and the detector's mask only (`prompts=none`), so the estimates do not depend on which landmarks are hidden.

| Name | What it does |
|---|---|
| **A, per frame** | The baseline: SAM 3D Body in every frame on its own, each frame with its own shape, size and contact placement |
| A, one size | Shape and scale parameters locked to the sequence's mean; one height per person (the median of the frames' contact heights); in each frame, the depth along the camera ray at which the lowest point touches the pitch (or the tracked airborne height) |
| A, one size, depth 2 Hz | The same, with that depth smoothed (constant-velocity Kalman smoother, cut-off 2 Hz) |
| A, smoothed 8 / 4 / 2 Hz | The same, with the joint angles and the whole body's world rotation smoothed too (quaternions, sign-continuous): SAM-Body4D's recipe |
| C, per frame | Approach C in every frame on its own |
| C, one size, no motion terms | C over the sequence with one height, nothing tying frames together otherwise |
| **C, temporal σ** | C over the sequence: one height, and the acceleration of every fitted landmark in the world as an energy term (spread σ m/s², robust) |
| C, temporal 100, skate | The same, with a foot on the ground in two consecutive frames (by the start's own feet) not allowed to slide |
| VideoPose3D, MotionBERT | 2D-to-3D lifting over the whole track (up to ±100 frames), then one size and the depth from ground contact (the lower ankle 8 cm up), smoothed at 2 Hz |

**The lifters and broadcast footage.** Both were trained on Human3.6M: one indoor person, 300-500 px tall, filmed by a static camera. A player is 40-150 px tall in a panning broadcast frame. Each player's 2D sequence is therefore re-imaged by a virtual camera:

- at the real camera's centre, fixed in the world for the sequence;
- looking at the player's mean direction;
- with a focal length that makes them 400 px tall in a 1000 px image.

Every landmark's ray goes through its own frame's camera into that view. The lifted skeleton comes back into pitch axes through the virtual camera's rotation.

## Measures

- **Held-out landmarks** (in the image; as approach C's test). Each person's common landmarks (the 13 all methods have: pelvis, shoulders, elbows, wrists, hips, knees, ankles) are split into three folds, hidden in two ways:
  - `landmarks`: the same landmarks hidden in every frame (an occlusion that lasts);
  - `bursts`: each landmark hidden in runs of 4 consecutive frames (a flicker or short occlusion).

  A fold hides its landmarks whatever their confidence. Hiding only the confident ones left the same landmark visible in frames where it was less sure; the lifters interpolated from those, which was found and fixed. Methods are scored on the hidden landmarks with confidence ≥ 0.5, as a share of the box height. *vs A* is the mean over people of each person's mean hidden error minus A's, with a 95% interval from resampling people.

  This test is fair to smoothing. A-type methods never see the landmarks, so the 2D model's own noise is independent of their errors: it adds the same amount to every method's squared error and does not favour following it frame by frame.
- **Stability:**
  - the pelvis's acceleration in the world (*root*);
  - the other landmarks' acceleration about the pelvis (*pose*);
  - the bones' length spread over the frames (*bone CV*);
  - the height's spread;
  - foot sliding: an ankle's horizontal speed while within 13 cm of the pitch in two consecutive frames;
  - the projected landmarks' acceleration in the image, in median box heights per s², beside RTMPose's own (9.85).
- **Geometry:**
  - the lowest point's height where the person is not known to be airborne;
  - the ankles' middle from the tracked ground position.

**Data.**

- **Incidents.** Five calibrated incidents with a camera track, player tracks and tracked ground positions, windows not overlapping: Leicester frames 0, 38, 724 and 1647, and Chelsea 53.
- **People.** Everyone tracked through the incident frame (matched to its detection): 65 people.
- **Frames.** SAM 3D Body in ±8 frames (17, 0.7 s), 978 person-frames; RTMPose over up to ±100 frames.
- **Folds.** The fast methods (A variants, lifters) were run in all three folds of both designs. The C variants were run in one fold of each, at about 16 minutes per variant and fold.

## Results

### Without the 2D landmarks: SAM 3D Body made consistent

(3 folds × 2 designs; the A variants never see the landmarks, so the designs agree.)

| | Hidden median | Within 5% | vs A (95%) | Root accel. | Pose accel. (p90) | Bone CV | Height sd | Sliding | Image accel. | Floating > 5 cm |
|---|---|---|---|---|---|---|---|---|---|---|
| **A, per frame** | 0.0170 | 0.929 | | 48.8 | 19.9 (77) | 0.024 | 2.5 cm | 1.41 m/s | 9.56 | 0% |
| A, one size | 0.0173 | 0.928 | +0.0005 [+0.0003, +0.0008] | 49.9 | 19.3 (77) | 0.016 | 0 | 1.75 | 9.73 | 0% |
| A, one size, depth 2 Hz | 0.0173 | 0.928 | +0.0005 [+0.0003, +0.0008] | **12.9** | 19.3 (77) | 0.016 | 0 | 1.24 | 9.73 | 2.1% |
| **A, smoothed 8 Hz** | 0.0174 | 0.927 | +0.0005 [+0.0002, +0.0009] | 12.9 | **11.9** (47) | 0.015 | 0 | 1.17 | 8.62 | 2.0% |
| A, smoothed 4 Hz | 0.0183 | 0.921 | +0.0015 [+0.0009, +0.0021] | 13.0 | 5.9 (23) | 0.013 | 0 | 1.15 | 7.98 | 1.5% |
| A, smoothed 2 Hz | 0.0214 | 0.889 | +0.0049 [+0.0037, +0.0062] | 13.6 | 2.6 (10) | 0.011 | 0 | 1.32 | 7.51 | 1.1% |

Accelerations are in m/s²; image acceleration is in box heights per s².

1. **The body's travel is where per-frame reconstruction jitters most.** Each frame's contact placement sets its own size, and so its own depth along the ray: the pelvis accelerates at 49 m/s² (median) where a player's centre of mass rarely exceeds 5-10. Holding one size and smoothing the depth (2 Hz) brings that to 13, for a cost of 0.0005 of the box height on held-out landmarks (about 0.5 px).
2. **Smoothing the pose at 8 Hz is free.** At the same image cost it nearly halves the pose's jitter (19.9 → 11.9 m/s²; the 90th percentile 77 → 47). At 4 Hz and below the smoothing removes real motion: the image errors grow (+0.0015 at 4 Hz, +0.0049 at 2 Hz), while the jitter keeps falling. A running stride is about 1.5 Hz, and a kick or a change of direction much faster.
3. **One size makes the bones rigid** (bone CV 0.024 → 0.016, height 2.5 cm → 0 spread). The remaining bone CV is the MHR pose itself (the shoulders' and hips' widths change with the joints).
4. Feet slide less with the depth smoothed (1.41 → 1.24 m/s). The rest is the per-frame pose: SAM 3D Body's feet are not tied to the ground from frame to frame.

### With the 2D landmarks: approach C frame by frame and over the sequence

(1 fold of each design.)

| | Hidden median | Within 5% | vs A (95%) | *bursts* vs A | Seen median | Root accel. | Pose accel. (p90) | Image accel. | From ground position |
|---|---|---|---|---|---|---|---|---|---|
| A, per frame | 0.0172 | 0.930 | | | 0.0169 | 48.8 | 19.9 (77) | 9.56 | 0.21 m |
| C, per frame | 0.0194 | 0.923 | −0.0013 [−0.0042, +0.0014] | −0.0024 [−0.0051, −0.0001] | 0.0123 | 63.6 | 29.8 (133) | 12.22 | 0.12 m |
| C, one size, no motion terms | 0.0189 | 0.931 | −0.0020 [−0.0050, +0.0008] | −0.0034 [−0.0060, −0.0010] | 0.0121 | 57.4 | 28.3 (127) | 11.92 | 0.11 m |
| C, temporal 30 m/s² | 0.0189 | 0.924 | +0.0001 [−0.0023, +0.0026] | −0.0012 [−0.0038, +0.0017] | 0.0135 | 7.1 | 8.8 (27) | 6.61 | 0.14 m |
| **C, temporal 100 m/s²** | 0.0185 | 0.931 | −0.0010 [−0.0036, +0.0015] | **−0.0025 [−0.0047, −0.0002]** | 0.0125 | 13.4 | 15.2 (55) | 8.78 | 0.13 m |
| C, temporal 300 m/s² | 0.0187 | 0.935 | −0.0019 [−0.0048, +0.0006] | −0.0032 [−0.0056, −0.0010] | 0.0122 | 22.3 | 21.6 (88) | 10.52 | 0.13 m |
| C, temporal 100, skate | 0.0203 | 0.914 | +0.0017 [−0.0005, +0.0039] | +0.0012 [−0.0010, +0.0034] | 0.0141 | 13.9 | 15.4 (57) | 8.73 | 0.16 m |

Under `landmarks` (hidden throughout), every C variant was within noise of A: −0.0003 to +0.0026, all intervals including zero. The skate term held the feet still (sliding 1.96 → 0.47 m/s), but cost the image.

5. **Approach C frame by frame amplifies the 2D model's jitter.** It fits each frame's landmarks: the pose accelerates 50% more than A's, and the projected landmarks accelerate more than RTMPose's own (12.2 vs 9.85). It is closer to the landmarks it was given (seen 0.012) and to the ground position (0.12 m), but frame to frame it is the least steady method.
6. **Over the sequence, approach C keeps its accuracy and loses the jitter.** At 100 m/s²:
   - the pose's jitter is half of C's per frame and below A's (15 vs 30 and 20);
   - the body's travel is a quarter of A's (13 vs 49);
   - the projection is steadier than RTMPose's (8.8 vs 9.85);
   - it agrees with held-out landmarks at least as well as either per-frame method, and better than A where landmarks are missing for a few frames (−0.0025, the interval excluding zero);
   - its feet stay as near the ground positions as C's (0.13 m vs A's 0.21).

   30 m/s² is steadier still, but gives back the image agreement where landmarks stay hidden; 300 hardly smooths. **100 m/s² is the default.**
7. **Where landmarks stay hidden throughout, no method recovers them better than SAM 3D Body's own image prior.** All C variants are within noise of A there. The sequence does not see what no frame shows.
8. **A foot-sliding term costs more than it gives.** Without a reliable contact signal it pins feet that are moving. The tracked ground positions' "planted" flags are not one: both feet are "planted" in 57% of frames while the ground position moves at a median 3.7 m/s. Off by default.

### The lifters

(3 folds × 2 designs.)

| | Hidden median | Within 5% | vs A (95%) | Seen median | Root accel. | Pose accel. | Bone CV |
|---|---|---|---|---|---|---|---|
| VideoPose3D, `bursts` | 0.0493 | 0.508 | +0.0439 [+0.0365, +0.0524] | 0.0432 | 19.7 | 4.5 | 0.025 |
| MotionBERT, `bursts` | 0.0321 | 0.617 | +0.0488 [+0.0304, +0.0708] | 0.0230 | 18.9 | 6.6 | 0.036 |
| VideoPose3D, `landmarks` | 0.0484 | 0.520 | +0.0430 [+0.0349, +0.0524] | 0.0433 | 15.2 | 4.9 | 0.024 |
| MotionBERT, `landmarks` | 0.0806 | 0.327 | +0.0998 [+0.0746, +0.1303] | 0.0189 | 16.7 | 4.8 | 0.041 |

9. **The lifters are the steadiest poses and the least faithful to the image.**
   - Even on landmarks they were given, VideoPose3D's skeleton is 4% of the box height off, from Human3.6M's joint definitions and a 2D-only input. MotionBERT's is 2%. SAM 3D Body plus the fit is at 1.2-1.7%.
   - Hidden landmarks are 2-5 times worse than A's.
   - A joint missing in every frame is the lifters' weak point. MotionBERT treats a zero-confidence joint as unknown, even when it was given the true position. Given A's projection for those joints, it still misses them by 8% of the box height.
   - Their bones are not rigid (CV 0.024-0.041).
   - With no image, no mesh and no shape, they are not a reconstruction style for this project. Their smoothness (pose 4.5-6.6 m/s²) is what the smoothed SAM and the temporal fit already reach, while staying on the image.

### Hand labels: a first look (7 people)

`temporal-bodies labelled` cached the incident-frame projections for the 24 sample people on tracked incidents. When `body report` was run (2026-12-06, 30 people labelled in all), 7 of them were labelled: about 103 landmarks, from four incidents.

| On those 7 people | Within 10% / 5% | Median (box heights) |
|---|---|---|
| A, per frame (`prompts=none`, this pipeline) | 0.971 / 0.835 | 0.023 |
| A, one size, depth 2 Hz | 0.971 / 0.825 | 0.023 |
| A, smoothed 4 Hz | 0.971 / 0.757 | 0.029 |
| C, per frame (landmarks as given) | 0.971 / 0.738 | 0.026 |
| C, temporal 100 m/s² | 0.942 / 0.738 | 0.029 |
| MotionBERT | 0.674 / 0.500 | 0.050 |
| VideoPose3D | 0.802 / 0.407 | 0.056 |
| RTMPose-l (the 2D model itself) | 0.973 / 0.818 | 0.027 |

- Seven people from four stretches cannot separate the SAM-based methods: the labels are imprecise and the differences are a few pixels, so they are ties until more people are labelled.
- The lifters' large gap does show here too.
- That one size and a smoothed depth costs nothing agrees with the held-out test.
- Whether fitting C, per frame or over the sequence, helps at the labelled frame is still open. The temporal C option stays off by default until then.

Re-run `body report` as labels are added; the caches are already there.

## What this says

**Using the sequence makes the bodies far steadier at no measurable cost in the image, if it is done in the right space.**

- *One size and a smoothed depth* is the largest gain (root jitter ÷4) and nearly free.
- *Smoothing SAM 3D Body's pose at 8 Hz* halves the pose jitter for free. Lower cut-offs remove real motion.
- *Fitting approach C over the sequence* (100 m/s²) gives C's geometric corrections without C's frame-to-frame jitter. It is the most consistent with the footage where 2D evidence flickers, and as consistent elsewhere.
- *Lifters* trade the image for smoothness.

**For the offside frame.** The app shows one frame. There, the sequence:

- fixes the height and the depth from many frames instead of one;
- fills short gaps in the 2D landmarks from the frames around;
- stops the body from shifting as a single frame's noise would push it.

It does not see what no frame shows.

## The app

Style **C** has a **Neighbouring frames** option (±2, ±4 or ±8; API `frames=`; default none). With it, for each person on a player track through the incident frame:

- the frames of their track within that range are read from the video;
- RTMPose runs on the track's box, the detector gives the mask, and SAM 3D Body runs on each frame;
- all of a person's frames are fitted together (one height, 100 m/s²).

The incident frame's fitted body is saved as usual. The panel adds per person:

- the frames fitted;
- the one height beside A's frame-by-frame heights;
- the jitter before and after.

When it cannot use the neighbours, it says why: no tracks, no camera track, a camera track that disagrees with the calibration, the video not readable, or no 2D model.

**Run on inc_c9f6** (10 people, ±4 frames, 80 more bodies): 205 s in all, including loading the models, of which 68 s was the fit.

- Per person, A's frame-by-frame heights spread 1-5 cm.
- The pelvis's jitter fell from 59-178 to 8-33 m/s².
- The pose's jitter mostly halved.
- The feet came nearer the ground positions (e.g. 0.27 → 0.04 m, 0.20 → 0.02 m).

One crowded player (det_005, the one approach C's doc already flags for its facing) was turned 76° by the fit, and its pose jitter rose (40 → 63 m/s²). The model and the 2D landmarks disagree about which way they face, and the panel says so. Whether the sequence turned them the right way is a question for the hand labels.

The default stays at none until the hand labels have scored it. It is also slower: about 2 s per person per neighbouring frame on this GPU.

## Not measured yet, next steps

1. **Hand labels.** `temporal-bodies labelled` caches the incident-frame projections of five methods (seven when the lifters were in) for the sample people of tracked incidents (24 of the 100). `body report` scores them, beside A, B, C and the 2D models, on those of them labelled (7 so far). That is the test of accuracy at the offside frame itself; everything above is consistency. It needs most of the 24 labelled before it can decide anything.
2. **More folds for C.** The C variants ran one fold per design. The intervals are wide (±0.003) and the stretches few (5 incidents, 4 stretches).
3. **3D truth.** Nothing here checks depth, height or motion against truth. WorldPose (broadcast footage, cameras and 3D skeletons, gated) would; so would a motion-capture sequence rendered through our cameras.
4. **WHAM** needs the SMPL model (registration; on hold for now). It would be the strongest learned temporal baseline, and its foot-contact head could replace the planted flags, which do not work.
5. **Foot contact.** A real stance detector (WHAM's, or one trained on the hand labels' sequences) could make the sliding term useful.

## Reproduce

```
python -m backend.vision.evaluation temporal-bodies prepare             # SAM 3D Body ±8, RTMPose ±100, masks; ~3 min an incident
python -m backend.vision.evaluation temporal-bodies holdout --methods "A, per frame;A, one size;A, one size, depth 2 Hz;A, smoothed 8 Hz;A, smoothed 4 Hz;A, smoothed 2 Hz" --report data/reports/temporal-holdout-fast.json
python -m backend.vision.evaluation temporal-bodies holdout --folds 1 --methods "A, per frame;C, per frame;C, one size, no motion terms;C, temporal 30 m/s²;C, temporal 100 m/s²;C, temporal 300 m/s²;C, temporal 100 m/s², skate" --report data/reports/temporal-holdout-c.json
python -m backend.vision.evaluation temporal-bodies labelled            # then: body report
```

In the app: **Offside selection** → **3D bodies** → style **C** → **Neighbouring frames** → **Reconstruct and fit the bodies**. It needs the incident's player tracks, camera track and video.
