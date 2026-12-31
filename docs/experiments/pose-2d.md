# 2D body landmarks

**Date:** 2026-12-03
**Scope:** find each detected person's body landmarks in the incident frame (head, neck, shoulders, elbows, wrists, hips, knees, ankles, feet), tied to their detection, as the first step of human pose reconstruction. The 3D reconstructions that follow are checked against these landmarks: a body that looks right but projects back to the wrong pixels is not a successful reconstruction. Candidates: RTMPose, ViTPose and other pretrained keypoint models.
**Code:**
- [`backend/vision/pose`](../../backend/vision/pose), a separate component:
  - `landmarks.py`: the canonical landmark set and each model's keypoints mapped onto it;
  - `estimators.py`: the models (`MODELS`), top-down on each box: heatmap models through `transformers`, SimCC models (RTMPose, RTMW) through ONNX Runtime (DirectML on any Windows GPU, CUDA on Linux);
  - `association.py`: whether each person's landmarks lie on them (mask or box) or on someone else;
  - `frame.py`, `models.py`: one frame's people, and the stored result.
- [`backend/vision/evaluation/pose_benchmark.py`](../../backend/vision/evaluation/pose_benchmark.py): the `pose` command (`coco`, `3dsp`, `sample`, `labelled`, `gsr`, `report`, `sheet`).
- [`backend/vision/pose/labels.py`](../../backend/vision/pose/labels.py), [`backend/api/pose_labels.py`](../../backend/api/pose_labels.py) and `apps/web/src/labels/PoseLabelView.tsx`: the hand-labelled incident players and the **Pose labels** view.
- API: [`backend/api/pose_landmarks.py`](../../backend/api/pose_landmarks.py) (`/api/pose/models`, `/api/incidents/{id}/pose-landmarks`), saved as `pose_landmarks.json`.
- UI: `apps/web/src/pose/`, the **Body landmarks** section and overlay of the **Player detection** view.

**Status:** implemented and tested; the default model is **RTMPose-l (Halpe-26)**.

- **Accuracy at broadcast size** (COCO-WholeBody people shrunk to 100 px tall, as tall as the median GSR player): RTMPose-l puts **91%** of landmarks within 5% of the person's height (about 9 cm), RTMPose-x 92%, ViTPose++-H 94% (with no feet), and SynthPose-B, the model ground positions use, **84%**. On the feet, the RTMPose models reach 90%, SynthPose-B 74%.
- **At 60 px** (GSR's 10th percentile) everything drops 6 to 10 points; ViTPose++-H holds best (88%), the RTMPose models 84-85%, SynthPose-B 74%.
- **On broadcast tracks** (SoccerNet GSR, no truth), the RTMPose models and ViTPose++-H swap left and right about half as often as SynthPose-B (6.3-6.6 against 11.3 per 1,000 frame pairs) and see more landmarks at the same precision.
- **Every model borrows limbs in crowds**: the landmarks of a half-hidden player can land on the player in front. Each person is therefore checked against their mask.
- **On real broadcast footage** (3DSP, 4,000 hand-annotated SoccerNet shooters, median 77 px), the gap widens. ViTPose++-H puts **73%** of joints within 5%, RTMPose-l **61%**, SynthPose-B 58%. ViTPose++-H also swaps left and right least (4.5% against 6.9%). Part of every model's error is a difference in where 3DSP puts shoulders and hips; ViTPose++-H still leads by 9 points without it. The default may change once the hand-labelled players (feet, crowds) are scored.
- **Confidence does not transfer**: thresholds set on COCO are too strict on the app's 720p, motion-blurred incident frames (below). Positions there look right by eye; there is no truth to measure them.

## Question

Which pretrained 2D pose model gives the most accurate, steadiest landmarks on broadcast footballers, who are 50 to 165 px tall (GSR's 5th to 95th percentile, median 100 px), often blurred, and often overlapping? It must give every landmark the reconstruction needs, feet included, and say how sure it is of each.

## Candidates

| Model | Keypoints | Feet | Neck, top of head | Licence | Runs on |
|---|---|---|---|---|---|
| SynthPose ViTPose-B (current, ground positions) | 52: COCO + anatomical markers | heel (back of the calcaneus), toes, 5th metatarsal | C7 (no head top) | Apache-2.0 | transformers |
| SynthPose ViTPose-H | same | same | same | Apache-2.0 | transformers |
| ViTPose++-H, COCO expert | COCO 17 | no | no | Apache-2.0 | transformers |
| RTMPose-l, Halpe-26 (256×192) | 26 | heel, big toe, small toe | yes | Apache-2.0 | ONNX Runtime |
| RTMPose-x, Halpe-26 (384×288) | 26 | heel, big toe, small toe | yes | Apache-2.0 | ONNX Runtime |
| RTMW-x (384×288) | 133 whole body | heel, big toe, small toe | no | Apache-2.0 | ONNX Runtime |

Left out:

- **Sapiens** (Meta, 308 keypoints): CC BY-NC 4.0, not usable if the project goes commercial.
- **Ultralytics YOLO-pose**: AGPL-3.0, which would tie a future closed-source version; also one-stage, and weaker on small people.
- **OpenPose**: non-commercial licence.
- **ViTPose++ with its COCO-WholeBody or AIC heads**: the published `transformers` checkpoints carry only the COCO head; `dataset_index` only switches the experts.

**Canonical landmarks.** The models' keypoint sets differ, so every model is reported in one set of 26: Halpe-26's, by meaning (`landmarks.LANDMARKS`):

- top of the head, nose, eyes, ears;
- neck, shoulders, elbows, wrists;
- pelvis, hips, knees, ankles;
- heels, big toes, small toes.

A landmark a model lacks is either *derived* or *missing*:

- the neck and pelvis are derived as midpoints of the shoulders and of the hips;
- the top of the head is missing for every model except the Halpe models;
- the feet are missing for COCO-only models.

SynthPose's foot markers are close but not the same points: its heel marker is on the back of the calcaneus, and its fifth metatarsal head stands in for the small toe, about 4 cm short of it. They are marked approximate.

## Data and protocol

No dataset has keypoints of broadcast footballers. [WorldPose / FIFA Skeletal Tracking Light](https://inside.fifa.com/innovation/innovation-programme/skeletal-tracking) (World Cup 2022 broadcast clips with calibrated cameras and 3D skeletons) comes closest, but access is by licence application and the terms are non-commercial. Two substitutes were used.

**1. COCO-WholeBody at broadcast size (accuracy, with truth).**

- **People:** those of COCO-WholeBody `val` whose feet are annotated, at least 200 px tall, with at least 10 keypoints labelled. That is 992 people in 719 images.
- **Shrinking:** each image is shrunk (area averaging) until the person is 60, 100 or 150 px tall, then saved as a JPEG at quality 80, as broadcast frames are compressed. The original size is also run.
- **Input box:** the annotated one.
- **Scoring:** the error of each landmark with a truth (COCO's 17 and the six foot points) is its distance from the truth over the person's box height. **PCK@5%** is the share within 5% of the height (about 9 cm on a 1.8 m player); **PCK@10%** the share within 10%.

COCO is not football: poses are more varied and the people are not blurred by fast motion. The models were trained on COCO `train`, not `val`.

**2. SoccerNet GSR tracks (behaviour on broadcast, without truth).**

- **Clips:** nine `valid` clips, three per match (SNGS-021, 025, 029, 039, 045, 054, 078, 087, 093): 1,800 frames and 31,912 people.
- **Boxes:** the annotated boxes and track IDs, from the ground-position cache, so detection errors are not mixed in.
- **Jitter:** each landmark's distance, over the box height, from a quadratic through the same track's landmark over ±4 frames (itself left out). Real motion is the same for every model. It is measured on all landmarks, and on *seen* landmarks only (fitted to seen neighbours).
- **Left/right swaps:** a pair (shoulders, hips, knees, ankles) whose two points move less if exchanged than if not, by half, between consecutive frames, with the points at least 5% of the height apart.
- **Coverage:** the share of landmarks the model counts as seen (below).
- **Speed:** people per second on the Arc GPU, cropping and decoding included.

**Seen landmarks.** A model's confidence threshold is set where 90% of the landmarks at or above it are within 5% of the height, on COCO-WholeBody at 100 px. Landmarks the dataset leaves unlabelled (cut off by the frame, or hidden) count as wrong. A seen landmark must be both there and in the right place. Thresholds: RTMPose-l 0.65, RTMPose-x 0.67, RTMW-x 0.63, ViTPose++-H 0.75, SynthPose-B 0.81, SynthPose-H 0.80. Confidence separates landmarks within 5% from the rest with an AUC of 0.82-0.83 for every model at 100 px (0.78-0.81 at 60 px).

## Experiment 1: accuracy at broadcast size (COCO-WholeBody)

PCK@5% (PCK@10% in brackets), all landmarks with a truth:

| Model | 60 px | 100 px | 150 px | Original size |
|---|---|---|---|---|
| SynthPose-B | 0.742 (0.893) | 0.844 (0.941) | 0.872 (0.953) | 0.895 (0.963) |
| SynthPose-H | 0.795 (0.934) | 0.881 (0.963) | 0.904 (0.971) | 0.926 (0.978) |
| ViTPose++-H (no feet) | **0.881** (0.964) | **0.936** (0.981) | **0.956** (0.988) | **0.963** (0.991) |
| RTMPose-l | 0.839 (0.937) | 0.911 (0.971) | 0.932 (0.980) | 0.951 (0.985) |
| RTMPose-x | 0.847 (0.941) | 0.919 (0.973) | 0.936 (0.978) | 0.960 (0.987) |
| RTMW-x | 0.825 (0.917) | 0.914 (0.967) | 0.937 (0.979) | 0.956 (0.984) |

By body part at 100 px (PCK@5%):

| Model | Head | Shoulders | Elbows | Wrists | Hips | Knees | Ankles | Feet |
|---|---|---|---|---|---|---|---|---|
| SynthPose-B | 0.96 | 0.92 | 0.87 | 0.82 | 0.81 | 0.86 | 0.82 | 0.74 |
| SynthPose-H | 0.97 | 0.94 | 0.91 | 0.87 | 0.84 | 0.90 | 0.87 | 0.79 |
| ViTPose++-H | 0.98 | 0.96 | 0.93 | 0.93 | 0.86 | 0.93 | 0.92 | — |
| RTMPose-l | 0.98 | 0.95 | 0.92 | 0.89 | 0.82 | 0.92 | 0.88 | 0.90 |
| RTMPose-x | 0.98 | 0.95 | 0.93 | 0.91 | 0.82 | 0.93 | 0.89 | 0.91 |
| RTMW-x | 0.98 | 0.94 | 0.93 | 0.91 | 0.82 | 0.92 | 0.89 | 0.89 |

- **ViTPose++-H is the most accurate body model at every size**, and the margin grows as people shrink. It has no feet, no neck and no top of the head.
- **The RTMPose models are within 2 points of it at 100 px**, and give all 26 landmarks. RTMPose-x is about a point better than RTMPose-l.
- **The feet:** the RTMPose and RTMW models put 89-91% of foot points within 5%, against SynthPose-B's 74%. Part of SynthPose's gap is definition: its heel and small-toe markers are not COCO-WholeBody's points. Its big toe, which is the same point, still scores 0.81 against 0.90.
- **The hips** are the weakest joint for every model (0.81-0.86). COCO's hip is a guess under clothing, and annotators place it differently from Halpe's.

## Experiment 2: broadcast tracks (GSR)

| Model | People/s | Swaps per 1,000 | Jitter, knees and ankles in a crowd (median, % of height) | Coverage: shoulders, knees, ankles, feet |
|---|---|---|---|---|
| SynthPose-B | **74** | 11.3 | 1.16 | 0.70, 0.52, 0.52, 0.40 |
| SynthPose-H | 7 | 9.6 | 1.00 | 0.75, 0.55, 0.60, 0.48 |
| ViTPose++-H | 11 | **5.7** | **0.88** | **0.93, 0.85, 0.80**, — |
| RTMPose-l | 57 | 6.6 | 0.99 | 0.78, 0.72, 0.72, **0.52** |
| RTMPose-x | 18 | 6.3 | 0.94 | 0.85, 0.78, 0.80, 0.42 |
| RTMW-x | 13 | 7.1 | 1.00 | 0.75, 0.68, 0.72, 0.48 |

Jitter (median, % of the height, all landmarks):

| Model | Head | Shoulders | Elbows | Wrists | Hips | Knees | Ankles | Feet |
|---|---|---|---|---|---|---|---|---|
| SynthPose-B | 0.66 | 0.61 | 0.98 | 1.43 | 0.65 | 0.94 | 1.07 | 1.25 |
| ViTPose++-H | 0.54 | 0.49 | 0.75 | 1.04 | 0.63 | 0.78 | 0.82 | — |
| RTMPose-l | 0.57 | 0.57 | 0.80 | 1.17 | 0.65 | 0.83 | 0.93 | 1.24 |
| RTMPose-x | 0.55 | 0.58 | 0.81 | 1.16 | 0.70 | 0.85 | 0.91 | 1.42 |
| RTMW-x | 0.57 | 0.58 | 0.85 | 1.21 | 0.74 | 0.86 | 0.91 | 2.07 |

- **Seen landmarks are about equally steady for every model** (medians 0.3-0.7% of the height). Each model's threshold keeps the points it is sure of, and those are stable. The models differ in how many landmarks they are sure of (coverage) and in how wild their guesses are.
- **The feet's tails differ**: over all foot points, the 90th-percentile jitter is 8.8% of the height for RTMPose-l, 14.3% for RTMPose-x and 9.8% for SynthPose-B. Over seen foot points only, RTMW-x's is 6.0%, against 2.5-2.6% for the RTMPose models. RTMPose-x and RTMW-x make wilder guesses at hidden or blurred feet.
- **Speed** on the Arc GPU (DirectML for the ONNX models, half precision for the others): RTMPose-l runs 57 people a second, three times RTMPose-x. The two ViT-H models run 7-11, too slow for whole tracks: 200 frames of 20 people would take 6-9 minutes.

**By eye** (`pose sheet`, crowded and random players), on GSR and on the app's own incident frames:

- **Borrowed limbs:** a player half hidden behind another gets the front player's leg as his own, drawn confidently by ViTPose++-H and RTMPose-x; RTMPose-l left it unseen. This is the failure that matters most for reconstruction, and no model is free of it.
- **The feet:** on a blurred 720p incident frame, RTMPose-x tangled a running player's two feet, and RTMPose-l placed them cleanly.

## Experiment 3: real broadcast footage (3DSP)

[3DSP](https://github.com/calvinyeungck/3D-Shot-Posture-Dataset) (Yeung et al., CVPRW 2024, Apache-2.0) has 4,000 crops of shooters from SoccerNet broadcasts, 720p, 20 frames of each of 200 shots, with 17 hand-annotated Human3.6M joints. The shooters are 55-104 px tall (5th-95th percentile, median 77 px), the size of the app's players. The models run on the tracker's box moved into the crop. Twelve limb joints and the pelvis are scored; 3DSP's head and neck mean something else. These numbers are on real blur and compression, not shrunk photos.

| Model | Within 5% | Offset removed | Within 10% | Knees / ankles, 5% | Under 65 px, 5% | Left/right swapped |
|---|---|---|---|---|---|---|
| SynthPose-B | 0.58 | 0.62 | 0.78 | 0.66 / 0.64 | 0.45 | 7.2% |
| SynthPose-H | 0.64 | 0.68 | 0.82 | 0.70 / 0.70 | 0.50 | 7.3% |
| **ViTPose++-H** | **0.73** | **0.77** | **0.89** | **0.79 / 0.80** | **0.61** | **4.5%** |
| RTMPose-l Halpe-26 | 0.61 | 0.68 | 0.84 | 0.71 / 0.68 | 0.49 | 6.9% |
| RTMPose-x Halpe-26 | 0.63 | 0.69 | 0.85 | 0.72 / 0.72 | 0.51 | 5.9% |
| RTMW-x | 0.60 | 0.68 | 0.83 | 0.72 / 0.70 | 0.50 | 6.6% |

- **Shoulders and hips are defined differently.** Every model puts 3DSP's shoulders 2.7-3.8% of the height lower than its annotators do, and the hips about 2% lower: the annotators clicked higher than COCO and Halpe do. "Offset removed" subtracts each model's constant offset per joint (its median error over the height), to separate that from the model's own scatter. Knees and ankles have no such offset (under 1%).
- **ViTPose++-H is clearly best on real footage**: 9 points ahead of RTMPose-l within 5% with offsets removed, 8-12 points on knees and ankles, and two thirds of the swaps. On COCO shrunk to 100 px the gap was 2.5 points. Shrinking sharp photos does not reproduce broadcast blur and motion, and that hurt RTMPose more.
- **Absolute numbers are a floor.** Hand labels on a 77 px player are themselves a few pixels off, 5% of the height is 3.9 px, and shooters' poses are extreme. The ranking is the useful part.
- **3DSP's confidence thresholds are not usable**: with the shoulder and hip offsets counted as errors, 90% within 5% needs 0.8-0.9 confidence, or is never reached (SynthPose-B).
- **Not covered**: feet, the top of the head, the neck, and crowds. The shooters are mostly alone, and 20 frames of one shot are alike, so this is about 200 people's worth.

This weakens the case for RTMPose-l as the default. It keeps the feet; ViTPose++-H has none. The hand-labelled incident players (below) cover feet and crowds and should decide. The likely outcome is a combination: ViTPose++-H's body with RTMPose's feet, neck and head top.

## Hand-labelled incident players

`backend/vision/pose/labels.py` drew 100 people from 18 of the project's incident frames (`data/labels/pose/sample.json`, frozen once drawn). It took all 32 people whose box is at least a fifth covered by another person's. The rest were spread over three height bands, with at most 8 people from one incident. They are 40-145 px tall, median 100 px; close-ups over 250 px are left out. The web app's **Pose labels** view shows each person enlarged, with no model's landmarks, so the labels lean towards no model. The labeller clicks 19 landmarks: head top, nose, neck, shoulders, elbows, wrists, hips, knees, ankles, heels and boot tips. Each is marked visible or hidden (placed by judgement); one that cannot be placed is left out. `pose labelled` runs the models on the sample (cached), and `pose report` then scores the people marked done:

- all labelled landmarks, visible ones only, hidden ones only, and crowded people only;
- the left/right swap rate;
- a confidence threshold recalibrated on broadcast frames: 90% within 5%, with left-out landmarks counting as wrong. This replaces COCO's thresholds, which are too strict here (see above);
- `debiased`: each landmark's constant offset between the labels and the model removed (median over the other people, leave one out). This separates differences in where a hip or neck is defined from the model's scatter;
- each model paired against the default on the landmarks both predict, with a 95% interval from resampling people. A model without feet is not compared on feet.

The labels are one person's clicks on 40-145 px players, so they are not exact. Small, random misplacement adds the same error to every model and mostly falls inside 5% of the height. A consistent difference is what `debiased` removes. A gross mistake would show as a point every model disagrees with.

**Interim, 30 people (2026-12-05; 19 crowded, 11 not).** Within 10% / 5% of the height:

| Model | All | Debiased | Crowded (19) | Hidden | Swaps |
|---|---|---|---|---|---|
| RTMPose-l | 0.952 / 0.799 | 0.950 / 0.812 | 0.987 / 0.856 | 0.923 / 0.750 | 3.2% |
| ViTPose++-H (no feet) | 0.947 / 0.810 | 0.950 / 0.854 | 0.964 / 0.829 | 0.837 / 0.721 | 0.0% |
| RTMPose-x | 0.899 / 0.764 | 0.899 / 0.775 | 0.963 / 0.842 | 0.904 / 0.692 | 6.5% |
| RTMW-x | 0.820 / 0.689 | 0.838 / 0.705 | 0.864 / 0.738 | 0.846 / 0.692 | 5.4% |
| SynthPose-H | 0.803 / 0.681 | 0.810 / 0.731 | 0.771 / 0.652 | 0.808 / 0.635 | 6.5% |
| SynthPose-B | 0.775 / 0.597 | 0.773 / 0.611 | 0.810 / 0.620 | 0.827 / 0.712 | 9.7% |

- **ViTPose++-H and RTMPose-l are not separable yet.** Paired, on shared landmarks, ViTPose++-H is +0.015 within 5% (95% interval −0.046 to +0.095) and +0.044 debiased (−0.006 to +0.112). 3DSP's 12-point lead does not carry over to these frames at this sample size. RTMPose-l is ahead on hidden landmarks and crowded people, which matter for offside, and it has feet.
- **RTMW-x and both SynthPose models are clearly behind** (intervals exclude 0). RTMPose-x is not better than RTMPose-l.
- **Hips are the weak point for every model** (0.49-0.67 within 5%, 0.86-0.96 within 10%). Under a shirt, the labeller and the models disagree by a few percent. Models that derive the neck from the shoulders (ViTPose++-H, SynthPose, RTMW) put it about 5% of the height below the labelled neck; that is a definition, not an error.
- **Points every model misses** (rtmpose-l, -x and ViTPose++-H all over 10% away): 11 of 457. Checked by eye: p042's heel and toe points are RTMPose's mistake (it splits one foot's points across both feet), and the labels are right. p009 (two players overlapping) and p036 (a motion-blurred slide) are genuinely ambiguous. No clear labelling mistake was found.
- **3D bodies (`body report`):** SAM 3D Body without prompts matches RTMPose-l (0.958 / 0.803); its `worst` and `all` prompts lower the score within 5% (0.770, 0.754). Approaches B and C fit only the 11 people of fully calibrated incidents, which is too few to rank them.

## Association: do a person's landmarks belong to them?

The models are top-down: each detection's box is cropped and one person found in it, so every landmark is tied to a detection by construction. In a crowd the crop holds several people. Each person's seen landmarks are checked (`association.py`):

1. **On the person:** they should lie inside the person's segmentation mask, grown by 3 px. Without a mask, they should lie inside the box grown by a tenth of its height.
2. **On others:** a seen landmark off the person and on another person's mask or box is counted separately (`on_others`).
3. **Span:** the seen landmarks should cover at least 45% of the box along its longer side (the height for an upright player, the width for a diving goalkeeper).

Each person is then marked:

- **sparse**: fewer than 4 landmarks seen;
- **doubtful**: under 80% of the seen landmarks on the person, or the span too small;
- **crowded**: another box covers at least a fifth of theirs;
- **clear**: otherwise.

These thresholds are starting points, not measured operating points.

**Masks are needed.** On GSR, with boxes only, 0.2-0.5% of people have a seen landmark on someone else. A borrowed leg usually lies inside the borrower's own box, as in the example above, and only a mask tells the two apart. The app's detections carry masks: on five incident frames, 65 of 66 people were checked against one. With RTMPose-l, 46 of those 66 people were clear, 10 crowded, 8 sparse and 2 doubtful.

## Confidence on the app's own frames

On four incident frames (720p, motion-blurred), RTMPose-x's median landmark confidence was 0.64, and only 42% of landmarks passed its 0.67 threshold. RTMPose-l passed 48%, ViTPose++-H 77%. Drawn without a threshold, most positions look right. The thresholds set on sharp COCO images are too strict for blurred broadcast frames: the "seen" counts and the `sparse` status understate what is usable. The reconstruction should weigh landmarks by confidence rather than gate them. Setting the thresholds properly needs labelled broadcast players.

## Choice

**RTMPose-l (Halpe-26) is the default**:

- every canonical landmark from the network itself, including the feet, the neck and the top of the head;
- within a point of RTMPose-x and two of ViTPose++-H at broadcast size, and the best foot accuracy;
- the steadier feet on GSR, half SynthPose-B's left/right swaps;
- three times RTMPose-x's speed: 0.24-0.30 s for an incident frame of 10-14 people on the Arc GPU, against 0.57-0.74 s;
- Apache-2.0, and ONNX Runtime with no PyTorch needed.

The other models stay selectable in the API and the UI:

- **RTMPose-x**: more landmarks seen, a third the speed;
- **ViTPose++-H**: the most accurate body, no feet, slow. It is the reference for a body-only check.

Ground positions kept SynthPose-B at first. They were measured again with RTMPose-l on 2026-12-22 and now use it ([ground-positions.md](ground-positions.md), Experiment 5). Pass detection keeps SynthPose-B, which its touch model was fitted on.

## Not measured, next steps

- **The hand-labelled players** are still to be labelled. They decide the default model, set the thresholds and measure the association check. [WorldPose](https://eth-ait.github.io/WorldPoseDataset) (ETH Zurich, World Cup footage with 3D poses, academic use) can be requested separately from FIFA's competition; it would add 3D truth.
- **Flip testing** (`--flip`, heatmap models only) and **temporal smoothing along tracks** were not tried.
- **An ensemble** was not tried: ViTPose++-H's body with RTMPose's feet and head. After 3DSP, it is the leading candidate.
- The association thresholds are unmeasured starting points.

## Reproduce

```
python -m backend.vision.evaluation pose all --clips SNGS-021,SNGS-025,SNGS-029,SNGS-039,SNGS-045,SNGS-054,SNGS-078,SNGS-087,SNGS-093 --report data/reports/pose-2d-valid.json
python -m backend.vision.evaluation pose 3dsp
python -m backend.vision.evaluation pose labelled      # after `pose sample` (or opening the Pose labels view)
python -m backend.vision.evaluation pose sheet --models synthpose-b,vitpose++-h,rtmpose-l-halpe26,rtmpose-x-halpe26,rtmw-x --clips SNGS-021,SNGS-039,SNGS-087 --people 8 --crowded --seed 3
```

COCO-WholeBody's `val` annotations go in `data/samples/coco-wholebody/` (from the [COCO-WholeBody](https://github.com/jin-s13/COCO-WholeBody) repository), with the COCO `val2017` images in `val2017/` beside them. 3DSP: clone its repository into `data/samples/3dsp/repo` and unzip its `3dsp.zip` into `data/samples/3dsp/extracted/`. Run with `uv run --no-sync` (or the venv's Python with `PYTHONPATH=.`).
