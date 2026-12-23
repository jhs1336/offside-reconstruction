# 3D bodies, approach A: appearance first

**Date:** 2026-12-04
**Scope:** the first of the 3D human reconstruction styles. Each person of the incident frame becomes a realistic body mesh (SAM 3D Body), placed on the calibrated pitch. The aim is a body that looks like a person in the right pose. Agreement with the footage is measured, not forced. Later approaches trade realism for geometry; this one is the realistic end of the comparison.
**Code:**
- [`backend/vision/reconstruction`](../../backend/vision/reconstruction):
  - `appearance.py`: approach A, end to end;
  - `inputs.py`: the frame without the lens, the refined masks;
  - `prompts.py`: which landmarks become keypoint clicks;
  - `sam3d.py`: the model, the only user of the vendored code;
  - `placement.py`: camera frame to pitch;
  - `scoring.py`: reprojection and silhouette;
  - `glb.py`: meshes as glTF;
  - `mhr.py`: the body model's keypoints against the canonical landmarks;
  - `models.py`: the stored result.
- [`third_party/sam_3d_body`](../../third_party/sam_3d_body): SAM 3D Body's inference code, vendored with device patches (see its README).
- API: [`backend/api/bodies.py`](../../backend/api/bodies.py) (`bodies_appearance.json`, `bodies_appearance.glb`).
- UI: `apps/web/src/bodies/`, the **3D bodies** section of the **Offside selection** view. The bodies replace the simple figures in its 3D scene.
- Evaluation: [`backend/vision/evaluation/body_benchmark.py`](../../backend/vision/evaluation/body_benchmark.py) (`body labelled`, `body report`).

**Status:** built and tested end to end with a stand-in model (unit and API tests; the web scene and panel). **Not yet run with the real model:** its checkpoints are gated on Hugging Face and access was still pending when this was written. **Not yet measured:** 4 of the 100 hand-labelled players are done; the report waits for 30. Every threshold below is a starting point.

## The two problems

SAM 3D Body (Meta, November 2025) recovers a full body from one person's crop: the Momentum Human Rig (MHR) mesh, 18,439 vertices with the feet and hands, and its pose, shape and scale parameters. It can be prompted with 2D keypoints and a mask. It answers the appearance problem: a plausible human in a plausible pose, hidden limbs included.

It does not answer where the body is. A single crop does not fix scale: a body twice as big, twice as far away, looks the same. The model returns its mesh in the camera's frame at the depth where *its guess* of the body's size matches the crop. That translation is not a pitch position. Taken as one, a model that guesses 1.70 m for a 1.90 m player puts him 11% too near the camera, several metres off at broadcast distance.

What the image does fix, given the calibrated camera, is the **direction** of every point from the camera centre. So the mesh is placed in two steps.

## Placement

1. **Into pitch axes.** The camera-frame mesh `P` (OpenCV axes, the model's own axis flip undone) goes to the world as `C + s Rᵀ P`, with `R` and `C` the calibration's rotation and camera centre. For every scale `s`, every vertex stays on its own ray: the body projects onto exactly the same pixels. Its orientation (facing, lean) is the one the model saw, now in pitch axes.
2. **Choosing `s`:**
   - `contact` (default): the scale at which the lowest vertex touches the pitch. A player known to be airborne (from ground positions along a track) is put at that height instead. The image is kept exactly. The body's height follows: `s` times the model's rest-pose height.
   - `anchored`: `s = 1` (the model's own size), moved so that its feet's horizontal centre stands on the person's ground position (`ground_positions`, or the user's corrected placement), with the lowest point on the pitch. The model's proportions and the pipeline's position are kept; the reprojection drifts by the difference.

**Sensitivity of `contact`.** From a camera 15-20 m up and 40-60 m away (looking 15-25° down), a few pixels' error at the feet moves the ray's ground point by a few centimetres. That changes `s` by well under 1%. A body really in the air but not known to be is the failure: 30 cm up at 50 m puts it about 0.8 m too far and makes it about 1.6% too big. A body whose predicted feet are wrong (a kneeling or sliding pose the model misread) can be much worse. So a `contact` height outside 1.45-2.15 m falls back to `anchored` when the person has a ground position, and the panel says so.

**Reported per body:**
- the placement used and its scale;
- the scale `contact` needs (how far the model's own depth was off);
- the implied and the model's own height;
- the lowest point;
- the lean of the feet-to-neck line from the vertical;
- the horizontal distance between the body's feet and the ground position.

No upright correction is applied. A running player leans, and the calibration's rotation should already give it. If meshes come out tilted, the calibration is the first suspect.

## Inputs

- **Lens.** SAM 3D Body assumes a pinhole camera. The frame is resampled to the calibration's pinhole image (the division model inverted pixel by pixel). Boxes, masks and landmarks are moved with it, and the model is given `K` (the calibrated focal length, the principal point at the centre). It conditions on the rays of the crop's pixels (CLIFF-style) and sets its depth with that focal length, so its camera-frame body is in the calibration's projective frame. Projections back into the original frame put the lens back.
- **Masks ("generate or refine").** The detector's instance masks can both claim the pixels where two people overlap. A person's mask is refined by removing everyone nearer the camera (a larger box bottom) and anything outside the box grown by a tenth. It is given to the model when the checkpoint takes a mask prompt (`uses_mask`; both published checkpoints do).
- **2D keypoints.** From `pose_landmarks.json` (default RTMPose-l), when it is of the current detections. Without it the model runs unprompted.

## Prompts

SAM 3D Body was trained with keypoint prompts sampled one click at a time: the keypoint its current estimate gets most wrong, added to the previous clicks, up to the checkpoint's `MAX_NUM_CLICKS`. The same loop is run with the 2D model standing in for the truth (`worst`):

1. estimate without prompts;
2. among the usable landmarks not yet given, take the one farthest from the estimate's own 2D keypoint;
3. stop when it is within 3% of the box height or after 6 clicks; else click it and estimate again (the decoder re-runs on the cached image features).

People are batched. A person who stops keeps the estimate from that point; others keep being corrected.

- **Usable:** confidence of at least 0.5 (below the COCO thresholds, which are too strict on blurred broadcast frames), on the refined mask grown by 3 px, and the person not `doubtful`. Candidates: the model's own key body joints (shoulders, elbows, wrists, hips, knees, ankles), the feet (heels, big and small toes, which put the body on the ground), the neck and the nose.
- `all` gives every usable landmark at once (more than the model saw in training), and `none` gives none: both are kept for comparison.
- **Keypoint definitions.** MHR70 names match the canonical landmarks for all but the head top (none) and the pelvis (derived from the hips). Where the definitions differ (where a hip or heel point sits) is not known. A constant offset per landmark would show in the hand-label scores, as it did for 3DSP's shoulders and hips.

## Checks without 3D truth

- **Landmarks.** The placed body's keypoints projected into the frame against the 2D landmarks: median pixels and as a share of the box height. The clicked landmarks are reported apart, since the model was told them.
- **Silhouette.** The mesh rasterised into the frame against the refined mask, as IoU, with nearer people's pixels counted for neither side.
- **Hand labels** (`body_benchmark`). The body's own projection of its keypoints (with `contact` this is exactly where the placed body projects) is scored like the 2D models (`pose report`), on the people labelled `done`:
  - within 5% and 10% of the box height;
  - visible, hidden and crowded landmarks;
  - left/right swaps.

  Prompts come from the cached 2D predictions, never from the labels. Frames without a full calibration use the model's default field of view; their placement could not be checked anyway. Two questions:
  1. Does the realistic body cost accuracy in the image against the 2D model it was prompted with?
  2. Does its prior place hidden limbs better than the 2D models guess them?

## Expected problems (from the request), and what covers them

| Problem | Covered by |
|---|---|
| Body proportions may not match the player | `contact` sets the height from the image; `anchored` keeps the model's. Both are reported, and the gap is visible per person |
| Wrong pose where limbs are hidden | Clicks on confident, on-mask landmarks; the hand labels' hidden-landmark score will measure it; the mask keeps a neighbour's limb out |
| Depth and global position ambiguous | The root translation is never used as a pitch position (see Placement) |
| The mesh may not align with the camera | Real intrinsics in, lens removed, reprojection and silhouette reported per body |

## First run (one incident, no truth)

`inc_f1a5…` (Leicester, 15 people 63-133 px tall, calibrated, RTMPose-l landmarks, ground positions), DINOv3 checkpoint, Intel Arc GPU (XPU, bfloat16 backbone):

- **Speed:** 8-11 s for 15 people once loaded (about 0.6 s a person); 42-60 s for the first run, which loads the model.
- **GPU memory** (the Arc 130V has 7.9 GB, shared by every model the backend has loaded):
  - The model needs 2.44 GB resident and 2.9 GB at its peak (15 people, 8 at a time). The hand decoder (a second MHR body model and its decoder, 0.8 GB) stays on the CPU: body-only inference never uses it. It took 3.3 GB on the GPU before that.
  - The model is loaded on the CPU first and then moved, so a failed move leaves nothing half on the GPU.
  - If it does not fit, the route asks the other services to drop their idle models (detector, pose networks, tracking and ball detectors, pitch-marking network, ball-action spotter; each reloads on next use) and tries once more. If it still does not fit, the answer is a 503 that says what was freed and to restart the backend.
  - **Taking turns** (2026-12-22, `backend/api/gpu.py`). The app follows the play before it rebuilds the bodies, so by then every other model is loaded. The move then failed with Intel's `UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY`, which was not recognised as running out of memory, so nothing was dropped. It is recognised now. On a GPU under 12 GB the others are also dropped before the body model loads, and the body model before something is followed.
  - **What a job leaves behind** is more than the models. PyTorch keeps a job's peak memory: after a pass scan 6.6 GB was reserved for 0.4 GB in use. An integrated GPU takes that from the computer's own memory: on a 16 GB laptop the server stood at 12.4 GB, and everything slowed down. Each job now gives it back when it ends (6.2 GB left, mostly the driver's compiled kernels, which only go with the process).
  - The CPU is no fallback: 15 people took several minutes.
- **Checkpoint:** both published checkpoints allow 2 clicks (`MAX_NUM_CLICKS`) and take a mask (`MASK_EMBED_TYPE: v2`); input 512×512.
- **Alignment:** the projected meshes cover the players in the frame (checked by eye). The bodies stand upright on the pitch in the 3D scene, seen through the calibrated camera, as in the frame.
- **`contact` placement:**
  - heights 1.46-1.89 m (median about 1.77);
  - the model's own depth was 0.88-1.14 times the image-consistent one: up to 14% off, as expected from a size prior;
  - feet 0.06-0.8 m from the ground positions (median about 0.3 m, 4.3 m for one placed by its mask);
  - silhouette IoU 0.6-0.8, 0.34 for a 63 px referee.
- **`anchored` placement:** 2-25 px off the 2D landmarks, against 0.5-2 px for `contact`. The two disagree by the gap between the ground positions and the model's size prior.
- **Prompts** (against RTMPose-l itself, so partly circular): `none` 1.2-2.3 px, `worst` similar, `all` 0.6-1.2 px on all landmarks, but about the same on the landmarks not clicked. Only the hand labels can say which places the body better.
- **Masks:** removing the mask prompt changed little on this frame.

## How the bodies are drawn

*Added 2026-12-22.* The body model returns an unclothed body in one colour. In the app's 3D it looked heavy, with an odd face. What was found, on the stored hybrid (C) bodies, which keep this model's shape:

- **Heavy, yes.** Rest-pose volume over height squared (a body mass index at the density of water) has a median of 25.2 over 270 stored bodies (A and C, some of the same frames); professional footballers are about 23. The model's own average body is 29. Heights are ordinary (median 1.76 m).
- **The masks do not show that a leaner body is more accurate.** Over 71 players with a clear view (box 80 px or taller), the bodies already cover less than the masks (area 0.88 of them), because a mask includes the loose kit. Making them leaner by half a unit of the model's weight axis lowers the overlap from 0.709 to 0.694 (95% interval of the change -0.016 to -0.013).
- **The face is made up.** A head is about 10 px tall in these frames.

So the reconstruction is left as it is, and only the drawing changes (`apps/web/src/bodies/dress.ts`, `kit-material.ts`):

- half a unit leaner along the weight axis (index 22.4), which moves no keypoint by more than about 2 mm;
- the front of the shirt hangs over the chest as one smooth surface (`body_look.drape`). Leaner alone, the bare chest's two mounds and the dip below them looked like breasts under a shirt; no shape parameter of the model takes them away;
- light softened as over cloth, so that skin folds do not show;
- shirt in the team's colour. Shorts, socks, boots, skin, hair and eyes are the same rule for everyone and say nothing about the real player.

Everything measured still uses the reconstructed mesh. Over 165 bodies, the foremost point that counts for offside is drawn 0.6 mm (median), 4.7 mm (90%) and at most 13.3 mm from where it is measured, and never more than 0.1 mm beyond it. The chest itself is drawn up to 36 mm further in, so a player leading with the chest could stand that far off the plane; none of the 165 did. "Players in kit" off, or "How sure each part is" on, draws the reconstructed mesh itself. Approach B's mannequin is never dressed.

`apps/web/public/body-look.bin` holds each vertex's place on the rest body and its move from the reconstructed body to the drawn one. `python -m backend.vision.evaluation body-look` makes it again, and `--check` compares it.

## Not measured yet, next steps

1. **Once 30+ players are labelled:** `body report` (the runs of `none`, `worst` and `all` on all 100 are already cached). That chooses the prompt mode and the confidence gate, and compares DINOv3 with ViT-H.
2. **Placement:** check `contact` against `anchored` on the incidents with ground positions (the distance between the feet and the ground position is already recorded per body).
3. **Hands:** the body decoder alone is used (`inference_type="body"`). At broadcast size a hand is a few pixels, too small for the hand decoder.
4. **Licence:** SAM License (custom, not OSI). It allows redistribution under the same licence and forbids listed uses; see THIRD_PARTY.md. The MHR body model ships with the checkpoint.

## Reproduce

```
uv sync --extra xpu --extra body3d        # once; then request access on Hugging Face and `hf auth login`
python -m backend.vision.evaluation pose labelled --models rtmpose-l-halpe26
python -m backend.vision.evaluation body labelled --prompts none,worst
python -m backend.vision.evaluation body report [--min-people 30]
```

In the app: **Offside selection** → **3D bodies** → **Reconstruct the bodies**.
