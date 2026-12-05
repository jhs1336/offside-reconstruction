# 3D bodies, approach C: hybrid

**Date:** 2026-12-05
**Scope:** the third of the 3D human reconstruction styles. Approach A ([`body-appearance.md`](./body-appearance.md)) gives a realistic body whose size, place and lean are what one crop and a size prior suggest. Approach B ([`body-geometric.md`](./body-geometric.md)) puts landmarks where the camera, the pitch and human proportions say, and looks like a mannequin. C keeps A's body and corrects where it is: its position, size and orientation, and a little of its pose, as far as the evidence allows.
**Code:**
- [`backend/vision/reconstruction/hybrid`](../../backend/vision/reconstruction/hybrid):
  - `body.py`: SAM 3D Body's estimates as differentiable functions of their pose (MHR, through the vendored model);
  - `fit.py`: the energy, the fit and the spreads;
  - `offsets.py`, `offsets/`: the 2D model's landmark definitions against the body model's;
  - `frame.py`: one frame's people, stored as `FrameHybrid`.
- `appearance.estimate` (A's steps 1-3, now shared) and `sam3d.SamBodyEstimator.posable`.
- API: the same routes as A and B, with `approach=hybrid` (`bodies_hybrid.json`, `bodies_hybrid.glb`).
- UI: **Offside selection** → **3D bodies** → style **C**. It has the model, the clicks, the mask, the landmark definitions and five weights; per person, the start (A) beside the fit, what changed, the spreads and the energies.
- Evaluation: [`hybrid_body_benchmark.py`](../../backend/vision/evaluation/hybrid_body_benchmark.py) (`hybrid-bodies holdout|offsets|labelled|report`), and `body report` for the hand labels.

**Status:** built, tested (unit tests with a stand-in articulated body; API; web) and run on six calibrated incident frames. Measured against held-out 2D landmarks. **Not yet measured against hand labels:** 4 of the 100 sample players are labelled. Its projections are cached for `body report`.

## The steps

1. **Body.** A's SAM 3D Body run, unchanged: the MHR mesh, prompted with the 2D landmarks and the refined mask.
2. **Ground position.** The person's ground position from the calibration (`ground_positions`, or the user's placement), with its covariance, airborne height and planted feet.
3. **Root and feet.** The root is the hips' middle: every change turns and scales about it. Each foot is the mesh's vertices within 12 cm of its ankle, heel and toe keypoints. The landmarks are MHR70 as the canonical landmarks.
4. **Start.** A's `contact` placement: into pitch axes through the calibration, then scaled along the camera's rays until the lowest vertex touches the pitch. It projects exactly where the model put it.
5. **Fit.** The unknowns per person:
   - a change of 70 joint rotations (MHR's body pose parameters; not the hands, jaw or joint translations);
   - a turn of the whole body;
   - a size;
   - a move.

   The posed body goes to the world as `pivot + move + size · R(turn) · s₀ R_camᵀ (body(pose) − body_pivot)`. MHR's shape and scale parameters are never changed: the person's proportions stay the model's, and only the whole body's size changes.
6. **What moved, and how surely.** The start and the fit side by side, with the corrections. The Laplace spread of the height, and of the body's place along its camera ray and on the pitch.

## The energy

`E = w_r E_reprojection + w_g E_ground + w_s E_stature + w_u E_upright + w_p E_pose`. As in B, each term is a sum of squared residuals over their spreads, and every weight is 1 by default.

| Term | Residuals | Spread |
|---|---|---|
| Reprojection | Each canonical landmark the body has (all but the top of the head) through the calibrated pinhole camera, against the 2D landmark with the lens removed and the definition offset taken off; robust beyond 3 spreads. Without usable 2D, the start's own projection stands in (confidence 0.25), so the body stays on its image | 2% of the box height / √confidence, at least 1 px (B's) |
| Ground | The lower foot's lowest vertex on the pitch (or at the airborne height). A foot known to be planted on it. No vertex more than 1 cm below. The feet's horizontal centre (ankles, heels, toes) at the ground position, within its covariance + 10 cm | 2 cm contact (B's), 1 cm floor |
| Stature | The standing height (MHR rest pose × size) against the class prior (B's: players 1.81 ± 0.065 m) | — |
| Upright | The trunk (hips' middle to neck) from the vertical, as a sine | sin 10° (B's) |
| Pose | The pose change, per parameter; the whole body's turn | 0.1 rad; 0.5 rad |

**The fit.** L-BFGS (torch, strong Wolfe line search, 100 iterations) on all the frame's people together: their energies are independent. Gradients come through MHR itself (the vendored TorchScript model), on the GPU where SAM 3D Body runs. Then the spreads come from a finite-difference Jacobian of the residuals (77 body evaluations, without gradients) and the inverse of `JᵀJ`.

**Speed.** 15 people (inc_6548): 16-24 s for the fit with spreads (185-195 body evaluations), on top of SAM 3D Body's 10-15 s and, on a first run, 14 s to load it. That is 1-1.6 s a person (Intel Arc, XPU). In batches of 4 it took 45 s: each batch has its own sequence of evaluations. 60 iterations left the energy 14% above its minimum; 100 left it within 0.1%. On the CPU the fit was 2.7 times slower.

## Measured: held-out landmarks (no 3D truth)

**Method** (`hybrid-bodies holdout`):

- **Data.** Six calibrated incident frames with ground positions (two incidents of the same frame counted once): Leicester frames 0, 38, 724, 736 and 1647, and Chelsea 53. They make four stretches of footage, 89 people.
- **Folds.** Each person's confident RTMPose-l landmarks (confidence ≥ 0.5) are split into three folds. Each fold is hidden from SAM 3D Body's prompts and from C's fit.
- **Score.** The bodies are scored on the hidden landmarks against RTMPose, as a share of the box height.
- **Pairing.** *vs A* is the mean over people of each person's mean hidden error minus A's, with a 95% interval from resampling people.
- **Caveat.** People of the same stretch are the same players a second apart, so the interval is somewhat narrow.

| (6 frames, 89 people × 3 folds) | Hidden median | Within 5% | vs A (95%) | Given landmarks (median) | Silhouette IoU | Feet to ground position | Height | Trunk lean (> 20°) | Moved |
|---|---|---|---|---|---|---|---|---|---|
| A (start) | 0.0177 | 0.954 | | 0.0151 | 0.700 | 0.25 m | 1.73 m | 12.2° (20%) | |
| **C (default: offsets, pose 0.1 rad)** | 0.0184 | **0.962** | −0.0015 [−0.0054, +0.0013] | 0.0123 | 0.693 | 0.12 m | 1.76 m | 10.9° (16%) | 0.09 m |
| C, pose 0.1 rad, landmarks as given | 0.0178 | 0.962 | −0.0018 [−0.0056, +0.0011] | 0.0114 | 0.694 | 0.11 m | 1.75 m | 11.3° (18%) | 0.09 m |
| C, pose 0.2 rad | 0.0185 | 0.957 | −0.0007 [−0.0052, +0.0029] | 0.0098 | 0.693 | 0.09 m | 1.76 m | 9.2° (14%) | 0.10 m |
| *Below: with the earlier ground-position loss (see the next section)* | | | | | | | | | |
| C, offsets, pose 0.2 rad | 0.0185 | 0.957 | −0.0007 [−0.0048, +0.0024] | 0.0113 | 0.692 | 0.09 m | 1.77 m | 9.0° (11%) | 0.13 m |
| C, place and size only (pose 0.005 rad) | 0.0179 | 0.960 | +0.0003 [−0.0032, +0.0041] | 0.0136 | 0.686 | 0.14 m | 1.73 m | 13.4° (25%) | 0.09 m |
| C, pose 0.2 rad, no stature | 0.0177 | 0.961 | −0.0032 [−0.0074, +0.0001] | 0.0093 | 0.682 | 0.08 m | 1.71 m | 8.9° (14%) | 0.13 m |
| C, offsets, pose 0.2 rad, no upright | 0.0182 | 0.958 | −0.0011 [−0.0052, +0.0021] | 0.0107 | 0.692 | 0.10 m | 1.77 m | 15.2° (33%) | 0.13 m |

The first three rows of C are with the final ground-position loss (`hybrid-holdout-final.json`); the others were run with the earlier, linear-growing one (`hybrid-holdout.json`). With it, the default was −0.0009 [−0.0049, +0.0022], with the feet 0.11 m from the ground position.

An earlier run (seven incidents, one frame counted twice, unpaired) also had these:

- pose 0.05 rad: within 5% 0.964, IoU 0.691;
- **pose 0.4 rad: hidden median 0.0211, within 5% 0.923**;
- no ground position: feet 0.23 m from it, moved −0.04 m along the ray;
- no ground: IoU 0.695;
- pose 0.2 rad without upright: trunk 16.9° (35% over 20°).

**What this says:**

1. **C costs nothing measurable in the image on landmarks it did not see.** Every interval against A includes zero. The silhouette, which no term of the fit uses, loses 0.007 IoU (median). The fit's corrections are in 3D: bodies move 0.1 m (mostly along the camera ray), the feet come to the ground position (0.25 → 0.12 m), heights move towards the prior (1.73 → 1.76 m), and the most extreme leans come down. Whether those are right in 3D cannot be measured here.
2. **A loose pose overfits.** At 0.4 rad, the fit matches the landmarks it was given better and the hidden ones clearly worse (0.954 → 0.923 within 5%). Between 0.05 and 0.2 rad the differences are within noise. 0.1 rad is the default: the best share within 5%, and pose changes small enough to keep SAM 3D Body's pose (on inc_6548, a median landmark move of 2 cm, 0.7° rms over the joints).
3. **The stature prior is the term most against the image.** Without it, hidden landmarks improve by 0.003 of the box height (the interval just reaches zero, one of six comparisons), but the silhouette gets worse (0.682) and the heights fall to 1.71 m. It is kept. Whether SAM 3D Body under contact (1.71-1.73 m) or the prior (1.81 m) is nearer real players' heights is not known. The hand labels will say which places landmarks better in the image.
4. **SAM 3D Body does not lean towards the camera** (unlike B's first fits). Its trunk's lean along the ray is median −1.5° (43% towards the camera), with 6.4° median size each way, and 12.4° in all. Without the upright prior, the fit leans bodies *more* (to 15-17°). The 2D model's definitions explain part of it (next section).

## A ground position far from the image

The ground position's loss first grew linearly beyond 3 spreads, as B's does. On a 15-person incident (inc_6548), one 44 px player's ground position (from its mask) was 3.3 m from where the image and SAM 3D Body put the body. To reach it, the fit tipped the body over (feet-to-neck lean 6° → 62°, turned 75°) and splayed its legs. The loss now levels off (Geman-McClure: quadratic near zero, at most 3² = 9). Within a few spreads the ground position pulls as before; far beyond, it hardly does. That player then stays upright (lean 4°), and the panel notes the 3.4 m conflict. The incident's other bodies still come to their ground positions (median 0.13 → 0.05 m).

## Definition offsets

On landmarks SAM 3D Body did not see, RTMPose-l and MHR disagree consistently about where some landmarks are (`hybrid-bodies offsets`). Values are median vertical offsets, as shares of the box height, RTMPose minus the body; positive means RTMPose's point is lower.

| Landmark | Pooled | Six frames |
|---|---|---|
| Shoulders | +0.011, +0.013 | all +0.003 to +0.019 |
| Hips, pelvis | −0.009, −0.008, −0.012 | all −0.003 to −0.019 |
| Neck | −0.007 | all −0.003 to −0.014 |
| Eyes, ears | +0.006 to +0.010 | all positive |
| Heels | +0.009, +0.004 | mostly positive |
| Knees, ankles, wrists, nose | within ±0.003 | mixed signs |

That is 1-2.5 cm on a person: RTMPose's trunk is shorter than MHR's. With MHR's proportions fixed, the fit can only reach those points by foreshortening the trunk, which means bending or tilting it along the camera's ray. So the vertical offsets are taken off the 2D landmarks before the fit (`offsets/rtmpose-l-halpe26.json`, measured on all six frames; the evaluation used offsets measured on the other stretches only). Only the vertical part is used: a horizontal offset would depend on the way the person faces.

**Effect:**

- In the image, the offsets are neutral. They cannot score better against RTMPose's own points, since they move the body off them by design.
- Without the upright prior, they halve the gap in lean (16.9° → 15.2°).
- They are on by default, because the fit should correct the pose and the placement, not the definitions. The panel can turn them off (API `offsets=none`).
- The hand labels will decide. Both runs are cached: `hybrid.npz` and `hybrid-as-given.npz`.
- If the default 2D model changes, measure its offsets again: `hybrid-bodies holdout`, then `hybrid-bodies offsets --landmarks <model> --save`.

The offsets include any systematic error of SAM 3D Body's own (its shoulders always too high, say), which the fit then keeps rather than hiding in the pose.

## First real run (inc_c9f6, 10 people, then pose 0.2 rad, before the offsets)

| Person | Height (A → C) | Feet to ground position | Off RTMPose | IoU | Correction |
|---|---|---|---|---|---|
| det_000 | 1.77 → 1.79 ± 0.05 | 0.23 → 0.09 m | 1.6 → 0.6 px | 0.79 → 0.78 | 0.30 m away along the ray, turned 12° |
| det_004 | 1.71 → 1.72 | 0.76 → 0.36 | 2.9 → 1.5 | 0.80 → 0.78 | lean 16° → 7° |
| det_005 | 1.75 → 1.74 | 0.90 → 0.44 | 4.4 → 1.5 | 0.68 → 0.69 | **turned 43° (facing −37°)**: flagged |
| det_008 | 1.55 → 1.65 | 0.19 → 0.17 | 1.5 → 1.5 | 0.79 → 0.79 | 1.06× larger |

- Height spreads came out 4-5 cm and the body's place along its ray 11-20 cm (one sigma). The evidence pins the height a little more than the prior alone (6.5 cm) does.
- det_005 is crowded. SAM 3D Body's facing and RTMPose's landmarks disagreed, and the fit turned the body; the panel says so. Which was right is a question for the hand labels.

## Not measured yet, next steps

1. **Hand labels** (`body report`, once about 30 people are labelled): C as run (`hybrid`) and with the landmarks as given (`hybrid-as-given`), against A, B and the 2D models, on the people of calibrated incidents.
2. **3D:** nothing here checks depth, height or lean against truth. WorldPose-style data would.
3. **Neighbouring frames:** C fits the incident frame alone. B's window pinned its depth (pelvis spread 0.24 → 0.10 m); C over a window would need SAM 3D Body on each neighbouring frame (about 0.6 s a person a frame) and a temporal term.
4. **Facing:** C keeps SAM 3D Body's facing unless the 2D landmarks pull it round. The track's direction of motion is not used: players run backwards and sideways (a defender holding the line). It could be shown beside the fitted facing as a check.
5. **Planted feet** come from the incident frame's ground position. B also takes them from the tracked ground positions.

## Reproduce

```
python -m backend.vision.evaluation hybrid-bodies holdout --report data/reports/hybrid-holdout.json   # GPU; caches SAM per fold
python -m backend.vision.evaluation hybrid-bodies offsets [--save]
python -m backend.vision.evaluation hybrid-bodies labelled            # caches hybrid.npz and hybrid-as-given.npz
python -m backend.vision.evaluation body report [--min-people 30]
```

In the app: **Offside selection** → **3D bodies** → style **C: hybrid** → **Reconstruct and fit the bodies**.
