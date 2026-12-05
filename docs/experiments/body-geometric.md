# 3D bodies, approach B: geometry first

**Date:** 2026-12-04
**Scope:** the second of the 3D human reconstruction styles. Each person's 2D landmarks are fitted as a 3D skeleton to the calibrated camera, the pitch, approximate human proportions and neighbouring frames. The aim is body landmarks in the right world positions, even where the result looks less like a person. Approach A ([`body-appearance.md`](./body-appearance.md)) is the realistic end of the comparison; this one is the geometric end.
**Code:**
- [`backend/vision/reconstruction/geometric`](../../backend/vision/reconstruction/geometric):
  - `skeleton.py`: joints, bones, the template and its proportions, the priors' spreads;
  - `problem.py`: the energy as residual blocks, with a sparse Jacobian;
  - `initial.py`: the first skeleton;
  - `solve.py`: Levenberg-Marquardt, the window, the hypotheses, the uncertainty;
  - `mannequin.py`: the mesh;
  - `frame.py`: one frame's people as the stored record.
- [`backend/api/body_windows.py`](../../backend/api/body_windows.py): each person's window from the stored tracks, keypoints, camera track and tracked ground positions.
- API: the same routes as approach A, with `approach=geometric` (`bodies_geometric.json`, `bodies_geometric.glb`).
- UI: **Offside selection** → **3D bodies** → style **B**. It has the window, the hypotheses and the five weights; each person's height, placement spread, uncertain joints, alternatives and energies; and the mannequins in the 3D scene.
- Evaluation: [`geometric_benchmark.py`](../../backend/vision/evaluation/geometric_benchmark.py) (`geometric truth|synthetic|labelled`), and `body report` for the hand labels.

**Status:** built, tested (unit tests including a full Jacobian check; API; web), and run on two real incidents. Measured on synthetic 3D poses. **Not yet measured against hand labels:** 4 of the 100 sample players are labelled.

## The energy

`E = w_r E_reprojection + w_b E_bone + w_g E_ground + w_p E_pose + w_t E_temporal`. Every term is a sum of squared residuals, each divided by its spread, so a term is a negative log-likelihood and a weight says how far it is trusted. All weights are 1 by default and can be changed per run.

**Unknowns:**
- every canonical landmark (26, Halpe's by meaning) as a 3D joint in every frame of the window;
- the person's stature;
- one length factor per bone group, left and right sharing one.

| Term | Residuals | Spread |
|---|---|---|
| Reprojection | Each joint through its frame's camera (lens removed beforehand) against its 2D landmark; pseudo-Huber beyond 3 spreads | 2% of the box height / √confidence, at least 1 px; ×1.5 for loose landmarks (SynthPose heel and small toe, derived neck/pelvis) |
| Bone | Each bone's length in each frame against the person's: stature × template share × group factor. Neck and pelvis on the trunk line through the shoulders' and hips' middles | 5 cm per frame; group factors 8–35% (log), stature 1.81 ± 0.065 m (players) |
| Ground | No joint below its floor (feet −3 cm per point, each sole ≥ 0, ankles ≥ 4 cm). The lower sole on the pitch (or at the airborne height). A planted foot on it. The feet's centre at the ground position, within its covariance + 10 cm | 2 cm contact, 1 cm floors |
| Pose | Joint limits, zero inside their range: knees bend backwards ≤ 160°, elbows ≤ 150°, hip extension and crossing, trunk twist ≤ 60°, lean ≤ 70°, nose in front of the neck, ears ordered, ankle range, small toe outside. An upright trunk. A weak pull of each limb's direction, in the body's axes, towards a standing template | 0.1–0.2 per limit; upright sin 10°; template 0.3 m |
| Temporal | Each joint's acceleration across neighbouring frames, robust beyond 2 spreads (kicks). The pelvis no faster than 10 m/s | 20–110 m/s² by joint |

The proportions are the usual anthropometric shares (Drillis and Contini, as tabled by Winter), placed where COCO/Halpe annotators put keypoints. They are starting points and were not fitted to our keypoint definitions. The measurements below show that this matters.

## The fit

1. **First skeleton.** The person stands at their ground position. The facing comes from a 5° search over the torso and head landmarks' layout. Then, bone by bone from the pelvis, each seen joint goes on its ray at the template's bone length from its parent. Of the two points there, the one nearer the template's direction (or the neighbouring frame's) is taken.
2. **Incident frame alone**, then **hypotheses**: the 2D's left and right swapped (all, or the legs only); each elbow, wrist and knee moved to its other point on its ray; each foot and the head mirrored in depth. A hypothesis replaces the fit only if its energy is lower by more than 6; those within 6 of the best are kept as alternatives.
3. **Neighbouring frames**, outwards, each fitted alone from its neighbour's skeleton (a limb swinging through the depth of its joint is followed, not flipped). Then **the whole window together** with the temporal term and shared bone lengths. The best 3 alternatives are rescored over the window.
4. **Uncertainty** of the incident frame from the Laplace covariance (`(JᵀJ)⁻¹`): each joint's spread overall, along its camera ray, and relative to the pelvis (the pose's shape). **Ambiguity** is the farthest a joint is in a plausible alternative. A joint is **uncertain** (drawn thin, listed in the panel) when no frame saw it, or its ambiguity or pose spread exceeds 15 cm.

**Neighbouring frames** come from the track through the incident frame. The keypoints are the tracking job's (SynthPose). Each frame's camera comes from the camera track, which must agree with the calibration at the incident frame within 6 px. The two 2D models define keypoints differently: Halpe's neck is 3–4% of the box height above SynthPose's, and the hips differ by ~2%. So the neighbours are moved by each landmark's median offset between the two models on the incident frame's people (≥ 5 people).

## Findings while building (each changed the design)

| Found | Change |
|---|---|
| The contact term on the *minimum* of six noisy foot points was biased low, which pulled the body towards the camera | Contact on each foot's sole (the mean of its points); the hard floor on soles, with a 3 cm tolerance per point |
| Without ground contact, noisy 2D slides the body 0.4 m towards the camera: noise inflates the apparent size | Ground contact tight (2 cm). It is what fixes depth |
| Rigid bones shared over a window became as long as their longest noisy projection, so stature grew with the window | Bones 5 cm per frame; the stature prior counted once per frame. On synthetic sequences the incident frame's error then fell with the window: 10.3 cm (alone), 5.6 (±1), 4.8 (±3), 4.5 (±5) |
| On a real incident every trunk leaned towards the camera (median 10.6°, mostly against the running direction): a tilt along the ray is invisible, so small forces set it | Upright prior at 10°: median 2–5°, reprojection unchanged |
| Constant-velocity drift along the ray is free under an acceleration term (a pelvis "ran" at 22 m/s) | Pelvis speed limit, 10 m/s |
| Accepting any lower-energy hypothesis picked wrong solutions as often as right ones | Switch only beyond 6; keep the rest as alternatives |

## Synthetic poses (no hand labels needed)

**Truth:** approach A's model (SAM 3D Body, unprompted) on 85 people at least 40 px tall in 7 calibrated incidents, placed by ground contact. Each is projected through its incident's real camera (lens included), with Gaussian pixel noise, 15% of landmarks dropped, and the ground position moved by 0.3 m. Single frames only. The 2D errors are white noise, not a 2D model's (swaps, borrowed limbs). B never sees the 3D.

**Caveat found:** SAM's keypoints have other proportions than B's template. Its hip half-width is 0.046 against 0.085 of the stature, its torso 0.325 against 0.29, upper arm 0.157 against 0.186, shank 0.224 against 0.247. Its statures (median 1.74 m) are also below B's prior. So the test was run twice: with B's own template (*mismatched*, as B would be against a 2D model whose definitions it does not match), and with SAM's median proportions (*matched*). MPJPE and *shape* (after removing the mean offset) are in metres, over the 25 landmarks SAM has.

| Noise (of box height) | Variant | MPJPE | Shape | Along the ray | Across | Limb depth order | Inside 95% | Truth among kept solutions (10 cm) |
|---|---|---|---|---|---|---|---|---|
| 1% | B, matched | **0.199** | 0.144 | 0.194 | 0.024 | 0.70 | 0.95 | 0.54 |
| 1% | B, mismatched | 0.223 | 0.170 | 0.216 | 0.028 | 0.68 | 0.92 | 0.48 |
| 1% | Flat baseline | 0.275 | **0.134** | 0.273 | 0.018 | 0.65 | | |
| 2% | B, matched | **0.219** | 0.153 | 0.210 | 0.039 | 0.69 | 0.90 | 0.48 |
| 2% | B, mismatched | 0.257 | 0.181 | 0.248 | 0.041 | 0.68 | 0.89 | 0.42 |
| 2% | Flat baseline | 0.272 | **0.143** | 0.265 | 0.037 | 0.66 | | |
| 4% | B, matched | **0.248** | 0.175 | 0.226 | 0.070 | 0.68 | 0.63 | 0.39 |
| 4% | B, mismatched | 0.266 | 0.189 | 0.245 | 0.071 | 0.68 | 0.62 | 0.35 |
| 4% | Flat baseline | 0.313 | **0.161** | 0.294 | 0.073 | 0.61 | | |

The flat baseline puts every landmark's ray at the vertical plane through the ground position.

**Ablations** (mismatched, 2% noise), MPJPE:
- full: 0.257;
- without hypotheses: 0.256 (but the truth is among the kept solutions only 0.21 of the time, against 0.42);
- without the pose term: 0.262 (arms 0.245 against 0.224);
- without the ground term: **2.13**.

**What this says:**
1. **Where the body is** (along the ray) is B's gain: 20–25% better than flat, and nothing works without ground contact.
2. **The pose's shape in depth is not better than flat.** Limb depth order is right 68–70% of the time, against 50% for a coin. One view does not fix it, and the priors only lean it. This is the limitation the request names. B keeps it as alternatives and spreads instead of hiding it: with hypotheses, the truth is within 10 cm of a kept solution twice as often.
3. **The Laplace spreads are about right at low noise** (90–95% inside their 95% ellipsoid at 1–2%) and **overconfident at 4%** (60%).
4. **Proportions matter**: matching them cuts MPJPE by 0.02–0.04 m. B's proportions should be set from the 2D model's keypoint definitions, which nothing here measures yet (see next steps).
5. Statures come out 7–10 cm above SAM's: the 1.81 m prior wins against SAM's short people. Whether SAM or the prior is nearer the truth for real players is not known.

The temporal window has no 3D truth here. On template-proportioned synthetic sequences (an arm swinging through the depth of the shoulder, 1.5 px noise, 8 sequences), it brought the incident frame from 10.3 cm to 4.5 cm (±5).

## Real incidents (no truth)

Two Leicester incidents (15 and 10 people, 63–133 px tall, RTMPose-l landmarks, ground positions, tracks and a camera track), CPU only:

| | Alone (±0) | Window ±3 |
|---|---|---|
| Time | 5.5 s / 3.2 s | 19 s / 11 s (about 1.2 s a person) |
| Off the incident frame's 2D landmarks (median px) | 0.39 / 0.29 | 1.11 / 1.27 |
| Body placed along the ray (pelvis one-sigma, median) | 0.24 / 0.20 m | 0.10 / 0.10 m |
| Uncertain joints per person (median of 26) | 25 / 21.5 | 4 / 2 |
| People with a plausible alternative | 15 / 10 | 6 / 3 |
| Fitted with the 2D's legs swapped | 0 / 0 | 1 / 1 |
| Feet to ground position (median) | 0.11 / 0.05 m | 0.11 / 0.16 m |
| Trunk lean towards the camera (median) | +4.0° / +6.7° | +2.1° / +4.6° |

- **The window trades about 1 px** against the incident frame's own 2D landmarks for consistency with its neighbours (SynthPose, aligned). That is well inside the 2D models' disagreement (1–4% of the box height). In return, the body's placement and the pose's shape go from mostly unknown to mostly pinned (25 → 4 uncertain joints).
- **Statures** come out 1.76–1.87 m. They stay close to the prior, because the stature prior counts per frame.
- **Two people failed visibly:**
  - det_010, by the advertising board, has legs partly hidden;
  - det_013 is crowded.
  Their feet ended 3–4 m from mask-based ground positions, and the panel notes the conflict ("the 2D feet or the ground position is wrong").
- **Against approach A** (same 10 people): the joints are 0.27 m apart (median), 0.12 m after removing each body's offset. A's statures are 1.55–1.83 m, B's 1.78–1.86. A's keypoints are 0.99 px from the 2D landmarks, B's 1.27 (window) or 0.29 (alone).

## Hand labels (waiting)

`geometric labelled --window 0,3` has cached B's projected landmarks on the sample. B fits **32 of the 100 people**: only 6 incidents of the sample have a calibration with a full camera (4 more have older calibrations without one; recalibrating them would add about 23 people). 22 of the 32 have a window. `body report` scores B, the 2D models and A on those same people, but per-landmark scores need about 20 labelled people among the 32: p003 p006 p008 p009 p012 p016 p019 p020 p021 p022 p028 p030 p031 p034 p037 p043 p045 p046 p051 p059 p062 p063 p070 p071 p072 p075 p078 p081 p086 p091 p092 p098.

The hand labels can only check B in the image: whether its fit, priors and window move landmarks away from the truth, and whether it places hidden landmarks better than the 2D models guess them. They cannot check depth.

## Next steps

1. **Once labelled:** `body report`. Do the window and priors cost or help image accuracy; are hidden landmarks better placed? Then choose the window and confidence gate.
2. **Proportions for our keypoints:** fit the template's shares on many real windows with weak proportion priors. Bones seen side-on fix them; the window makes that possible. Then rerun `geometric synthetic` matched to them.
3. **Hybrid (approach C):** A's body as B's pose prior (its limbs' depth order in place of the standing template, which decides only 68–70% of limb depths), with B's ground contact, window and reprojection holding it to the geometry.
4. Calibrate the 4 sample incidents whose calibrations lack a full camera.
5. Speed: the fit is pure Python/NumPy on one core, about 1.2 s a person at ±3; people could be fitted in parallel processes.

## Reproduce

```
python -m backend.vision.evaluation geometric truth                  # SAM 3D Body on the calibrated incidents (GPU)
python -m backend.vision.evaluation geometric synthetic --report data/reports/geometric-synthetic.json
python -m backend.vision.evaluation geometric labelled --window 0,3
python -m backend.vision.evaluation body report [--min-people 30]
```

In the app: **Offside selection** → **3D bodies** → style **B: geometry first** → **Fit the skeletons**.
