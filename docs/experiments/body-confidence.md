# Body part confidence, quality scores and the uncertainty view

**Date:** 2026-12-06
**Scope:** every reconstructed player, whatever the approach (A, B or C, with or without neighbouring frames), now carries the same summary: the estimated pose, the body mesh, the ground position, the scale, the orientation, each landmark's confidence, the reconstruction method and a quality score. The viewer can highlight the uncertain body parts: a player's left ankle can be seen clearly while their right foot is behind another player, and the two are drawn differently.

**Code:**

- [`backend/vision/reconstruction/confidence.py`](../../backend/vision/reconstruction/confidence.py): the landmark confidence, visibility (own body, other people, frame edge), the quality score.
- [`backend/vision/reconstruction/parts.py`](../../backend/vision/reconstruction/parts.py): which body part each mesh vertex belongs to; [`geometric/mannequin.py`](../../backend/vision/reconstruction/geometric/mannequin.py) `vertex_parts` for approach B; `SamBodyEstimator.vertex_parts` for the MHR mesh (A and C).
- [`backend/vision/reconstruction/summary.py`](../../backend/vision/reconstruction/summary.py): `annotate`, run by the API on every approach's result. Models: `PersonSummary`, `LandmarkConfidence`, `QualityScore`, `ConfidenceInfo` in [`models.py`](../../backend/vision/reconstruction/models.py).
- glTF: each mesh's vertices carry `_CONFIDENCE` (a custom attribute, 0-1, NaN unknown).
- Web: [`apps/web/src/bodies/confidence.ts`](../../apps/web/src/bodies/confidence.ts) (levels, colours), [`SummaryPanel.tsx`](../../apps/web/src/bodies/SummaryPanel.tsx), the **Highlight uncertain body parts** toggle in the 3D bodies panel, the scene legend, and the confidence overlay on the frame.
- Evaluation: [`body_confidence_benchmark.py`](../../backend/vision/evaluation/body_confidence_benchmark.py) (`body-confidence labelled|report`), cache `data/reports/body-cache/confidence/`.

**Status:** built, unit- and API-tested, run in the app on three incidents (c9f6, 6548 and the crowded f1a5, on copies), and scored on the **30 hand-labelled people done so far**. The constants are not fitted to the labels yet: that waits for more labels (below).

## What each player carries

| The request | Where it is |
|---|---|
| Estimated pose | `keypoints_world` (26 canonical landmarks, world metres); A and C also keep the body model's `params` |
| Body mesh | the glTF node named `mesh`; its vertices carry `_CONFIDENCE` |
| Ground position | `summary.ground`: the feet's centre, the ground position it was compared with, how it was found, the distance, the spread (B, C) |
| Scale | `summary.scale`: stature (± spread for B and C), and for A and C the size against the body model's own estimate |
| Orientation | `summary.orientation`: facing on the pitch (0° towards +x, 90° towards +z), trunk lean, lean of the feet-to-neck line, and how sure the hips and shoulders it comes from are |
| Landmark confidence | `summary.landmarks`: per landmark the confidence, level, visibility, what hides it, the 2D model's confidence, the error from the 2D landmark, B's evidence and spread, and the reason it is not high |
| Reconstruction method | `summary.method`: the approach, body model, 2D model, and how it was run |
| Quality score | `summary.quality`: score, grade, components, the weakest; plus `offside_confidence`, the mean over the parts that count for offside (arms left out, Law 11) |

## How the confidence is made

`confidence = detector × agreement × visibility × spread`, each 0-1:

| Factor | Value |
|---|---|
| detector | the 2D model's confidence, full at 0.5 and above; at least 0.5 for B's joints seen in neighbouring frames |
| agreement | `exp(-e²/2σ²)` of the body's projection from the 2D landmark, `e` in box heights, σ = 0.07 (1 when not compared) |
| visibility | visible 1; behind the own body 0.5; behind another person 0.2; outside the frame 0 |
| spread (B) | `exp(-u/0.3 m)` of the larger of the joint's spread about the pelvis and its move in a plausible alternative |

**Levels:** high at 0.6 and above, medium at 0.25, low below. A part behind another player is therefore low however sure the 2D model was: there the 2D model may well be reading the other player's leg.

**Visibility** uses what the body puts where:

- another person hides a part when the part projects onto their detector mask and their feet are lower in the frame (as `refine_masks` orders people), or when the camera ray to it passes through their reconstructed body;
- the own body hides it when the ray passes first through one of the body's capsules (torso, its sides, shoulders, hips, head, upper arms, forearms, thighs, shins, feet), except those of the part's own limb. A heel behind its own shin is a few pixels at broadcast size, and was flagged everywhere before this exception.

**Mesh colours:** each vertex belongs to the nearest segment between two landmarks and takes their confidences mixed along it, so a shin fades from a sure knee to a hidden ankle. For the MHR mesh this is found once, on the mean body in MHR's rest pose (an A-pose, the limbs apart), and shared by every person, since every MHR mesh has the same vertices. For B's mannequin it is known from how the rods and balls are built.

**Quality score:** the weighted mean of what the person has: body parts 0.35 (the mean landmark confidence, face points a quarter), fit to the 2D landmarks 0.2, silhouette IoU 0.15, feet against the ground position 0.1 (not for A's `anchored`, which is put there), height and lean 0.1, depth spread 0.1 (B, C). Grades: good at 0.7, fair at 0.45. **A heuristic**: its weights are not fitted to anything.

## The viewer

- The 3D bodies panel's **Highlight uncertain body parts** colours each body by its parts' confidence: high a quiet grey, medium amber, low red, so the uncertain parts stand out. The scene shows the legend, and the labels show each player's quality.
- **Projected on the frame**, with the highlight on, draws each projected landmark by level: grey dots, half-filled amber, and red **rings** for low (hollow: not seen), so the level never rests on colour alone.
- The selected player's panel shows the quality and its components, method, ground position, scale, orientation and the parts that are not high, least sure first, each with why ("hidden behind det_001", "behind the own torso", "2D model unsure (0.20)", "12% of the height off the 2D landmark"). The high ones are folded away.
- The colours were checked with the dataviz palette validator against the scene's background: colour-blind separation and contrast pass. They are the status-palette steps (warning, critical) with a neutral grey.

Records made before this have no summaries: the panel asks to reconstruct again, and the meshes are drawn in team colours.

## In the app

On the crowded incident f1a5 (approach C), det_007's left ankle is detected at 0.76 by RTMPose-l but lies behind det_001's mask: it, both heels and the toes are low, "hidden behind det_001"; det_013 is mostly behind det_011. On c9f6 and 6548, which have few overlaps, the low parts are A's arms far from the 2D landmarks, feet outside the frame (6548), and B's joints with plausible alternatives.

## Against the hand labels (30 people, 2026-12-06)

`body-confidence labelled` runs approach A (prompts `worst` from RTMPose-l's cached landmarks) on the sample and keeps each landmark's evidence; `report` scores it on the people labelled done. 427 labelled landmarks of 30 people; 12% marked hidden by the labeller; 95% of A's projected landmarks within 10% of the box height.

**Does the confidence rank the errors, and find the hidden parts?** AUROC, people-bootstrap 95% intervals:

| | within 10% | within 5% | labelled hidden |
|---|---|---|---|
| **confidence (all factors)** | **0.80** [0.64, 0.95] | **0.69** [0.62, 0.76] | **0.69** [0.58, 0.79] |
| detector only | 0.61 [0.54, 0.91] | 0.59 [0.51, 0.69] | 0.51 [0.45, 0.60] |
| detector × visibility | 0.65 [0.58, 0.89] | 0.61 [0.53, 0.70] | 0.69 [0.57, 0.76] |
| detector × agreement | 0.82 [0.62, 0.97] | 0.70 [0.62, 0.77] | 0.59 [0.47, 0.68] |
| visibility only | 0.54 [0.39, 0.85] | 0.57 [0.47, 0.66] | 0.68 [0.58, 0.75] |

Paired, all factors minus the detector alone: within 10% +0.20 [−0.06, +0.27], within 5% +0.10 [−0.00, +0.20], **hidden +0.18 [+0.06, +0.26]**.

- **Hidden parts:** the 2D model's own confidence says nothing about whether a part is hidden (0.51). The visibility factor is what finds them, and the gain is outside the interval.
- **Errors:** the agreement factor carries the ranking (0.82 with the detector); the visibility adds nothing there. The gain over the detector alone is inside the interval: a tie on 30 people.
- **Levels** are in the right order:

| level | landmarks | within 10% | within 5% | median error | labelled hidden |
|---|---|---|---|---|---|
| high | 371 | 0.97 | 0.81 | 0.027 | 0.08 |
| medium | 28 | 0.86 | 0.61 | 0.043 | 0.36 |
| low | 28 | 0.79 | 0.43 | 0.059 | 0.43 |

- **Visibility against the labeller:** of the parts called behind another person, 46% are labelled hidden; behind the own body, 56%; visible, 8%. Together they find about 40% of the labelled-hidden points. So the occlusion calls are right about half the time: mask edges (the detector's masks spill over neighbours) are the likely cause, and a margin inside the occluder's mask is the first thing to try.
- **People:** Spearman between a person's mean confidence and their median error −0.65; crowded people's mean confidence 0.83 against 0.87.

**Not decided yet, for when more labels are done** (run `body-confidence report`; `labelled` again only if the sample or the 2D cache changes):

- the visibility factors (0.5, 0.2), the agreement σ, the level thresholds and the occlusion mask margin: fit them only with the people held out, as they are few;
- the quality score's weights against the people's errors;
- approaches B and C: the same rules run on them in the app, but only A is scored here (its keypoints are B's and C's comparison too). B and C cover only the 32 people of incidents with a full camera.
