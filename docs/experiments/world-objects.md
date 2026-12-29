# Players and the ball in the world

**Date:** 2026-12-06
**Scope:** the second step of reconstructing the incident as one scene (after [world-coordinates.md](world-coordinates.md)). Each player is placed on the pitch from their ground position and their reconstructed body, with the ground projection kept apart from the body. The ball gets its own 3D position: on the pitch, or in the air at a height read from its path through the neighbouring frames, and adjustable by hand.
**Code:**
- [`backend/vision/world/people.py`](../../backend/vision/world/people.py): ground projection, root transform, feet against the ground contacts, placement.
- [`backend/vision/world/ball.py`](../../backend/vision/world/ball.py): the ball's readings and its path fit.
- [`backend/vision/world/models.py`](../../backend/vision/world/models.py): `GroundProjection`, `RootTransform`, `WorldFoot`, `WorldJoint`, `BallReconstruction` and its parts, on `WorldObject`.
- The selection ([`backend/api/selection.py`](../../backend/api/selection.py)) now reads the tracks around the incident: who is in the air, and the ball's path. `ScenePerson` carries the feet ground positions saw and the track's airborne state; `SceneBall` carries the ball's reading.
- Benchmark: [`backend/vision/evaluation/ball_height_benchmark.py`](../../backend/vision/evaluation/ball_height_benchmark.py) (`evaluation ball-height synthetic|incidents`).
- UI: the ball inspector of the **Offside selection** view (`selection/SelectionPanel.tsx`), the 3D scene (`scene/incident-scene.ts`, `scene/IncidentScene.tsx`).
- Tests: `tests/unit/test_world_objects.py`, `tests/integration/test_world_api.py`, `tests/integration/test_selection_api.py`, `apps/web/src/selection/selection.test.tsx`.

**Status:** implemented and tested. The ball's height was measured on synthetic flights through the saved incidents' real camera tracks; there is no ball-height truth on the saved incidents or in SoccerNet GSR. The player placement's choices are explained below and checked on the saved incidents, but no truth was available for them either.

## Players

For each person:

1. **Ground projection** (`WorldObject.ground`): the pitch point under their support, from `ground_positions` (their feet, else the mask, hips or box) or the user's click. When their player track has them **in the air** at the incident frame, it is the track's point instead: under the line from take-off to landing. One frame's feet would put a jumping player on the pitch beyond where they are, along the camera's rays. The ground projection does not move while they are in the air.
2. **Body pose** (`WorldObject.pose`): the reconstruction's 26 joints in world metres, each with its confidence level when the record is summarised.
3. **Root transform** (`WorldObject.root`): origin at the pelvis; axes upright, turned to the body's facing (columns: left, up, forward). The joints in the root frame are `Rᵀ (joint − origin)`. The record also gives the pelvis's height above the pitch and above the lowest foot.
4. **Placement**: as the reconstruction put the body (`align=image`, the default), or moved sideways onto the ground contacts (`align=ground`).
5. **Feet against the ground contacts** (`WorldObject.feet`): each foot of the body is the horizontal centre of its ankle, heel and toes, at its lowest point (the sole). A foot within 0.15 m of the pitch is on it. That is the `lifted_m` of `ground_positions`. Each body foot on the pitch is matched with the foot `ground_positions` saw on the same side. When the swapped pairing fits better, it is used instead (2D landmarks swap left and right) and noted. The mean offset of the matched pairs is the body's offset from where it stands (`alignment.matched = "contact_feet"`). When no pair exists (the person is in the air, the feet are unseen, or the placement was clicked), the feet's centre is compared with the ground projection (`"support"`).
6. **Vertical**:
   - a person whose track has them on the pitch has their lowest point put on it;
   - a person in the air has their lowest point put at the height the track measured for their lower foot;
   - with no track (one frame cannot tell), only a body sunk into the pitch is lifted.

   A move under 5 cm counts as fit noise and is not made: approach B's lowest joints sit up to 3.4 cm under the pitch.
7. **Orientation**: the root's heading is the body's own estimated facing, from its hips and shoulders: the summary's, or worked out from the joints for an older record. The mesh is not turned. Its reconstruction already gave it this orientation.

A person with no body stands at their ground projection. When their track has them in the air, they are raised to the track's height.

The tracked ground positions go through the camera track. They are computed when player tracking finishes (if a camera track exists) and again when camera tracking finishes (if player tracks exist), so the order of the two jobs does not matter. Positions made with other tracks than the current ones are not used, and the selection says so in its warnings.

The tracks are used only when the camera track's camera agrees with the calibration's at the incident frame (median 6 px over the frame, as for the bodies' neighbouring frames). A track's observation at the incident frame must also have the detection's box (IoU ≥ 0.9). The body reconstructions take the airborne state from the same place. Approach A's anchor height and B/C's ground evidence now come from the selection's person (the track), not from the single frame's ground position. In one frame that state is always unknown.

### Choices

- **Feet, not centres.** Before, the offset was the body's feet centre against the ground position, the midpoint of the feet ground positions saw. With one foot seen, the ground position is under that foot, but the body's centre is half a stance away. Matching foot to foot compares like with like.
- **Only feet on the pitch are matched.** One frame's foot ground point assumes the foot is on the pitch, so a lifted foot projects beyond where it is. The body knows each foot's height; only its grounded feet are compared.
- **No turning.** The ground positions' two feet are 0.2-0.4 m apart, and each is 0.1-0.3 m uncertain at broadcast distances. A heading from them would be noisier than the body's own.

### On the saved incidents

The scenes were built read-only (`align=image`). Every person on these incidents had a tracked ground position at the incident frame, and none was in the air. So the jump path is exercised by the unit tests only.

| Incident, bodies | People | Feet matched to contacts | Swapped | Feet offset, median / max | Vertical moves |
|---|---|---|---|---|---|
| inc_5e86, A | 14 | 12 | 1 | 0.18 / 0.60 m | none |
| inc_5e86, B | 14 | 12 | 1 | 0.10 / 3.21 m | none |
| inc_5e86, C | 14 | 12 | 1 | 0.12 / 0.60 m | none |
| inc_c9f6, A | 10 | 10 | 2 | 0.12 / 1.27 m | none |
| inc_c9f6, B | 10 | 10 | 2 | 0.12 / 0.33 m | none |
| inc_6548, A | 15 | 14 | 1 | 0.13 / 3.27 m | none |
| inc_6548, B | 15 | 14 | 0 | 0.07 / 0.18 m | none |
| inc_39bc, C | 10 | 10 | 1 | 0.07 / 0.39 m | none |
| inc_c454, A | 11 | 11 | 0 | 0.26 / 0.48 m | none |
| inc_c454, C | 11 | 11 | 0 | 0.12 / 0.52 m | none |

The same bodies measured centre-to-midpoint (world-coordinates.md) gave 0.27, 0.22 and 0.20 m medians on inc_5e86. Foot to foot, they give 0.18, 0.10 and 0.12 m. The pelvis is 0.75-0.88 m up (median per scene).

## The ball

The ball's centre is put on its pixel's ray, at a height read from this evidence (`BallReconstruction.hypotheses`):

| Reading | What it is |
|---|---|
| `ground_plane` | On the pitch: the ray at the ball's radius, 0.11 m |
| `size` | The detector's box is the ball's diameter in pixels, which gives its distance from the camera, `f · 0.22 m / size` |
| `contact` | The incident frame is the moment the ball is played, so it touches a player then. When its pixel is in a person's box (grown 15%), it is where its ray passes over their ground projection, give or take their reach (0.35 m) |
| `rolling` / `ballistic` | The best path through the neighbouring frames, on the pitch or with any piece in flight |

**Which ball.** The person detector's best ball in the incident frame; when it finds none, the ball track's point at the incident frame (`origin: "track"`). The ball detector looks at three frames at full resolution and sees small, moving balls the person detector misses: on the header incident it found the ball and the person detector did not.

`state` is `ground`, `airborne`, or `unknown` (assumed on the pitch: nothing measured it). `method` is `ground_plane`, `trajectory`, `manual` or `manual_point_under`. The system's reading (`automatic_*`) is kept beside the user's.

### The path

> **Replaced on 2026-12-29:** the path now goes through several bounces and touches and is tied to the players' body parts ([airborne.md](airborne.md)). Against true heights, the one-break path below was a median 1.2 m off for balls 1-2 m up; the new one is 0.1 m off. What follows is how it was.

- **Detections.** The ball track's *detected* points are used. In a frame the tracker bridged by flow or interpolation, the frame's own detector candidate is also used when it lies within 6 px of the tracker's point: the detector saw the ball there, below the score the tracker associates at. Predicted points are never used. Each detection comes with the camera of its frame from the camera track, which pans and zooms. Frames outside the camera track (another shot) and frames the source repeats are left out. The window is ±0.8 s, cut at any kick the tracker found outside ±2 frames of the incident frame.
- **The contact.** When the ball is on a person, the path's position at the incident frame is tied to the contact point (one sigma: their ground position's error and their reach). This pins the depth along the rays, which a far camera and a small ball leave loose.
- **The break.** The incident frame is the moment the ball is played, so the path may break there. When the tracker flagged a kick there and one side of it has fewer than 4 detections, only the other side is fitted: one piece across a header would be wrong. The break is at a kick the tracker found within ±2 frames, else at whichever frame in ±2 two rolling pieces fit best. On the saved incidents the tracker had not flagged the pass itself. Fitting through it left 4-7 px RMS, with the ballistic model "explaining" the dribble-plus-pass as a 6 m high ball. With the break, two rolling pieces fit at 1.1 px.
- **The pieces.** Each side is either rolling (on the pitch, 4 parameters) or ballistic (free flight, 5 parameters). Both have air drag, `−k |v| v` with `k = 0.015 1/m`, taken from each piece's velocity at the break, plus a constant horizontal acceleration with a 4 m/s² prior (friction, drag's spread, spin). The ball's position is continuous across the break; it is shared, at the radius unless both sides fly. Six paths are fitted: one piece rolling or flying, and the four pairs. A path below the pitch and speeds over 40 m/s are penalised.
- **Fit.** Each path is first solved as linear least squares: each ray gives two equations, each size one. Then it is refined on the pixels (undistorted, through each frame's pinhole camera) and the sizes' log distances, with a soft-L1 loss.
- **Noise.** The tracker's sigma for a detected point (3.5 px on the saved incidents) is its error against the truth, the camera track's included. The detections scatter far less about a smooth path: 1.1 px on the saved incidents' best paths. So the paths are compared at the scatter the best one leaves, never below 0.75 px.
- **Choice.** Flight must beat rolling by 10 in BIC ("strong"). The ball is then called airborne at the incident frame only if its height there is at least 0.15 m and two sigmas above the radius. A height sigma is the fit's covariance times 1.25 (see below).

Without a usable path, the contact decides alone. It lifts the ball only when the ball on the pitch would be more than 3 reach sigmas from the player and the height is at most 3.2 m. Otherwise a ball at a player's feet, a little in front of them, would be lifted. On the saved incidents, balls at a passer's feet are 0.8-2.4 sigmas off; the header is 33.

Gravity is what makes the height measurable from a moving camera. With known downward acceleration, a path has one scale along the rays, which a path in straight lines would leave free. The apparent size pins that scale further.

### Measured and chosen constants

| Constant | Value | How |
|---|---|---|
| Size distance factor | 1 / 1.0175 | Median ratio of the size's distance to the pitch's, over the 853 detections of the 8 saved incidents with ball and camera tracks (most of those balls roll) |
| Size log sigma | 0.1 | Robust sigma of that log ratio: 0.097 |
| Sigma inflation | 1.25 | 95% of synthetic flights within 2 sigmas on seed 0, checked on seed 1 |
| Flight BIC, airborne minimum | 10, 0.15 m and 2 sigma | Chosen, not tuned |
| Drag `k` | 0.015 1/m | Physics: `ρ Cd A / 2m` with Cd 0.25-0.45 gives 0.013-0.024 |

### Synthetic flights

`evaluation ball-height synthetic` simulates balls through the real cameras of the saved incidents' camera tracks, frame by frame. Each ball starts where the tracked ball was at the incident frame. Five kinds of play, 40 balls each (fewer for mid-flight, which can leave the frame):

- a ground pass;
- a lofted pass from the ground;
- a volley at 0.4-1 m;
- a header at 1.8-2.6 m;
- a ball in mid-flight at 2-10 m, with no break.

The flight is integrated step by step with gravity and quadratic drag. Its drag coefficient is drawn from 0.008-0.024, while the fit assumes 0.015. Balls bounce and roll with friction, and the pass may be a frame off the incident frame. The detections get the scatter and size bias measured above (1.1 px; sizes 1.75% small, ±9.7% in log). 10% of them are missed and 3% are wild (15 px off). The camera tracks are the real ones, but the detections are simulated: real detector failures (occlusion at a player's foot, blur) are only approximated.

Seed 1 (held out; seed 0 chose the sigma inflation):

| Kind | Called airborne | True height (median) | Height error, median / p90 | Truth within 2σ |
|---|---|---|---|---|
| ground pass | 0% | 0.11 m | 0.00 / 0.00 m | |
| lofted pass | 30% | 0.11 m | 0.00 / 0.05 m | 83% |
| volley | 12% | 0.71 m | 0.56 / 0.86 m | 80% |
| header | 100% | 2.26 m | 0.19 / 0.50 m | 100% |
| mid-flight | 92% | 4.88 m | 0.13 / 0.62 m | 88% |

Pooled over the balls with a sigma, 93% are within 2σ (seed 0: 95%). Seed 0 gave the same picture: headers 90% airborne with a 0.25 m median error, mid-flight 96% with 0.11 m, ground passes never airborne. The lofted passes called airborne are the ones kicked a frame before the incident frame, already rising, and they are right (p90 error 0.05 m).

**Without the sizes** (`--no-size`, seed 1): headers are called airborne 62% of the time with a 1.13 m median error, and mid-flight balls 85% with 0.36 m. The apparent size carries much of the depth. Its bias matters: in a first run the synthetic sizes had no bias while the fit corrected for one of 2.4%, and the heights came out 0.1-0.35 m high (median by kind).

**Volleys are mostly missed when nobody is on the ball.** (With a player on it, as at a pass, 90% are recognised: [below](#how-wrong-on-the-pitch-can-be-2026-12-28).) A ball 0.4-1 m up has a height sigma of about 0.35 m, so the 2σ rule calls it on the pitch, and a bounce right after the kick breaks the one-arc model. A miss is not small on the pitch: on the ground, a ball really 0.7 m up lands about `Δh · d / H` beyond the pitch point under it, which is 1-2 m with the camera 15-20 m up and 50-60 m away. Set such a ball's height by hand.

### How wrong "on the pitch" can be (2026-12-28)

A ball called on the pitch has no error from its reading, and the ± of a margin took its height as 0.15 m off (one sigma), whatever the call rested on. With a low camera that is most of the ± where the ball sets the line. Measured on 720 more synthetic balls (ground passes, lofted passes and volleys in equal parts, seeds 10 to 17), half of them with a player on the ball (`--contact`: their ground position off by their reach and its own error):

- **The contact settles volleys:** 90% are called airborne with a player on the ball, 15% without.
- **What the call rests on says how wrong it can be:**

| Called on the pitch because | Balls | Really above it (RMS) | Now taken as |
|---|---|---|---|
| the path rolls (BIC better than any flight by 6) | 244 | 0.07 m | 0.07 m |
| not that, but a player is on the ball | 114 | 0.14 m | 0.15 m |
| neither | 201 | 0.44 m | 0.45 m |

One ball in three being a volley is far more than in play, so these are on the careful side; the detections are simulated, with less that goes wrong than in real ones.

**The foot** ([`offside/ball_height.py`](../../backend/vision/offside/ball_height.py)). At the moment it is played the ball touches the player. Where the camera's ray to the ball passes a foot of the passer's reconstructed body (within the ball's and the foot's radius and the pose's error across the view), the foot gives a second reading of the height, as good as the foot's own place. With a low camera a metre along the ray is only centimetres of height, so it is the better one there. The two are weighed by their errors; what they disagree by is added as doubt. The ball itself is not moved. The foot's error along the view is assumed (twice that across), as for every body part.

**On the saved incidents:**

| | Its height, one sigma | ± of the first attacker | Why |
|---|---|---|---|
| fd6d | 0.15 → 0.07 m | 246 → 172 cm | it rolls |
| 6548 | 0.15 → 0.07 m | 121 → 79 cm | it rolls |
| 5e27 | 0.15 → 0.45 m | 45 → 178 cm | its path looks like a flight, and nobody is on it |
| 54a4, 39bc, afe4, bba5, 89e5, 64ab, 057e | 0.15 → 0.05 to 0.14 m | unchanged: the ball does not set the line | at the passer's foot |

- **Neither fd6d nor 6548 has the ball at a foot.** In the pictures it rolls about a metre from the player, so a tie to the foot would have been wrong there; the foot is rightly not used. Their gain is the path's, and it takes the new [ball track](ball-tracking.md#the-path-over-the-whole-clip-2026-12-28): with the old one neither path was clear.
- No incident yet has a ball at a foot that also sets the line, so what the foot is worth in a margin has not been seen.
- No verdict changed.

### On the saved incidents

`evaluation ball-height incidents`: every incident frame is a pass.

| Incident | Detections | Best path | Flight evidence | At the incident frame |
|---|---|---|---|---|
| inc_39bc | 33 | rolling, then rolling (1.1 px) | −50 | on the pitch |
| inc_c8ed | 35 | rolling, then rolling (1.1 px) | −32 | on the pitch |
| inc_c454 | 19 | rolling (1.2 px) | −51 | on the pitch |
| inc_c9f6 | 23 | rolling, then rolling (2.3 px) | −13 | on the pitch |
| inc_6548 | 28 | rolling, then rolling (2.7 px) | −0.6 | on the pitch |
| inc_5e27 | 19 (after the frame only) | ballistic (4.5 px) | +49 | flies, but 1.0 ± 1.0 m up: on the pitch |
| inc_5e86, inc_f1a5 | 2-3 | not fitted | | assumed on the pitch |

inc_6548 is close between a ground pass and a lofted one (rolling, then ballistic at 22 m/s); both put the ball on the pitch at the kick. inc_5e27's track starts at the incident frame, and its sizes say the ball is nearer than the pitch would put it. The path flies, but too uncertainly at the kick to call it in the air. These are real incident frames, but with no truth to score against.

### A header (inc_edbf)

The incident frame is a header: det_003 is in the air, and the ball is on his head. Here is what each step did:

| Inputs | Ball | det_003 |
|---|---|---|
| One frame (no tracks) | On the pitch beyond the far touchline (20.1, −1.8): the homography's answer | On the pitch at (23.0, 5.0): his raised foot taken as planted |
| Camera and player tracks | | In the air (frames 122-138, lower foot 0.90 m up); ground projection (24.3, 11.4) |
| Ball path alone | 5 detections in the window (the tracker's kicks at −6 and +11 cut it; most frames near the head are bridged): not fitted; on the pitch | |
| With on-path candidates and the one-sided break | 11 detections after the header: still on the pitch (the far camera, 90 m away, leaves the depth loose; the flight fit hits the speed limit) | |
| With the contact | **1.92 ± 0.08 m**, over (24.0, 11.8): a ballistic flight after the header at 1.1 px RMS, 7 m/s. Contact alone: 1.88 m | Hybrid bodies reconstructed: feet 0.93 m up at (24.1, 11.4), pelvis 1.49 m, 0.21 m from his ground projection |

On inc_da30 the contact lifts the "ball" to 0.69 m. That detection is the runner's hand or shorts, not the ball: a false detection, not a false contact.

### Adjusting it by hand

The selected ball in the **Offside selection** view shows:

- its state, and where it came from;
- every reading, with **Use** to set that height;
- a height slider (0-10 m) and number (0-40 m);
- **Click the pitch under the ball**: its height is where its ray passes over that point (`world.frames.image_to_world_over`);
- **Back to the system's height**.

The ball stays on its ray whatever its height: the pixel is the evidence, the height is the unknown. In the API, `PUT .../selection/ball` takes `image`, `height_m` or `under_image`, and `DELETE .../selection/ball/height` goes back to the system's height. A stored correction keeps a height only when the user set one. Corrections stored before this change always held one (0.11 m unless changed), so they still pin the height until **Back to the system's height**.

The 3D scene draws the ball's fitted path and the line down to the pitch under it. The role rings are drawn on the pitch under each person as drawn: under their body's feet, wherever its reconstruction put it (a ring on the ground projection was left behind when the body stood elsewhere). A player in the air gets a line straight down to the pitch.

## Timing

A ball path takes 10-230 ms to fit (six to ten small least-squares problems) and is cached per input. The tracking records are megabytes, so the selection API parses each one once per version of its file. A repeated selection or world request then takes about 5 ms; the first one takes 0.2-0.5 s.

## Limits and next steps

- `evaluation ball-height synthetic --contact --trials 18 --seed 10` (to 17) gives the table of how wrong "on the pitch" can be.

- **No ball-height truth.** The synthetic test uses real cameras but simulated detections. Hand-marking a few airborne balls (the pitch point under them, as the UI now allows) on real clips would give a check.
- The contact trusts the incident frame to be the moment of play, and the box to be the toucher's. A ball passing in front of a player's body at another moment would be put at that player's depth. A false ball detection on a player (inc_da30) is lifted to where it is on them.
- One break at the incident frame. Bounces, deflections and a second touch inside the window break the model, and the fit reports a poor RMS. Spin (Magnus) is left to the free horizontal acceleration.
- The track-based airborne state depends on `ground_positions`' jump rule (a body rise of 0.3 m or more). None of the saved incidents' players were in the air at the incident frame.
- People without a body have no facing; the 3D scene still turns their figures towards the ball.
