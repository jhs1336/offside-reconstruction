# Offside analysis: the boundary, the attackers' margins and their uncertainty

**Date:** 2026-12-22
**Scope:** at the frame the ball is played: which goal is attacked, the second-last opponent, the ball, the offside boundary, each attacker's signed margin to it, and how uncertain that margin is. It estimates a *position*. Whether an offence happened (interfering with play, a goal kick, a throw-in) is not looked at.
**Code:**
- [`backend/vision/offside`](../../backend/vision/offside): the calculation. It takes the selection, the world scene and the bodies' meshes and returns numbers with reasons; it draws nothing and does not know the 3D viewer. `attack.py`, `body_parts.py`, `opponents.py`, `ball.py`, `inputs.py`, then `boundary.py`, `margins.py`, `uncertainty.py`, `motion.py`.
- [`backend/api/offside.py`](../../backend/api/offside.py): `GET /api/incidents/{id}/offside`. `world.place` is factored out of `world.assemble`, so the scene is built without the reprojection check.
- `selection`: the user's count of opponents out of the frame (`opponents_out_of_view`).
- [`backend/vision/evaluation/arm_boundary.py`](../../backend/vision/evaluation/arm_boundary.py): the `arm-boundary` command. [`offside_errors.py`](../../backend/vision/evaluation/offside_errors.py): `offside-errors calibration`, `bodies` and `incidents`.
- Web: `apps/web/src/offside/`, two sections in the Offside selection panel, and the boundary as a plane in its 3D scene.
- Tests: `tests/unit/test_offside.py`, `tests/unit/test_offside_margins.py`, `tests/integration/test_offside_api.py`, `selection.test.tsx`.

**Status:** implemented and tested on hand-made scenes with known answers, and run on the 17 saved incidents that have detections, a calibration and an attacking team. There is no ground truth for real margins: the calibration's part of the error is measured against annotated frames, the rest is built from component measurements and, where there are none, assumptions. Each is marked.

## What it needs

- Detections, a calibration and team classes. Without teams, the user chooses the attacking team; opponents still need a team, or the defender role set by the user.
- Current 3D bodies, to measure body parts. Without them each person is measured where they stand, marked as such, with 0.5 m more uncertainty.
- A full camera, for the ball's height and to know what the frame shows. With a homography only, the ball is taken at the height entered.
- The ball in the frame, detected, tracked or put there by the user. Without it the boundary is only a lower limit.
- Player tracks, for how fast people move at the moment of the pass. Without them a usual speed is assumed.

## The attack

The attacking team and the direction come from the selection: suggested there, or set by the user in the Attack section. They stay two separate choices.

Everything is measured on `attack_x_m`: 0 at the attacking team's own goal line, growing towards the goal attacked. For the right goal it is the world `x`. For the left goal the pitch is turned half a turn about its centre, `(x, y, z) → (length − x, y, width − z)`. That is a rotation, not a mirror image. The rest of the calculation has no left or right case, and mirrored scenes give the same answer (tested).

The suggestion does not use player or ball movement yet. A goalkeeper of the *attacking* team near the attacked goal gives a warning.

## The second-last opponent

**Who counts.** Every player or goalkeeper of the defending team, whether or not the selection calls them "potentially relevant". Also a goalkeeper in no team in the half attacked (their kit matches neither team), and anyone the user set as a defender. A role the user set decides first. Someone in no team who is nearer the goal than the second-last gives a warning rather than being guessed.

**Which point.** The [Law](https://www.theifab.com/laws/latest/offside/) counts the head, body and feet and not the hands and arms, goalkeepers' included, with the arm starting level with the bottom of the armpit.

- Hybrid and appearance bodies share one mesh layout (18439 vertices), so the arm is a fixed set of 6300 of them. It is cut square to the upper arm at the armpit, where arm and torso first join on the body model's rest pose: 32% of the way from shoulder to elbow. `arm-boundary` works this out again from the model and compares.
- Geometric bodies: the upper-arm rod is cut at the same fraction.
- No usable mesh: the landmarks without elbows and wrists, which lie inside the body.
- No body: where they stand.

Each opponent's position is that of the eligible point nearest the attacked goal line. The part it is on is named, with the reconstruction's confidence in it. On the real incidents an arm would have led in 24 of 66 opponents with bodies looked at, by up to 0.43 m.

**Order.** Opponents are sorted by that position, and the second is the second-last. The goalkeeper is ranked like anyone else. Opponents whose positions differ by less than two sigmas of the difference are listed as *too close to be sure*.

**Off the pitch.** Someone in the defending team who stands more than 0.5 m outside the lines (beyond their position's own error) is left out and named in a warning. In two of the 17 incidents such a person changed the second-last opponent, and neither was a player: the assistant referee in f633, a seated bystander behind the goal in f1a5. Law 11 does count a defending player who has left the field without the referee's permission, as on the line, so goalkeepers, and anyone the user sets as a defender, count wherever they are; beyond the goal line they are taken to be on it.

**Opponents out of the frame.** In 4 of the 17 incidents no goalkeeper was detected; looking at the frames, the goal was out of the picture in all four. Counting only the people in view would then name the wrong player. So when no opponent in view is a goalkeeper and the middle of the goal is not in the frame, one is assumed to be behind everyone in view, and the last opponent in view becomes the second-last. The result is marked `assumed`, with a warning, and the user can set 0, 1 or 2. When the goal *is* in the frame nobody is assumed.

## The ball

Its position is the world scene's: the 3D centre at its reconstructed height at the incident frame. The Law does not say which part of the ball counts, so its edge nearest the goal line is used, as for players (centre + 0.11 m); the centre is given beside it. `ahead_of_second_last_m` is positive when the ball is nearer the goal line than the second-last opponent, in which case the ball sets the boundary.

A ball in the air must not be read off the pitch homography: in inc_4034 (a header, 1.92 m up) reading it off the ground would put it 3.9 m nearer the goal attacked than it is. That difference is reported for every airborne ball. An unknown height is said to be unknown.

## The boundary

`line = max(ball, second-last opponent)` on the attack axis: whichever is nearer the opponents' goal line, for either direction. It is a vertical plane square to the length of the pitch; `world_x_m` is where it stands in the scene. If the ball or the second-last opponent is not known, the line is the least the boundary can be (`complete` false): someone behind it is still onside, and nobody is called offside.

## The attackers' margins

`margin = attack_x(point) − line`, positive beyond the boundary, for every eligible point: head, trunk, pelvis, legs, feet, and the shoulder down to the armpit. Arms and hands are left out with the same cut as for the opponents. The most forward eligible point is the attacker's margin. Each part's own margin is kept, and how much further an arm reaches is reported without counting.

Everyone in the attacking team is measured except the passer, not only those chosen as attackers. A role set by the user decides first.

## The uncertainty

Each source of error is a set of one-sigma shifts of the people and the ball along the pitch. For each, the calculation is made again: the opponents ranked again, the larger of the two chosen again. So an error that moves everybody alike cancels, a ball far behind the second-last opponent adds nothing, and two defenders nearly level can swap. The sources add up in squares; the ± shown is 1.96 sigmas.

| Source | One sigma | From |
|---|---|---|
| Pitch calibration | the camera's covariance, moved through the ground under both people, times 1.3 | measured (below) |
| Camera model | the same covariance, for how high the points are | measured (below) |
| Where people stand | the ground position's own covariance along the pitch, or the body's distance from it when larger | measured (`ground-positions.md`) |
| Body reconstruction | 2.3, 3.6 or 5.0% of the stature for high, medium or low confidence; twice that along the view; 8 cm for the surface around a joint | hand labels across the view (`body-confidence.md`); the depth and the 8 cm are assumed |
| Ball | 1.6 px at 1080 lines, and the height's own sigma, or 0.15 m on the ground, 0.3 m set by hand, 0.5 m unknown | pixels measured (`ball-tracking.md`), heights without a reading assumed |
| Moment of the pass | 0.58 frames for a frame chosen by hand, 0.73 for the pass detector's, times the players' tracked speeds (2 m/s without tracks, 8 m/s for a ball) | the detector measured (`pass-detection.md`), a person's choice and the ball's speed assumed; the 2 m/s from 152 tracked people at 11 incidents (1.9) |

A manual calibration's covariance counts only the noise of the clicks, so the typical error of an automatic one is added to it.

**What is said.** *Offside position* when the margin is larger than the range, *onside position* when it is behind by more than the range or the attacker is in their own half, and *indeterminate* otherwise. So +8 cm ± 15 cm is indeterminate. `chance_beyond` is the chance of being beyond the line if the errors are normal and as large as modelled.

### Measured: the calibration

What matters is not how far the calibration moves a player but how far it moves two players *relative to each other*. On SoccerNet calibration frames the automatic camera was compared with the camera fitted to the frame's own annotations, for pairs of points within 40 m of a goal line and 3 m of each other along the pitch (`offside-errors calibration`, 250 frames per split, of which 172 and 176 could be used). The covariance's scale (1.3) and the typical errors (0.45 cm per metre across the pitch, 2.7 cm per metre of height) were set on val; test was only looked at.

| Apart, across the pitch | Error, test: median / 68% / 95% | Predicted | Within the model's sigma | Within its 95% range |
|---|---|---|---|---|
| 0-5 m | 2.3 / 3.0 / 10.5 cm | 2.2 cm | 69% | 93% |
| 5-15 m | 3.8 / 5.7 / 17.6 cm | 4.2 cm | 70% | 95% |
| 15-30 m | 6.8 / 10.1 / 34.0 cm | 7.9 cm | 71% | 94% |
| 30-60 m | 10.4 / 15.9 / 50.1 cm | 12.2 cm | 72% | 95% |
| per metre of height | 1.6 / 2.6 / 9.2 cm | 1.7 cm | 71% | 94% |

(Predicted: the median sigma of the covariance itself. The last two columns are after the scaling; 68% and 95% would be exact.) The annotated camera has errors of its own, so these are a little pessimistic. One test frame's automatic calibration had failed (rated poor, 8 m out for people side by side) and its covariance has no finite effect on the pitch; such a camera now makes every margin indeterminate, short of tens of metres, instead of getting the typical error. Manual calibrations were not measured.

### Compared: the bodies

The same people by different reconstructions, on the saved incidents (`offside-errors bodies`): how far their most forward eligible point is from their feet.

| Approaches | People | Differ by, median / 68% / 95% | The model's sigma | Within 1 / 2 sigma |
|---|---|---|---|---|
| appearance, geometric | 39 | 6.9 / 8.8 / 21.8 cm | 12.3 cm | 77% / 100% |
| geometric, hybrid | 11 | 8.8 / 11.3 / 23.3 cm | 13.4 cm | 55% / 100% |
| appearance, hybrid | 46 | 1.9 / 3.5 / 6.9 cm | 8.4 cm | 96% / 100% |

The model is not contradicted, but this is agreement and not accuracy: the approaches share the 2D landmarks and the calibration, and hybrid starts from the appearance body.

## On the saved incidents

The margins of the chosen attackers, or of the most forward one where none is chosen, with the best current bodies (`offside-errors incidents`):

| Incident | Bodies | Boundary | Attacker | Margin | | Largest error |
|---|---|---|---|---|---|---|
| 9af1 | hybrid | det_006 | det_010, left foot | +112 ± 47 cm | offside position | where they stand |
| c454 | hybrid | det_004 | det_009, left foot | +129 ± 61 cm | offside position | where they stand |
| edbf | hybrid | det_001 (assumed) | det_000, left foot | +326 ± 41 cm | offside position | where they stand |
| | | | det_002, left foot | +454 ± 47 cm | offside position | where they stand |
| | | | det_005, left foot | +616 ± 54 cm | offside position | calibration |
| 39bc | hybrid | det_000 | det_007, right thigh | −161 ± 47 cm | onside position | where they stand |
| 6548 | appearance | **the ball** | det_011, left foot | −327 ± 114 cm | onside position | the ball |
| fd6d | hybrid | **the ball** | det_015, head | −53 ± 270 cm | indeterminate | the ball |
| 4cb6 | hybrid | det_014 | det_018, head | −83 ± 310 cm | indeterminate | the body is far from the feet seen |
| 5e86, c9f6, 4034 | yes | an opponent | none chosen | −208 cm or further | onside position | |
| 1f78, 5e27, 8322, c8ed, daae, f1a5, f633 | none | | | | ± 139 cm or more | no body |

- With bodies, an opponent setting the boundary and feet and body agreeing, the range for the leading attackers is ± 41 to 64 cm (± 31 cm at best for anyone). A tight call, under about 40 cm, comes out indeterminate. Without bodies nothing under 1.4 m can be called.
- 9af1 and c454 are the same pass one frame apart (757 and 758), reconstructed separately: +112 and +129 cm. The players' tracked speeds predict 14 cm a frame. This is repeatability, not accuracy.
- edbf's margins stand on a goalkeeper assumed out of view, which its ± does not count.
- With a low camera (fd6d, 4 m up) a ball that sets the boundary is poorly placed: 15 cm of its height moves it 1.4 m along the pitch.

What the boundary is worked out from:

| Incident | Bodies | Second-last | From the goal line | Ball minus second-last | |
|---|---|---|---|---|---|
| fd6d | hybrid | **det_012, the goalkeeper** | 8.97 m | **+0.93 m** | a defender is behind the goalkeeper |
| 4cb6 | hybrid | det_014 | 23.70 m | −5.95 m | two more too close to be sure |
| 9af1 | hybrid | det_006 | 9.59 m | −7.19 m | |
| c454 | hybrid | det_004 | 9.70 m | −6.97 m | |
| 5e86 | hybrid | det_006 | 2.33 m | −11.40 m | |
| 39bc | hybrid | det_000 | 12.22 m | −8.74 m | |
| c9f6 | appearance | det_000 | 13.60 m | −7.96 m | |
| 6548 | appearance | det_009 | 13.53 m | **+0.55 m** | one more too close to be sure |
| 4034 | appearance | det_005 (assumed) | 11.32 m | −12.36 m | ball 1.92 m up |
| edbf | hybrid | det_001 (assumed) | 17.51 m | −6.17 m | ball 1.92 m up |
| f633, daae | none | assumed | | | measured where they stand |
| 8322, f1a5, c8ed, 5e27, 1f78 | none | identified | | | measured where they stand |

The eligible points and the chosen one were drawn over the frame for the first two opponents of the ten incidents with bodies. The arms and the armpit cut followed the reconstructed arms, and the point was on the goal side of each body drawn.

## Limits

- The result is as good as the reconstruction. A body placed 1 to 2 m from the feet seen (4cb6) is reported and widens that person's uncertainty, but is not repaired.
- The ± is a model, checked in parts and never as a whole: no footage here has known margins. The error of the body along the view is assumed.
- It does not count a wrong class, team, second-last opponent or passer, or a goalkeeper wrongly assumed out of view. Those are warnings.
- The Law takes the *first* contact of the pass. The app's frame is the one chosen, which can be the middle of a contact of several frames; the rate the margin changes at is given.
- The sources are taken as independent of each other, and the errors as linear and normal.
- A wrong class or team changes the answer. An official on the pitch detected as a player of the defending team counts as an opponent until their role is corrected.
- A defender who really has slid off the pitch is left out until the user sets them as a defender.
- One goalkeeper out of view is the usual case, not a certain one. An outfield defender out of view cannot be seen; less than half the pitch behind the second-last opponent being in the frame gives a warning when nobody is assumed out of view.
