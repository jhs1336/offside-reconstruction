# Offside analysis: the attack, the second-last opponent and the ball

**Date:** 2026-12-22
**Scope:** what the offside boundary is worked out from, at the frame the ball is played: which goal is attacked, which opponent is second-last and how near the goal line they are, and where the ball is. The boundary itself, the attackers' margins and a decision are **not** worked out yet.
**Code:**
- [`backend/vision/offside`](../../backend/vision/offside): the calculation. It takes the selection, the world scene and the bodies' meshes and returns numbers with reasons; it draws nothing and does not know the 3D viewer. `attack.py`, `body_parts.py`, `opponents.py`, `ball.py`, `inputs.py`.
- [`backend/api/offside.py`](../../backend/api/offside.py): `GET /api/incidents/{id}/offside`. `world.place` is factored out of `world.assemble`, so the scene is built without the reprojection check.
- `selection`: the user's count of opponents out of the frame (`opponents_out_of_view`).
- [`backend/vision/evaluation/arm_boundary.py`](../../backend/vision/evaluation/arm_boundary.py): the `arm-boundary` command.
- Web: `apps/web/src/offside/`, a section in the Offside selection panel.
- Tests: `tests/unit/test_offside.py`, `tests/integration/test_offside_api.py`, `selection.test.tsx`.

**Status:** implemented and tested on hand-made scenes with known answers, and run on the 17 saved incidents that have detections, a calibration and an attacking team. There is no ground truth for real positions: how many centimetres off the results are is not measured.

## What it needs

- Detections, a calibration and team classes. Without teams, the user chooses the attacking team; opponents still need a team, or the defender role set by the user.
- Current 3D bodies, to measure body parts. Without them each person is measured where they stand, marked as such, with 0.5 m more uncertainty.
- A full camera, for the ball's height and to know what the frame shows. With a homography only, the ball is taken at the height entered.
- The ball in the frame, detected, tracked or put there by the user.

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

Its position is the world scene's: the 3D centre at its reconstructed height at the incident frame. The Law does not say which part of the ball counts, so its edge nearest the goal line is used, as for players (centre + 0.11 m); the centre is given beside it. `ahead_of_second_last_m` is positive when the ball is nearer the goal line than the second-last opponent, in which case the ball will set the boundary.

A ball in the air must not be read off the pitch homography: in inc_4034 (a header, 1.92 m up) reading it off the ground would put it 3.9 m nearer the goal attacked than it is. That difference is reported for every airborne ball. An unknown height is said to be unknown.

## On the saved incidents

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
- The uncertainties combine the ground position's sigma and the body's offset along the pitch. They are not measured error rates, and leave out errors of the calibration, which move everyone together.
- A wrong class or team changes the answer. An official on the pitch detected as a player of the defending team counts as an opponent until their role is corrected.
- A defender who really has slid off the pitch is left out until the user sets them as a defender.
- One goalkeeper out of view is the usual case, not a certain one. An outfield defender out of view cannot be seen; less than half the pitch behind the second-last opponent being in the frame gives a warning when nobody is assumed out of view.
