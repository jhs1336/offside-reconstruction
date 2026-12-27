# Offside selection: who and what the offside workflow uses

**Date:** 2026-12-01
**Scope:** at the incident frame (the moment the ball is played), choose what the offside workflow uses: the attacking team and its direction, the passer, the attacking players, the potentially relevant defenders and the ball. The system suggests them; the user corrects anything. Every selected object is one object of the 3D scene, under the same key as on the frame.
**Code:**
- [`backend/vision/selection`](../../backend/vision/selection): `models.py` (scene people and ball, the selection), `suggest.py` (the system's suggestion), `compose.py` (the user's corrections on top).
- API: [`backend/api/selection.py`](../../backend/api/selection.py), [`selection_models.py`](../../backend/api/selection_models.py); corrections stored as `selection.json` beside the incident.
- UI: `apps/web/src/selection/` (the **Offside selection** view), `apps/web/src/scene/IncidentScene.tsx` and `incident-scene.ts` (the incident in 3D).
- Tests: `tests/unit/test_selection.py`, `tests/integration/test_selection_api.py`, `apps/web/src/selection/selection.test.tsx`.

**Status:** implemented and tested. The suggestion rules are choices, not measurements: there is no labelled data of who was selected in real incidents yet.

## One object, two views

The selection is made from what is already saved for the incident: the detections (shown at the measured thresholds), the incident frame's teams, its ground positions and its calibration. Nothing about the people is copied. The selection is made again each time it is asked for, so it is never stale. Only the user's corrections are stored.

- **Keys.** A person is their detection ID (`det_004`); a person the detector missed and the user added is `man_000`; the ball is `ball`. The frame overlay, the panel and the 3D scene all use these keys. Clicking a person on the frame or in 3D selects the same object.
- **Coordinates.** The calibration's pitch frame is also the 3D scene's world frame: `x` runs along the length from the left goal line, `z` across from the top touchline, and `y` is up. A person at pitch `(x, z)` stands at world `(x, 0, z)`. The ball is at `(x, height, z)`.
- **Placement.** People stand at their ground positions (their feet) when the incident frame has ground positions of these detections and this calibration. A role corrected since does not move anyone. Otherwise people stand at the bottoms of their boxes, and the panel offers to find their feet.
- **Video camera view.** The 3D scene can be seen through the calibrated camera: its position, its forward axis and the field of view `2·atan(H / 2f)`. The scene is drawn in the frame's shape, so it lines up with the video. The lens distortion and any roll are left out.
  - On the Leicester incident at frame 1647, two players were checked by eye: their feet land within 0.03 of the frame's width and height of their place in the video.
  - The pitch lines show that incident's calibration, which is poor on its own markings (see [track-start.md](track-start.md)).

## The suggestion

In this order, each step taking what the user fixed as given:

1. **Passer.** The player with a team nearest the ball, if within 2 m. Ground positions are the midpoint of the feet, and the ball is at one foot.
   - **When both teams go for it** (a header, a tackle), an opponent can be as near as can be told: within 0.5 m more, about one sigma of a ground position. The one whose team stands farther from the attacked goal is then taken, and both are reported (`attack.contested`) for the user to check. On `inc_edbf`, a header, the defender was 0.45 m from the ball and the attacker 0.53 m. Those 8 cm had made the defending team the attackers. The 0.5 m is a choice, not a measurement.
2. **Direction.** A goalkeeper within 30 m of a goal line is taken to defend that goal. Otherwise the attacked goal is the end of the half the players stand in: broadcast footage of an offside incident looks at the attacked goal.
3. **Attacking team.** The passer's team. Without a passer, the team that stands farther from the attacked goal on average, since defenders are goal-side.
4. **Defenders.** The opponents are the defending team and any goalkeeper with no team in the attacked half. They are ranked by distance from the attacked goal line. The last two are always suggested, plus any within 2 m of the second-last. When the keeper is out of view, the last *visible* opponent may really be the second-last, so both are kept.
5. **Attackers.** The attacking team's players (not the passer) in the opponents' half who are nearer the goal than the line or less than 2 m behind it. The line is the second-last opponent, or the ball when the ball is nearer the goal.

The 2 m margin allows for the ground positions' error (about 0.5 m one-sigma when the feet are hidden; see [ground-positions.md](ground-positions.md)) and for a head or torso leaning ahead of the feet. Each suggested role carries its reason, e.g. "1.9 m nearer the goal than the second-last opponent".

The line used for the suggestions is reported, but it is measured from the feet only. It is **not** the offside line, which needs the eligible body parts.

## Correcting it

Every value is either the system's (`automatic`) or the user's (`corrected`). Beside a correction, the system's own value and reason are kept. Each correction can go back to automatic, and "Reset all corrections" drops them all.

- **Attack.** Set the attacking team or the direction. The suggestion is made again with them, so the suggested defenders and attackers follow.
- **Roles.** Set any player's role to passer, attacker, defender or none, from the panel or with the keys P, A, D, N. There is one passer at a time. Referees and other people take no role; they are corrected to players in Player detection.
- **Teams.** Correct a detected person's team through the teams routes, which the selection follows.
- **Ball.** Click the ball's centre on the frame and set its height. One frame cannot tell the height; on the ground the ball's centre is 0.11 m up. The pitch point is where the ray through the click reaches that height.
- **Positions.** Click where a person's feet meet the pitch, or add a person the detector missed (with a team and role).
- **Carry-over.** A correction of a detected person keeps that detection's box. After detecting again it moves to the new detection whose box overlaps by IoU 0.5 or more, as role and team corrections do. Corrections that find no person are dropped and counted.

The API checks the user's choices only for consistency: an attacker in the defending team, or a defender in the attacking team, is warned about, not refused.

**Whom the pass was for** (2026-12-26) is suggested too, from the play after the frame, and can be corrected: [pass-receiver.md](./pass-receiver.md). It is measured, unlike the rules above.

## Next steps

- Label the selection of real incidents, to measure the suggestion: the passer radius, the margin, and the direction and team rules.
- Feed the selection into the offside-position calculation: eligible body parts, the boundary and the margin.
- Show the incident in the full 3D viewer (it still shows the mock scene) with the offside plane at the boundary.
