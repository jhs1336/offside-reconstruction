# People and balls in the air

**Date:** 2026-12-29
**Scope:** players who jump and balls that are off the pitch: are they found, are they put in the right place, and is the stated error honest? This replaces two parts: the jump rule of [ground-positions.md](ground-positions.md) (Experiment 4) and the ball's one-break path of [world-objects.md](world-objects.md).
**Code:**
- [`backend/vision/ground_positions/flights.py`](../../backend/vision/ground_positions/flights.py): who is in the air, from gravity, with a probability.
- [`backend/vision/world/ball_path.py`](../../backend/vision/world/ball_path.py): the ball's path through bounces and touches, tied to the players it meets; used by `world/ball.py`.
- [`backend/api/ball_meetings.py`](../../backend/api/ball_meetings.py): which players' body parts the ball is on, in every frame around the incident.
- Benchmark: [`airborne_benchmark.py`](../../backend/vision/evaluation/airborne_benchmark.py) (`evaluation airborne build|jumps|lifted|ball`) and [`issia.py`](../../backend/vision/evaluation/issia.py).
- Tests: `tests/unit/test_flights.py`, `tests/unit/test_ball_path.py`.

## Results

**Jumps on real set pieces** (SoccerNet GSR corners, clearances and free kicks, judged by eye):

| Clips | Clear jumps | Old rule: found / wrong | New: found / wrong |
|---|---|---|---|
| train and valid, 27 clips, 2,833 s of play (chose the settings) | 32 | 19 / 7 | **26 / 4** |
| test, 12 clips, 991 s (scored once) | 4 | 2 / 1 | **3 / 0** |

Two of the four wrong ones are players falling over. In ISSIA, about 3,000 person-seconds in the two main cameras gave no false jump.

**Players lifted by a known jump** (58 real players; in brackets 73 others with a crouch, tucked legs, worse keypoints and the feet unseen a third of the time):

| Jump | Old rule found | New found | Within 2 sigma, old | New |
|---|---|---|---|---|
| 0.3 m | 28% (19%) | 60% (90%) | 74% (62%) | 88% (89%) |
| 0.4 m | 81% (55%) | 88% (96%) | 77% (70%) | 90% (86%) |
| 0.5 m | 86% (60%) | 93% (96%) | 79% (64%) | 91% (89%) |
| 0.7 m | 89% (70%) | 97% (97%) | 72% (64%) | 84% (85%) |

**The ball's height from one camera** (ISSIA, against where two opposite cameras put it; median error, old and new on the same moments):

| True height | Cameras 3 and 4 (tuned on): old | New | Other four cameras: old | New | Truth within 2 sigma, new |
|---|---|---|---|---|---|
| under 0.3 m | 0.06 m | 0.06 m | 0.07 m | 0.05 m | 99%, 100% |
| 0.3-1 m | 0.56 m | **0.06 m** | 0.41 m | **0.14 m** | 100%, 90% |
| 1-2 m | 1.22 m | **0.10 m** | 1.38 m | **0.13 m** | 100%, 91% |
| 2-3.5 m | 1.10 m | **0.16 m** | 1.47 m | **0.18 m** | 91%, 71% |
| over 3.5 m | 0.63 m | 0.51 m | 3.65 m | **0.68 m** | 83%, 83% |

- 126 moments in cameras 3 and 4, 55 in the others; above 0.3 m each row has only 6 to 11 balls.
- The old path called 80-91% of the balls really 1-2 m up "on the pitch".
- Without the players, in the other four cameras (82 moments), the new path is 0.16, 0.20, 0.61 and 0.47 m off: the players matter most at 2-3.5 m.

**At the hand-labelled contacts** (GSR, the app's own ball detections):

| Contact | Over the player | Old | New |
|---|---|---|---|
| header 021/301 | 1.76 m | 1.90 ± 0.18 | 1.75 ± 0.18 |
| header 025/207 | 2.37 m | 2.61 ± 0.09 | 2.44 ± 0.24 |
| header 029/381 | 1.68 m | 1.62 ± 0.14 | 1.91 ± 0.20 |
| raised foot 029/73 | 0.51 m | 1.79 ± 0.43 | 0.50 ± 0.12 |
| body 029/20 | 0.89 m | 0.95 | 0.98 ± 0.15 |
| thigh 021/381 | 0.40 m | on the pitch | 0.57 ± 0.19 |
| foot 021/194, 025/155 | on the pitch | on the pitch | on the pitch |

"Over the player" is where the ball's ray passes over them, not a measured height.

**On the 27 saved incidents with tracks** (copies): 22 answers did not change, 4 did, 1 has no detections. No attacker went from onside to offside or back. In inc_5e27 the ball was called on the pitch and is in fact dropping through the air: it is now 1.85 ± 0.51 m up, and the margin's range fell from ± 1.82 to ± 0.36 m.

## Jumps from gravity

One camera sees a person who leaves the ground move *away* from it: a point `h` up looks `k h` further off, `k` being the camera's distance over its height (2.5 to 6). In a jump that apparent movement accelerates at `k g`, 25 to 60 m/s². No player runs like that. So every possible take-off and landing is compared with staying on the pitch, over the same frames, by a Kalman filter:

- the **body** (hips and shoulders at the person's own usual heights) follows gravity, and the place under it goes on at constant speed;
- the **lower foot** goes up with it, which tells a jump from someone straightening up;
- the result is a **probability** for each frame. A half or more is a jump. Less is kept as doubt: the covariance of where they stand grows by `p (1 - p)` times how far off they would be.

What went wrong on real clips, and what is done about it:

| Seen | Now |
|---|---|
| Keypoints of a player partly behind another land on the one in front | Points inside the box of someone nearer the camera count for little (0.3 m) |
| Keypoints flip between two people from frame to frame | How much a point jitters is its error |
| They stay on the other person for several frames: a step up, flat, a step down | A third explanation beside pitch and flight, likely only where people overlap |
| The camera's calibration drifts, and everyone rises | A jump that 40% of the others in view share is the camera's |
| Someone is cut off by the side of the picture | Not read there |
| The camera or the track is missing at take-off | A flight may begin in a gap |

## The ball with the players it meets

The path is a chain of rolls and flights, changed by bounces and touches. The moments it may change are where its movement across the view bends, also inside stretches where it was not seen. Each chain is linear in its unknowns, so how well it explains everything has a closed form, and longer chains pay for their extra unknowns. All plausible chains are weighed; the height's error includes the others'.

- **Touches are at players.** Where the ball's pixel is on someone's head, chest, thigh or foot, it is as far away as they stand, give or take that part's reach. A touch with nobody there is very unlikely.
- **A half-volley is a bounce and a touch at once**, so a bounce at somebody's legs is no coincidence; one right behind a head, chest or thigh is.
- **Air drag** follows a football's measured curve (Goff and Carré 2009: the coefficient falls to a third above about 12 m/s). One constant put a long ball 0.4-1.3 m too high.
- **The stated error** is 1.5 times the fit's, and 10% of the height, for what the model leaves out. Both were set on cameras 3 and 4 and checked on the others.

When nobody stands within 2 m of the ball, whoever it is on in the picture is now taken to play it (up to 4 m): with a low camera, 30 cm of the ball's height is two metres of its place (inc_f1a5).

## Data

- **ISSIA soccer** (D'Orazio et al. 2009): two minutes, six fixed cameras 21 m up, opposite pairs, players and ball labelled. For **non-commercial research only**. The ball's 3D places and the cameras are SoccerNet-v3D's (Gutiérrez-Pérez and Agudo 2025, GPL-2.0). Local, never in git. Three things had to be put right: the people's boxes of cameras 2 and 6 are mirrored, those of 1, 2, 5 and 6 are two frames late, and heights crossed from two cameras on the *same* side are wrong by up to a metre (left out).
- **Jump labels**: `data/labels/airborne/gsr.json`, 277 moments, judged by Claude from strips locked to the pitch, without knowing which rule proposed them. Strips that follow the player's box hide small jumps and were not good enough. Candidates came from both rules, the new one at a loose setting, and everyone at the ball when it is played at head height. 39 could not be told.

## Limits

- **Few real jumps in the held-out clips** (4). The train and valid figures chose the settings.
- **Jumps under 0.3 m** are mostly missed (9% at 0.2 m), which does little harm: 0.1 m of error.
- **Still wrong with a small error:** about 3% of big jumps, where the person is hardly seen.
- **ISSIA's ball pixels are hand labels**, better than a detector's. Its sizes were drawn with the detector's measured error. Balls held in the hands (two throw-ins) are left out: the model has no such state.
- **High balls** (over 3.5 m) are read 0.5-0.7 m off, with 6 balls in each set.
- **Time:** placing everyone along the tracks takes a median 5.7 s for an incident (3.6 s before), and reading the ball about 1 s, 3 s at most, the first time; setting its height by hand reads nothing again.
- Not done: saying "possibly in the air" in the app and setting it by hand; retraining the ball detector near players' bodies.
