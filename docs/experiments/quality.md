# How good the reconstruction is, and when there is not enough to go on

**Date:** 2026-12-26; the combined score, and confirming, 2026-12-27
**Scope:** a score, 0 to 100, for every stage of an incident and for its reconstruction as a whole, and a verdict on whether a meaningful answer can be given at all.
**Code:** [`backend/vision/quality`](../../backend/vision/quality) (scores and rules), [`backend/api/quality.py`](../../backend/api/quality.py) (which saved record says what), [`backend/api/confirmations.py`](../../backend/api/confirmations.py), [`doubts.py`](../../backend/vision/offside/doubts.py) (`too_coarse`, `pitch_thin`).
**API:** `GET /api/incidents/{id}/quality?about=det_003`. It makes and changes nothing. Only the `checks` are about the attacker named.

## A stage's score

- **"How often is a result like this good enough to rest on."** Where that share was measured on annotated footage, it is the score.
- **Its weakest factor decides.** An average would hide the one thing that is wrong with it.
- **Only the people the line rests on are judged:** the attackers within two metres of it (or the nearest one), the second-last opponent, those who might be, and whoever is nearer the goal. Of the attackers only where they are, not who.

Levels: good from 75, fair from 50, poor from 25, insufficient below.

| Factor | Score | From |
| --- | --- | --- |
| Pitch, by its rating | high 90, medium 77 | Measured: within 10 px, SoccerNet `val` and `test`, 4,001 frames |
| Pitch rated low, by markings recognised | under 3: 0; 3-4: 29; 5-6: 47; 7 or more: 63 | Measured, same frames |
| Pitch, from the frames around | 74 | Measured ([track-start.md](track-start.md)) |
| Pitch, by hand | 90 to 15 by how the marks agree | Assumed |
| Someone recognised | 70 at a detector score of 0.35, 97 at 0.65, 100 from 0.75 | Measured: GSR `valid`, 15,400 detections |
| Someone small | 76 at 4.5% of the picture's height, 97 at 6% | Measured: how often they are found at all |
| A team | the chance it is right, by its margin or its track's odds | Measured ([team-classification.md](team-classification.md)) |
| The ball in the picture | its track's reliability | Measured ([ball-tracking.md](ball-tracking.md)) |
| Any error in metres | 95 at 10 cm (one sigma), 80 at 25, 50 at 50, 25 at 100 | The errors are partly measured; how much is too much is a choice |
| Moment chosen by hand | 60, less where the ball is likely touched at another frame | Assumed |
| Landmarks, camera, tracks | | Assumed |

The API gives every factor's `basis`.

## The reconstruction's score

One score for each incident: **how good the reconstruction is near the offside line.** It is the same whoever is picked. Two questions are kept apart:

| Question | Answered by |
| --- | --- |
| Is this player offside? | their verdict, distance and ± |
| How good is this reconstruction? | the score |

So a clear verdict can stand beside a low score. In inc_fd6d the receiver is 9.4 m onside, ± 2.3 m, and the score is 10: the ball is poorly placed, which matters to anyone close to the line and not to them.

`score = exact x sound` ([`combine.py`](../../backend/vision/quality/combine.py)). It is neither the lowest stage nor an average.

- **Exact:** how small the attackers' ± are. Each ± already combines the pitch, places, bodies, ball and moment. Each attacker gets a score for theirs, and these are averaged, each counting by how near the line they are: `1 / (1 + (distance / 2 m)²)`, so 0.8 at a metre, 0.2 at four and 0.02 at fifteen. How fast that falls is a choice.
  - One bad reconstruction at the line lowers it but does not decide it, and `losses` names that person. Judged at the nearest attacker alone, inc_89e5 had 75: one at 0.6 m with ± 0.4 m, and one at 0.7 m with ± 1.4 m who did not count at all. Ten centimetres the other way would have made it about 35. It now has 60.
  - The scores are averaged and not the errors: one of 10 m would drown all others.
  - What all of them share, as the pitch and the defender the line is at, is in every ± and is not averaged away.
- **Sound:** the chance that nothing is simply wrong, which no ± covers. It is the product of every risk that applies:

| Risk | Chance it is right | From |
| --- | --- | --- |
| The pitch is fitted to the wrong lines | high 95, medium 94, low 3 to 83 by markings, frames around 83 | Measured: within 20 px |
| Someone is no player, or in the other team | as above, by their score, margin or odds | Measured |
| One of the last two defenders was not detected | by their size | Measured |
| A defender is out of the picture, nearer the goal | 97 with 60% of the pitch behind the line in view, 85 with 37%, 56 with 5% | Measured: GSR, 8,895 frames. At least that often |
| The ball is elsewhere, when it sets the line | its reliability | Measured |
| A pitch by hand is wrong; a body does not fit the picture | 97 to 20; 70 | Assumed |

**Only a mistake that would move the line further than the smallest ± near it counts** ([`line.py`](../../backend/vision/quality/line.py)). For each person the line is found again without them, or with them in the other team. A defender 20 m behind the line may be in either team. What the user corrected counts as right.

**What the user has before their eyes does not count:** which team attacks which goal, who the attackers are, and who the line is drawn through, unless the two kits are a close call for them. They would not go on from a wrong one. Where the system cannot tell who attacks, there is still no verdict until the user has said so.

`losses` says how much of what was lost went to each stage, and the app names the largest two.

**Scored per attacker before** (2026-12-27, for a day): how likely that attacker's verdict was to be right. A verdict is only given beyond the ±, so all 18 on the saved incidents scored 83 to 95, and the number said nothing the verdict and its ± did not.

### Confirming

The user often sees at a glance what the system can only give a chance of. It works on both: the ± where there is an error in metres to make smaller, and `sound` where it rules out that something is wrong. It never makes anything more exact than its ± says, so without bodies the score stays low whatever is confirmed.

| Confirmed | In the ± | In the score |
| --- | --- | --- |
| The pitch | its part is 15% smaller. Measured, below | 1 in 10 of the wrong ones gets past (assumed) |
| The ball, where it was found | it no longer allows for the ball track's own doubt, only for that of a ball that is seen (1.6 px at 1080 lines). The track's is measured ([ball-tracking.md](ball-tracking.md)) | certain, as when placed by hand |
| The moment ("Mine is right") | it no longer allows for the other frame. Assumed: a touch `n` frames away with chance `c` is an error of `n x sqrt(c)` frames | through the ± |
| Someone is a player, in the team they have | no error in metres; a verdict that waited for it is given | certain, as when set by hand |
| Every defender in the picture is marked | no error in metres | 1 in 10 of those missed gets past (assumed) |
| Nobody else is out of the picture | no error in metres | certain, as when set by hand |

The first three had to be in the ± before they could be taken out of it. The ball's and the moment's were not: every ball counted as clearly seen, and a likelier frame was only pointed out. That made the ± of inc_6548 7 cm wider (the ball sets the line there) and of others at most 1 cm, but for one player 4.5 m from the line (13 cm). No verdict changed.

On the saved incidents, confirming the pitch takes inc_5e86 from 63 to 75. In inc_4832 the pitch and the opponents out of view take it from 35 to 56.

**How much a pitch the user has looked at is worth.** The ± takes the camera's covariance times 1.3, which fits all automatic pitches. Of the 348 annotated frames that was measured on, the drawn lines were within 2 px (at 960 wide, about the width of a painted line) of the annotated ones in 204: what a user would call right. There 1.1 is enough (`offside-errors calibration`, group `fits`):

| Two people apart, across the pitch | Within the 95% range, at 1.1 | At 1.0 |
| --- | --- | --- |
| 0-5 m | 96% | 93% |
| 5-15 m | 97% | 95% |
| 15-30 m | 96% | 96% |
| 30-60 m | 96% | 95% |

So a look is worth little where the pitch is a small part of the ±: 0 to 4 cm for most people on the saved incidents. In inc_4832 it is ±88 to ±79 cm. Lines 3 px off already need 1.2 to 1.3, so one who confirms those gets a ± that is a little too small. It was measured on automatic pitches only, and for pitches by hand it does nothing.

**`checks`** are what the app asks beside an answer: what could change *this* attacker's verdict and is under 90% sure, or a pitch that would make the ± at least 5% smaller for someone within twice the ± of the line. For someone onside, a defender nobody saw is not asked about: they would only be further onside. On the saved incidents three have something to confirm for the attacker looked at or another.

**`raises`** are what the app offers under the score: everything that lowers it, that a look would settle and that raises it by a point or more, also where it is likely right. A pitch rated high is right 95 times in 100, so it is not asked about beside an answer, and yet it can be the largest thing left (inc_afe4). **Confirm pitch** is in the Pitch step for every pitch the eye can judge.

- **Going on from a step confirms nothing:** people press Continue without looking.
- **It lapses with what it is about:** another pitch, people found anew, another team.
- **A pitch from fewer than three lines, or from marks that nothing checks, cannot be confirmed.** Its lines can sit on the paint while the rest is far off.

### What was looked at for the ± and the score

Everything known of an incident was gone through (2026-12-27) for what one of them counts and the other should, or neither does.

| Found | Now |
| --- | --- |
| **The saved camera does not follow the pitch's own lines.** Everyone is placed through the camera. In 24 of 26 incidents the two agree within 4.4 px; in inc_daae they are 43 px apart and in inc_4832 27 px. Neither the ± nor the score knew | Beyond 6 px, how far apart they put people is in the ±, and so in the score. One of the two is wrong, and it is not known which. Confirming the lines does not make it smaller, as those are the pitch's own. inc_4832: ±80 to ±88 cm; inc_daae: up to ±4.2 m for people far from the line |
| **An automatic pitch that goes past lines or corners the user placed** lowered only the pitch's own score | 40 in `sound` (assumed), and it is asked about beside the answer. None of the saved incidents has one |
| The moment the user kept was not in the moment's own score | It is |
| Someone in the air whom no track says is | Left out: people were in the air in 0.3% of 66,100 tracked positions, by 0.4 m, which adds a centimetre or so |
| No touch of the ball was found near a frame chosen by hand | Left out: the user picked it by eye |
| The pitch's length, taken as 105 m; body parts that may be a neighbour's | Left for later, as decided. Not in the ± |
| A pitch placed with the frames around, or by hand: whether the ± is as right as for one automatic frame | Not measured |

### Is it right?

**The chance that the line is at the right person can be checked**, with SoccerNet's annotated positions (`evaluation line-chance`). It covers detection, teams and missed players together. The rates were read off `valid`; `test` was not used for them.

| Said (`test`) | Lines | Predicted | Right |
| --- | --- | --- | --- |
| 30-50% | 19 | 44% | 32% |
| 50-70% | 62 | 64% | 65% |
| 70-80% | 151 | 75% | 79% |
| 80-90% | 216 | 86% | 85% |
| 90-95% | 602 | 93% | 94% |
| 95% and more | 1,152 | 96% | 97% |
| **All** | **2,205** | **91.6%** | **92.0%** |

So the number means what it says. For *ranking* lines the weakest mistake alone does as well (right above wrong in 76% of pairs, both ways); what combining adds is a number that can be read as a chance, and multiplied with the others.

**The whole score has not been checked,** as there is no true reconstruction to check with. Its parts are measured separately and taken to be independent.

## Not enough to go on

`insufficient` is said when nobody can be given a meaningful answer:

- something the answer cannot do without is missing: people, pitch, attacking team, line, or an attacker;
- every attacker's answer is withheld, for an open question ([offside-analysis.md](offside-analysis.md)) or as too coarse.

What withholds one attacker's answer is said beside it. Two reasons are new:

- **the answer is too coarse** (`too_coarse`): it could be on either side, and the ± is a metre or more. This used to read "Too close to tell", which is wrong: the margin is not close, the measurement cannot tell. It now names the largest cause and leads to where it can be bettered;
- **next to no pitch lines were recognised** (`pitch_thin`): an automatic pitch from fewer than three markings, with no help from the frames around or the user.

A margin that is close with a small ± is `enough`: that is an answer. `limited` means that the score is under 50: only what is far from the line can be told.

**Why a metre.** On the saved incidents, answers with bodies, seen feet and a ball on the ground had a ± of 0.24 to 0.64 m. Each one over a metre had something missing: no bodies (1.4 m), out-of-date feet (3.1 m), a ball in the air (1.1 and 2.5 m).

**Why three markings.** 161 of 162 such pitches were more than 20 px off, by a median of 994 px. The earlier finding that the ± covers low-rated pitches did not include any of them, so it still holds for the rest: a low rating alone only warns.

## Checks

**Saved incidents (52).** No margin changed, and no verdict that was given before. Eight answers went from "Too close to tell" to "Not enough to tell". Of the 27 incidents with a line, 13 are `enough`, 10 `limited` and 4 `insufficient`. The scores run from 10 to 80. The lowest have no bodies (26 to 35), a ball that is poorly placed and sets the line (10 and 30), or feet from an older pitch (12).

**One good incident made worse on purpose** (copies of inc_9af1, +1.12 ± 0.47 m, `enough`; the verdict given for that attacker, 2026-12-26):

| Change | Verdict | Reason given |
| --- | --- | --- |
| No bodies | insufficient | ±1.5 m: two people measured without a body |
| No ball | insufficient | Which team attacks is a guess |
| Two pitch lines only | insufficient | Too few pitch lines |
| No camera from the pitch | insufficient | Height of the ball, and no bodies |
| Feet 1 m uncertain | insufficient | ±3.1 m: unclear where the attacker stands |
| Kits alike | insufficient | Two team calls that decide the answer |
| One defender left | limited | The range, and only one defending player in view |

## Limits

- **No score has been checked against a true offside margin.** There is none to check with.
- **The score is a rating, not a chance.** How much error is too much is a choice.
- **One who confirms without looking** gets a ± that is too small and a score that is too high, and loses a question that was worth asking.
- **The unseen-defender rate is from all of open play,** not from the moment of a pass, and knows only of defenders the camera showed within two seconds.
- **The direction of the attack** is taken as right: how often it is not was never measured.
- 27 answers from a handful of videos is a narrow base for the one-metre limit.
