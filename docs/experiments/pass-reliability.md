# Pass reliability: how often is there nothing left to correct?

**Date:** 2026-12-29
**Goal:** finding the right pass and its exact frame should not be the user's work.
**Follows:** [pass-detection.md](./pass-detection.md) (how touches and their frames are found) and [pass-receiver.md](./pass-receiver.md) (who got the ball).
**Code:**
- [`passes/eyes.py`](../../backend/vision/passes/eyes.py) (what the networks see), `cuts.py`, `near.py`, [`detection/quick.py`](../../backend/vision/detection/quick.py), [`vision/ahead.py`](../../backend/vision/ahead.py): the faster search
- [`evaluation/pcbas.py`](../../backend/vision/evaluation/pcbas.py), `pass_reliability_benchmark.py`, `touch_refit.py`: the measurements (`evaluation pass-reliability`)
- [`passes/exact.py`](../../backend/vision/passes/exact.py), `api/exact_labels.py`: exact frames marked by hand
- `apps/web/src/app/moment/use-found.ts`: what all the searches of a video found, as one list

## In short

| | Before | Now |
| --- | --- | --- |
| Labelled passes found (validation matches) | 80% (139 of 173) | 88% (153 of 173) |
| Offered with nothing labelled there | 13% | 24% |
| The likeliest pass near the stop is the one meant | 82% (42 of 51) | 82% (42 of 51) |
| It is among the three nearest | 86% | 90% |
| Ten seconds searched in | 148 to 169 s | 57 to 94 s (six searches) |
| Thirty seconds and more | 0.34 to 0.6 s a frame | 0.26 s a frame |

The exact **frame** is not scored yet: that needs the hand labels (below).

## The data

SN-PCBAS-2026: whole broadcast matches of 2023-24 with every action on the ball, who played it, and about when. Ten training and three validation matches. Research use only and not to be shared, so it and everything made from it stay under `data/`.

- **Its frames are shifted by one in some matches and not in others.** In fast pans the labelled boxes fit the people our detector sees at one shift only. It was the same in all 16 pans of each match, over both halves: 0 in games 2, 4, 5, 6, 7 and 24, 1 in the others. `pcbas.SHIFTS` holds it, and a match that was not measured is refused.
- **Its action frames are not exact.** By eye, six of 14 were 2 to 4 frames off, and a long roll of the ball under the foot can be labelled ten frames before it leaves. So ours counts as the same within 8 frames, and the exact frame is never judged by these labels.

## The test

A user stops near a pass. So each **window** is made round a labelled pass: a stop up to 1.5 s from it, at random, and the five seconds either side that **Find passes** searches there. 51 windows, 17 in each validation match. The app's own networks, settings and thresholds search them (`run`), and the result is held against every labelled action (`score`). What shows within 8 frames of a window's end is left out.

"The pass meant" is the labelled one nearest the stop. Two real passes can be about as near as each other, so a few of the wrong ones are not wrong.

## Making it faster without changing it

Each step was timed alone first. Where the time went, for each frame:

| Step | Before | Now | How |
| --- | --- | --- | --- |
| Ball detector | 149 ms | 80 to 90 ms | The input was made on the processor (108 ms). Now on the graphics card, and each frame is uploaded once, not three times |
| People | 116 ms | 51 ms | Half precision (`quick`) |
| Keypoints | 180 to 300 ms | about 40 ms | Only of people within 1.75 of their own heights of where the ball may be |
| Cuts | 43 ms | 17 ms, or as before | The colours alone rule a new shot out in most stretches (`may_begin`) |
| Clothes, camera motion, reading | in turn | beside the networks | Threads |

- **Keypoints of fewer people change no number.** Touches decided with everyone's and with only those near the ball were the same in every number: 58 of 58 on six windows, with a quarter of the keypoints.
- **Ruling out cuts by colour is exact**, not a guess: it uses only conditions `detect_boundaries` itself sets on the colours. It agreed on all 14 stretches tried, and on 300 drawn ones in the unit tests.
- **The same passes come out.** On the six windows searched both ways, all 21 passes were at the very same frame. One more came out, at 35% sure.
- The first run of each network takes seconds more than the next, and the keypoint network's for every number of people. The first search after the app starts takes that much longer (about 20 s).

## Taken out again: searching where the user stops

From 2026-12-29 to 2026-12-30 the app searched by itself round every place the user stopped at, the two seconds either side of it first, and offered the likeliest pass there over the picture, up to three frames of it side by side. The user did not want it, so the setting, the card and the search behind it are gone. **Find passes** searches when it is asked to.

What was measured of it: the first passes were there after 28 s (nine in ten within 31 s), and on twelve validation windows the pass picked in the end was the one picked from those first frames, at the very same frame, in all twelve.

Without it the search finds the same: two stretches searched both ways gave the same eight passes at the same frames, with chances up to 0.11 apart, in about the same time (57 and 60 s, 52 and 58 s before).

## What was missed, and what helped

On the training matches (60 windows, 193 labelled passes, 47 missed): no break in the ball's path 15, a break rated too low 17, a likely touch that was not made a pass 8, no ball seen 7. In 70% of all these the action spotter had seen something, over 0.5.

Three changes, chosen on the ten training matches with each scored by a model of the other nine:

| | Found | Made up | Picked right |
| --- | --- | --- | --- |
| Before | 74% | 18% | 73% |
| 1. The touch model fitted on 566 breaks, not 96, and one of its own for what the spotter sees alone | 80% | 21% | 77% |
| 2. What looks like a pass is offered, whoever was seen to get the ball | 88% | 30% | 85% |

3. The pass picked is the likeliest, each second away making it e times less likely, instead of the nearest. That is worth little by itself (83% to 85%).

- **What the spotter sees alone** used to count a quarter, going by six examples. Over 0.9 it was an action in 20 of 23.
- **A throw-in, a cross or a pass in a crowd** often has nobody who can be told to have got it. It was dropped for that.

**The validation matches were scored with it once**, decided anew from what the networks had seen. (On twelve of them the search was then run again for real: the same 69 passes at the same frames, and one more.) More passes are found there too, but the one picked did not get better: 42 of 51 before and after. Looked at one by one, of the nine others one is right by eye, one is another real pass about as near, three have the right one next in line, and four are wrong. On 51 windows each percentage is good to about 5 points.

### What did not help

- The spotter's scores over a wider stretch, or how many other breaks are near: at most 0.01 in average precision.
- Leaving out breaks that could never become likely: there were none.

## The exact frame: to be marked by hand

`evaluation pass-reliability queue` lined up 100 moments of the validation matches: 75 passes both have, 15 only ours has, 10 only the labels have. 20 come twice, to show how closely a person agrees with themselves. They are marked in the developer tools (**Labels**, **Exact frame of a pass**, **Checking**), which never say what a moment was made from. The set beside it, **Training**, is from other matches and is what the frame model is to be fitted on ([contact-frame-data.md](./contact-frame-data.md)). Then:

1. `evaluation pass-reliability frames` scores our frame against them.
2. The frame percentages, which the app shows under each frame, are corrected by them.

## Known limits

- **A second ball** fools the ball tracker: in one window it followed the one a ball boy held at the boards.
- **The start of a long touch** is sometimes taken for the pass at its end.
- Three validation matches, broadcast cameras only. Nothing here says how it does on Veo footage.
