# A second opinion on the calibration

**Date:** 2026-12-28
**Scope:** can a second, independent calibration point out the frames where ours is wrong? Two were tried: **PnLCalib**, a published network, and **the frames around** the incident.
**Code:** the frames around: `_apart_from_saved` in [`camera_tracking/pipeline.py`](../../backend/vision/calibration/camera_tracking/pipeline.py), [`calibration/compare.py`](../../backend/vision/calibration/compare.py), `pitch_apart` in [`backend/api/selection.py`](../../backend/api/selection.py); benchmark in [`shot_lines_benchmark.py`](../../backend/vision/evaluation/shot_lines_benchmark.py).
**Status:** the frames around are asked after every automatic calibration. PnLCalib was built in, measured and **removed again**; its results are kept here. [Alternatives](#alternatives-not-tried) are listed at the end.

## Answer

**No, not reliably.** Neither is a safety net.

- **PnLCalib's disagreement says next to nothing,** because it is the less accurate of the two by far.
- **The frames around are a better check, but only a hint.** They seldom raise a false alarm, but on the held-out clips they missed nearly every wrong calibration.

## PnLCalib

[PnLCalib](https://github.com/mguti97/PnLCalib) finds landmarks and line ends with two networks of its own and solves the camera from them. Its code is GPL-2.0-or-later and its weights CC BY 4.0.

**Data.** Frames of SoccerNet GSR, every 20th of the [shot-lines](shot-lines.md) windows. The `val` and `test` frames of our other calibration experiments could not be used: they come from the SoccerNet-Calibration set that PnLCalib was trained on. *Wrong* means a consistently annotated marking more than 10 px off at 960 px wide.

**How accurate each is** (worst marking within 10 px):

| Frames we rate | `valid`: ours / PnLCalib | `test`: ours / PnLCalib |
| --- | --- | --- |
| High | 94% / 44% | 97% / 39% |
| Medium | 84% / 62% | 91% / 54% |
| Low | 81% / 39% | 73% / 53% |

**What its disagreement tells** (share of wrong calibrations flagged / share of right ones flagged):

| Flag when | `valid` (85 of 664 wrong) | `test` (87 of 626 wrong) |
| --- | --- | --- |
| Median distance over the markings > 10 px (the one built in) | 4% / 3% | 6% / 2% |
| 90th percentile > 10 px | 24% / 18% | 18% / 9% |
| Worst marking > 10 px | 80% / 52% | 59% / 40% |
| Its worst landmark > 10 px | 51% / 28% | 39% / 35% |

- **Best area under the curve: 0.69 on `valid`, 0.66 on `test`** (0.5 is chance).
- **The missing lens is not the reason.** With a camera and lens fitted to its landmarks it is still less accurate (54% of high-rated frames within 10 px), and its disagreement no better (0.50 to 0.63).
- **It finds no camera on the Veo clip** either, in any of the three frames calibrated by hand.
- **Cost:** two networks of 265 MB each, about 0.5 s a frame on an Arc 130V after loading, and up to 4 GB of memory shared with everything else.

So it was removed, code and weights. To try it again, start from its repository; the comparison needs its landmarks on the pitch and its ground homography, which has the centre spot at the origin.

## The frames around

When the camera is followed from a saved automatic calibration, the other keyframes of the shot are also fitted [with their lines](shot-lines.md) *without* it. That says where they alone put the pitch in the incident frame. When some marking in view is more than 10 px apart, the app asks the user to check the drawn lines (`pitch_apart`), as it does for a low-rated pitch. No verdict is withheld, and confirming the pitch settles it.

Frames rated high or medium by themselves, the case it is used for:

| | `valid` | `test` | Both |
| --- | --- | --- | --- |
| Frames, of which wrong | 953, 107 | 808, 63 | 1,761, 170 |
| Wrong ones flagged | 42% | 5% | 28% |
| Right ones flagged | 6% | 2% | 4% |
| Within 10 px: flagged / not flagged | 51% / 93% | 81% / 92% | 56% / 93% |

- **The two sets disagree.** On `test` nearly all misses are small (10 to 20 px) and shared: the frames around are off in the same way, for they see the same lines with the same network.
- **It is kept** because it adds a second or two to the tracking that runs anyway, and seldom asks for nothing.
- **Not asked** when the calibration rests on the frames around already, when the user has drawn on it, or for one made by hand, which has no lens and would differ near the edges.

## Alternatives, not tried

What is left to catch is small. On `test`, 63 of the 808 frames rated high or medium are more than 10 px off, but only 17 are more than 20 px off and 3 more than 30 px. A check can only point out errors larger than its own, so it has to be more accurate than the calibration it checks. So another network trained on the same broadcasts is not promising: it would probably share our blind spots or, like PnLCalib, be less accurate.

| Alternative | Why it might work | Limit | Effort |
| --- | --- | --- | --- |
| **Look at the 63 frames by eye** | In 60 of them the frames around agree with our calibration to within 10 px, so some may be errors of the annotation | Says what is wrong, and fixes nothing by itself | Small: they come from 13 clips. No code |
| **Our own network on a changed copy of the frame** (mirrored, rescaled) | If the calibration moves, it rests on little. About half a second a frame | The same network, so it can be wrong both times | Small: the frames and the scoring are there |
| **Real sizes:** players' heights, the crossbar at 2.44 m | Does not depend on the names of the lines | Shows a wrong scale or tilt, not a pitch that has slid along. Heights vary from player to player, and the crossbar is already used to fit the camera, so it would have to be left out there | Medium |
| **The shot's camera for medium-rated frames too** | Corrects frames instead of flagging them | 83% to 92% within 10 px on `valid`, but 91% to 91% on `test`. The app would have to follow the camera before the pitch is saved | Medium |

**Start with the 63 frames:** the rows of `data/reports/shot-lines-test.json` rated `high` or `medium` whose `own` is over 10. If most are errors of the annotation, there is nothing to fix. If they are ours, what they have in common says which of the others fits.

Until then, a pitch that is not flagged is not thereby shown to be right.

## Reproduce

The figures of the frames around come with the [shot-lines benchmark](shot-lines.md#reproduce): `own` and `apart_p100_px` in the rows of its report. PnLCalib's can no longer be made again; its rows are in `data/reports/second-opinion-{valid,test}.json`.
