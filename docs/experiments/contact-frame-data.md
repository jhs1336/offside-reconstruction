# Data for the exact contact frame

**Date:** 2026-12-30
**Goal:** more often the very frame a pass is played in, less often the one before or after it.
**Follows:** [pass-detection.md](./pass-detection.md) (how the frame is picked) and [pass-reliability.md](./pass-reliability.md) (how often the right pass is found).
**Code:** [`evaluation/contact_marks.py`](../../backend/vision/evaluation/contact_marks.py) and `soccertrack.py` (`evaluation contact-marks`), [`passes/exact.py`](../../backend/vision/passes/exact.py)

## In short

- **No public football set was found that has both the video and the exact frame.** The labels of those that come nearest are two to five frames off.
- They do say where the passes are. So passes of **training matches** are lined up from two of them, and a person marks the frame.
- **300 are lined up and 100 marks are enough** for the model there is now. They come in random order, and any first part is spread evenly.

## What the data sets are worth

Each label against the real contact, or, where it says so, against the frame our ball path gives:

| Set | Checked on | Exact | Within one | Within two | Within three |
| --- | --- | --- | --- | --- | --- |
| SoccerTrack v2 | 47 passes of 5 matches, by eye | 26% | 45% | 70% | 87% |
| SN-PCBAS-2026 | 267 passes of 13 matches, against our ball path | 22% | 52% | 72% | 82% |
| SN-BAS-2025 | 21 passes of one match, against our ball path | | 0% | | |

- **SoccerTrack v2** (CC BY 4.0) labels are two frames early as a rule, by a different amount each time, so moving them all does not make them exact. By eye from small pictures: one pass can be read a frame wrong.
- **SN-PCBAS-2026** is off by another amount in each match, from one frame early to four late. Taking that out gives 61% within one frame.
- **SN-BAS-2025** is about five frames late. The ball-action spotter was trained on labels like these, which may be why its peaks come late.
- Others looked at: [TeamTrack kicks](https://github.com/HangyoCho/CSE610) (439 by hand, one match from a drone, the frame *after* the ball leaves, no licence), [E2E-Spot's tennis](https://arxiv.org/abs/2207.10213) (exact, another sport), [MultiSports](https://arxiv.org/abs/2105.07404) (foot leaving and touching the ground, not the ball).

## The set to mark

| | Broadcast | Fixed camera |
| --- | --- | --- |
| From | SN-PCBAS-2026, ten training matches | SoccerTrack v2, six training matches: 22 stretches of 80 s |
| Passes labelled there | 200 | 386 |
| Found by our search too | 173 | 161 |
| Lined up | 150 | 150 |

- **Only passes the search finds too.** The frame model picks among the frames round a pass that was found, so a mark on any other could not be used.
- **None comes twice**, unlike in the set to check with. Neither set's matches are in the other.
- **The order** is drawn at random, two by two: one of each camera, either first, and the matches in turn. The first 100 are 50 and 50.

**Our ball detector does badly on the fixed camera.** 161 of the 386 passes labelled there were found (42%), from 49 of 77 in the best match to 4 of 62 in the worst. In the broadcasts it was 178 of 200 (five of them without a sure place for the ball). The two are not quite alike: the fixed camera was searched by the ball alone, round each label, without the players or the spotter, and less sure touches were taken. But in the clip looked at closely the ball was hardly seen at any enlargement: a yellowish ball on grass, about five pixels across. For footage like this, finding the ball comes before finding the frame.

## Are 100 enough?

**To fit the model there is: yes.** It has seven weights. On the 174 real windows of the training matches, contact frames were drawn as if a known model were true, the model was fitted on some of them, and its picks were held against the best possible ones, on windows left out (40 draws each):

| Marks | Fewer exact frames than the best possible |
| --- | --- |
| 15 | 1.6 to 3.4 points |
| 31 (what it was fitted on) | 1.2 to 1.5 |
| 50 | 1.0 to 1.8 |
| 100 | 0.4 to 0.9 |
| 300 | 0.2 to 0.3 |

This says how many marks the seven weights need. It cannot say how good they can get: that is what the marks will show.

**To say how good it is: roughly.** With 100 marks, a share of 65% is known to about 9 points either way, and with 200 to 7. The marks serve for this as well: each match is scored by a model fitted on the others.

**For a model that looks at the pictures themselves: no.** That would take all 300 and more.

## Steps

```
uv run --no-sync python -m backend.vision.evaluation contact-marks fetch
uv run --no-sync python -m backend.vision.evaluation contact-marks find
uv run --no-sync python -m backend.vision.evaluation contact-marks queue
```

`fetch` needs the terms of [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) accepted and `hf auth login`. It copies the stretches out of the videos (2.4 GB of 85). A set with answers is never replaced.

Marking is in the developer tools: **Labels**, **Exact frame of a pass**, **Training**. **Checking** is the set the result is scored on, which nothing is fitted on.

**Not done yet:** fitting the frame model on the marks.
