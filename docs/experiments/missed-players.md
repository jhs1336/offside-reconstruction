# Missed players

**Date:** 2026-12-27
**Question:** how often is a player missing from the incident frame, how often does that move the offside line, and what brings them back?

**Code:** [`detection/closer.py`](../../backend/vision/detection/closer.py) (the closer look), [`tracking/missing.py`](../../backend/vision/tracking/missing.py) (who should be there by the tracks), [`backend/api/missing.py`](../../backend/api/missing.py) (where they stand, their team, the routes' answers), [`offside/doubts.py`](../../backend/vision/offside/doubts.py) (`missing_person`), [`missed_people_benchmark.py`](../../backend/vision/evaluation/missed_people_benchmark.py).

## Summary

- Before, **24% of frames on `valid` and 31% on `test` missed at least one player**, and in 8% and 6% that moved the line. Players in clear view are nearly always found; the misses are people behind someone else, at the picture's edge, or small.
- The app now **suggests who is missing**, from the tracks and from a closer look at the frame. With the suggestions added, 14% of frames on `valid` and 18% on `test` miss someone, and the line moves in 7% and 4%. 83% and 71% of the suggestions are right.
- Many of the missed had been **found and then merged** into whoever they stand behind, as one person found twice. Where the tracks show two people there and the detector was sure, they now [come back by themselves](#4-merged-into-whoever-is-in-front): 34 of 36 were right, and nobody was shown twice more often. Of the user's 55 saved incidents it changes one, the one that led to this.
- **Nobody else is added without the user**, so nobody is shown twice because of it. An offside position waits while someone suggested could change it.
- Part of what is left is not a miss but the annotation: see [What is left](#what-is-left).

## Measuring it

SoccerNet GSR, every frame annotated. Choices were made on the 15 `valid` clips the detector was not trained on, and `test` was kept for the end ([Results](#results)).

- **Missed:** a player or goalkeeper whom no person shown can be paired with, one to one, whatever their role. The overlap asked for is 0.3: at 0.5 many who were found count as missed because a box is loose.
- **The line moves:** the second-last opponent in view, by the annotated pitch positions, is more than 0.5 m elsewhere without the people missed.
- An incident frame is tracked over 100 frames either side, with the app's tracker and second pass.

Before any change, on 1,065 frames of `valid`: 24.2% missed someone, and in 6.9% that moved the line. Of players in clear view 0.4% were missed, of those at least half covered 21.5%, at the picture's edge 16.5%, under 5% of its height 14.9%.

Where the 373 missed players could be seen:

| | Missed |
| --- | --- |
| Found in frames both before and after | 210 |
| Found in this frame, below the score people are shown from | 91 |
| Found on one side only | 63 |
| Never | 9 |

**Part of this is the annotation.** GSR's boxes are interpolated, and at the picture's edge or in fast pans some have nobody in them, or lie beside a player who was found. All the misses that move the line in 360 `valid` frames were looked at by eye: see [What is left](#what-is-left).

## 1. A closer look at the frame

The network gets the whole frame at 960×544, half of a 1080p picture. `closer.py` shows it four overlapping parts, two thirds of the frame's sides each, so everyone is 1.5 times as large, and gives whoever is new.

| `valid`, 360 frames | Frames missing someone | Shown, but nobody (players) | Frames with someone twice |
| --- | --- | --- | --- |
| The frame once | 24.2% | 26 | 1.1% |
| **+ four parts (1.5×), score 0.4, paired one to one** | **17.8%** | 34 | 1.4% |
| + the same, added unless they overlap by 0.3 | 23.1% | 31 | 1.1% |
| + nine parts (2×), score 0.4, one to one | 17.5% | 73 | 3.3% |
| + the whole frame at twice the size, one to one | 22.2% | 30 | 1.4% |
| The whole frame at twice the size, alone | 80.3% | 25 | 0.0% |

- **Pairing one to one is what makes it work.** The people missed overlap those who were found, so a limit on the overlap throws them away as duplicates. Two people found where one is shown are two people.
- The network does not work at twice the input size: it was trained at one size.
- The gain is in all three matches (22.5% to 15.8%, 23.3% to 15.0%, 26.7% to 22.5%), and the same at 720p (20.6% to 15.0%, the frames made smaller first).
- Of the 51 real people it added, 50 have the right role.
- **They are suggested, not added.** Added by themselves they would have doubled the frames of `test` with someone shown twice, from 2.0% to 4.1%, which `valid` barely showed (1.1% to 1.7%). And on 42 frames of the saved incidents 19 of the 20 it found were not someone the app should have had: parked cars, stewards, spectators and a double (the other was a goalkeeper). Only players standing on the pitch are suggested, which leaves three questions, one of them from the tracks, in the 33 saved incidents that have a pitch.
- It costs four more passes, about half a second on the Arc 130V, so only the incident frame gets it. Tracking looks at each frame once.

## 2. Who should be there, by the tracks

`find_missing` works out who is expected in the frame, pairs them one to one with the people shown, and suggests whoever is left over. It does not go by which track took which detection: when one box covers two players either track may have it, and what counts is that two are expected and one is shown. Taking every gap in a track for someone missing, 38% of the suggestions were right; this way 74% of those with a gap are.

Alone, on 1,065 frames of `valid`: 165 suggestions, 128 right, and frames missing someone from 24.2% to 16.2%.

| Frames between being seen before and after | Right |
| --- | --- |
| None: seen in this frame, but faintly | 24 of 24 |
| 2 to 3 | 16 of 16 |
| 4 to 8 | 34 of 40 |
| 9 to 15 | 22 of 32 |
| 16 to 30 | 21 of 31 |
| 31 to 59 | 11 of 22 |

Many of the "wrong" ones are a real player whose box was guessed too far off to count.

- **In the open** nearly everyone is found (99.6%), so someone expected there is believed only over a gap of 0.4 s or less.
- **Someone whose track only ends, or only begins,** at the frame is not suggested: few of them were there.
- **The camera** is followed by how far the other tracks bend from a straight line over the same gap (78% right with it, 74% without).

### Which of the two

When one box covers two players, the count is right but the name is less so: the person suggested was the one missing in 74% of cases, and their team right in 82%. Comparing the boxes, the looks (re-identification embeddings) and the feet of the shown person with both tracks did no better. So:

- when the two are **opponents, the app does not say the team**: the user picks it as they add them;
- when the shown person's feet are where the one suggested should be, the **other** one is suggested. This changes little on average (75% to 79% where the two stand apart), but adding someone on the very spot of somebody shown is never right;
- when two players overlap, the keypoints give both the feet of whoever is in front. Feet further than 0.2 of their height from the bottom of their own box are not used; the box is, with its larger error.

The last two came from a saved incident where the user had already added the hidden player by hand. The suggestion now lands 0.5 m from where they were put.

## 3. Painting people out and looking again

[BBoxMaskPose v2](https://arxiv.org/abs/2601.15200) blacks out whoever was found, by their mask, and runs its detector again. Its idea was tried with this project's own networks, on 180 frames of `valid`:

| | Frames missing someone | Shown, but nobody (players) |
| --- | --- | --- |
| The frame once | 25.6% | 16 |
| + the closer look | 19.4% | 18 |
| + painted out in black, score 0.4 | 23.3% | 71 |
| + painted out in grass, score 0.4 | 22.8% | 91 |
| + the closer look, then painted out in grass | 18.9% | 92 |

It finds next to nobody the closer look does not, and what is left at the masks' edges is taken for people.

**BBoxMaskPose itself was not run.** Its detector (RTMDet-L, 946 MB) is trained to ignore the holes, so it would do better than this. It needs `mmcv` and `mmdet` built for CUDA 12.1, and on the same goalmouth crowds it would have a handful of players left to find. Its masks and its pose network, for telling whose limb is whose, are a separate question this does not answer.

## 4. Merged into whoever is in front

**What led to it.** In a saved incident (Leicester v Arsenal) the search for passes named the right receiver, and Players did not have him. The detector *had* found him in that frame, with a score of 0.38 (people are shown from 0.31). His box overlaps that of the opponent in front of him by 0.72, and boxes that overlap by 0.6 are merged as one person found twice (`detection/duplicates.py`). The closer look merged him in the same way. The search had not seen him in that frame either: it borrows a box from up to two frames away, where the two were further apart.

The merge cannot simply go. A real second player and a double look the same to it:

| Bringing back merged boxes | `valid`, 1,065 frames | `test`, 294 frames |
| --- | --- | --- |
| All with a score people are shown from | 52 of 121 right, **57 more shown twice** | 36 of 88, **43 more** |
| Those the tracks have a person for (`find_merged`) | 71 of 85, 9 more | 36 of 38, 1 more |
| ... with such a score, out of sight for 0.4 s at most | **23 of 24, none** | **11 of 12, none** |

"Right": one more annotated player has a box of their own. The two that were not were looked at by eye, and both are a real second player with the annotated box beside them.

So the merged boxes are kept (`FrameDetections.merged`), and once the people are followed (`api/put_back.py`):

- the last row **comes back by itself**, unless the user said that everyone has a label, or that nobody is there, or put someone there. It is a detection like any other, and is removed like any other;
- the second row is **suggested**, now with an outline, so that they get a body when added;
- the rest stays merged.

A higher limit would not do: 0.7 would still have merged this player, and left twice as many doubles ([player-detection.md](player-detection.md), Experiment 3).

### Whose is whose

With two boxes for two tracks, which is which can mostly be told, by how much better they fit one way round than the other (`Merged.margin`, the difference in overlap):

| Margin | Both on the right track (`valid` and `test`) |
| --- | --- |
| Under 0.2 | 17 of 34 |
| 0.2 to 0.3 | 8 of 9 |
| 0.3 and more | 34 of 39 |

From 0.3 the tracks' own sighting in the frame is put right, so that the team, the place and the pass that rest on it are the right player's. Below that the tracks say nothing about them.

**Their team** is only certain when their own shirt and a sure track agree, or the user says so. Taken from their box like anyone's, it was the wrong one and *sure* for 15 of 46 (their box is mostly the other one's shirt). From their own mask alone it is told for 7 of 46, and is wrong and sure for none. The others are asked about when an answer hangs on them.

### What is seen of them

- **Mask.** What is seen of someone behind overlaps their whole box by less than the 0.5 asked for elsewhere (0.38 here). A mask nobody else has, inside their box and starting at their head, is theirs (`attach_visible`). In 39 of 46 cases there was none. A single mask is often drawn over both players, so it stays with the one in front.
- **Joints, place and body.** The pose network finds the head and shoulders of whoever is behind and can give them the legs of whoever is in front, and with those the other's feet and place. What is done about that is in [hidden-players.md](hidden-players.md).

## In the app

- **Confirm** in Players lists who seems to be missing, in a dashed box on the footage: **Add them** (or one button for each team), **Nobody is there**, **Look closer**. Nobody is added without the user.
- **Finding everyone** in the incident frame includes the closer look. Whoever it found is kept apart from the detections (`FrameDetections.closer`), so that they shape neither the teams' colours nor anything else, until the user adds them. Then they are a detection like any other, with an outline and a body.
- Once the people are followed, players merged into whoever is in front of them come back ([above](#4-merged-into-whoever-is-in-front)), and those only the frames around show are suggested too. Those with no box in the frame have a place, and no body.
- Someone the user had added from such a suggestion is replaced by their detection when it turns out to have one, with the team, the part and the name they were given.
- An **offside position is withheld** while someone suggested would, as a defender, move the line far enough to change it (`missing_person`). An onside one is not: another defender only moves the line nearer the goal. The same two buttons are beside the answer. Until then the reconstruction's score counts how likely they are there.
- Whoever stands more than a metre outside the lines is not suggested. A coach is followed as well as a player: two saved incidents had one.
- Saying that everyone has a label ends the suggestions.

Incidents from before this need **Find everyone again** for the closer look, and for whoever was merged. The suggestions need nothing but their tracks.

Found on the way: clicking on someone the detector had seen only faintly did not add them when it had already taken them for a player. It does now.

## Results

With the app's own detector, every 30th frame of the held-out `valid` clips (360) and every 60th of `test` (294):

| | `valid` | `test` |
| --- | --- | --- |
| Frames missing someone, before | 24.2% | 31.3% |
| ... with the suggestions from the tracks | 16.1% | 19.7% |
| ... **and from the closer look** | **14.2%** | **18.0%** |
| The line moves, before | 8.3% | 6.1% |
| ... with both | 7.2% | 4.1% |
| Suggestions that are right | 58 of 70 | 67 of 95 |
| ... from the closer look | 31 of 36 | 29 of 47 |
| Frames with a wrong suggestion | 2.8% | 9.2% |
| Frames with someone shown twice, before and after | 1.1% | 2.0% |

`test` was scored twice. The first time the closer look added people by itself; the doubles seen there, and the cars on the saved incidents, are why it only suggests them. No threshold was changed for it.

## What is left

All 34 misses that move the line in the 360 `valid` frames before the changes were looked at by eye, and the 28 left when the closer look added people by itself:

| | Before | After |
| --- | --- | --- |
| Really hidden or missed | 11 to 15 | 5 to 9 |
| Found, with the annotated box beside them | 9 | 9 |
| Nobody in the annotated box | 5 | 5 |
| A boot or a sliver at the picture's edge | 5 | 5 |

(The ranges are four in crowds that could not be told.) So the numbers above overstate what is left near the edge, and the six that no longer move the line were all real players. Most of those still missed are in one goalmouth, behind two or three others. The user has to add them.

## Commands

```powershell
# The closer look and the suggestions, as the app has them (a GPU, about 0.9 s a frame the first time)
uv run --no-sync python -m backend.vision.evaluation missed-people --split valid --every 30 --closer
# The suggestions alone, from the tracking cache
uv run --no-sync python -m backend.vision.evaluation missed-people --split valid
```
