# Players hidden behind another

**Date:** 2026-12-28
**Question:** a player who is mostly behind somebody else is now found ([missed-players.md](missed-players.md#4-merged-into-whoever-is-in-front)). Where do they stand, and what does their body look like?

**Code:** [`detection/behind.py`](../../backend/vision/detection/behind.py) (whose joints they are), [`api/ground_positions.py`](../../backend/api/ground_positions.py) (their place along their track), [`api/clear_frames.py`](../../backend/api/clear_frames.py) (frames in which they are in the clear), [`hybrid/hidden.py`](../../backend/vision/reconstruction/hybrid/hidden.py) (their body), [`hidden_bodies_benchmark.py`](../../backend/vision/evaluation/hidden_bodies_benchmark.py).

## Summary

- **What led to it:** a receiver behind an opponent was rebuilt far too big. His size was that of an average player (1.81 m is expected of anyone; he is about 1.65 m), his legs hung straight, and he stood on the opponent's feet, about 1.5 m too near the camera.
- **What is done**, only for people put back from behind someone: joints that are the other's are left out, in the frame and along their track; their height and build come from frames in which they are in the clear; hidden parts have to be where they can be out of sight.
- **26 players hidden on purpose:** the joints are 0.17 m off instead of 0.49 m, where they stand 0.16 m instead of 0.27 m, the most forward point 0.11 m instead of 0.23 m, and the worst case 0.64 m instead of 1.69 m.
- **Hidden legs stay a guess:** 0.21 m off about the hips, as before.
- **Cost:** about 40 s for each such player the first time, under a second after that. Nothing for anybody else.

## Whose joints they are

The pose network is given a box and finds one person in it. For whoever is behind, it may put a leg on the one in front. The feet of 6,205 overlapping pairs in the saved incidents, by how far apart the two people's same joints are (in heights of the one behind):

| Covered by the other | Within 0.04 | 0.04 to 0.08 | 0.08 to 0.15 | More |
| --- | --- | --- | --- | --- |
| 30 to 50% | 2% | 1% | 0% | 97% |
| 50 to 70% | 11% | 0% | 4% | 85% |
| 70 to 85% | 57% | 0% | 2% | 41% |
| 85% and more | 100% | 0% | 0% | 0% |

They are either the same or clearly not, so the limit is 0.05. When part of a leg is the other's, all of it is; along the track, one borrowed foot leaves out both, as the one left says too little.

At first, joints on the other's *mask* were dropped too. That threw away what was the player's own: a boot seen between the other's legs, and hips guessed where they are hidden.

## Where they stand

The feet along a track give a path. With the other's feet on it, both of his own seemed to be 0.2 to 0.4 m in the air for half a second. Without them his path is drawn across the frames in which he is hidden, as for anyone whose feet are not seen.

**How good that is:** clear players of 30 saved incidents, pretended hidden for a while (median and 90th percentile, m):

| Frames hidden before and after | Path drawn across | By their shoulders, at the height they carry them | Both |
| --- | --- | --- | --- |
| 5 and 4 | **0.17** / 0.43 | 0.26 / 0.65 | 0.20 / 0.47 |
| 9 and 9 | **0.21** / 0.52 | 0.29 / 0.69 | 0.22 / 0.50 |
| 15 and 15 | 0.38 / 0.90 | 0.30 / 0.78 | **0.28** / 0.62 |

The shoulders only help beyond about a second, so they are not used.

## Their body

A player in full view is hidden: the cut-out of another one is pasted in front of them, over 21 to 76% of their body. The reference is their body from the untouched frame, so this measures what being hidden costs, not how good a body is. Their place is moved at random by as much as one drawn across a gap is off. 26 players of 5 videos (17 of them of one clip), median and 90th percentile (m):

| | Height | Drawn height | Stands | Most forward point | Legs, about the hips | All joints |
| --- | --- | --- | --- | --- | --- | --- |
| As anyone | 0.05 (0.10) | 0.06 (0.12) | 0.27 (1.25) | 0.23 (0.48) | 0.21 (0.49) | 0.49 (1.02) |
| Without the other's joints | 0.05 (0.08) | 0.05 (0.09) | 0.17 (0.27) | 0.11 (0.25) | 0.21 (0.48) | 0.18 (0.54) |
| **And their own height and build** | **0.03** (0.04) | **0.03** (0.11) | **0.16** (0.25) | **0.11** (0.27) | 0.21 (0.47) | **0.17** (0.46) |

16 are better than before by more than 0.05 m, 9 alike, 1 worse (0.12 to 0.17 m). Most of the gain is from leaving out the other's joints.

**Tried and not kept** (8 to 11 of the same players):

- **Legs from the clear frames,** as starts for the fit, the best or an average of them kept. It looks like running, and was further from the truth: 0.22 m against 0.16 m. Another moment's stride may as well be the opposite one.
- **Starting at their own size** instead of where they stand: their place then no longer pulled on them, and the most forward point was 0.20 to 0.27 m off.
- **Letting go of a place that seems wrong,** as the fit does for anyone: one player slid 1.9 m along the camera's ray. Theirs keeps pulling (`hidden_position_scale`).

## In the app

- It happens by itself in **Rebuild in 3D**, for whoever was put back from behind another player, with or without frames either side. Those frames are not used for them, as they are hidden in them too.
- The frames in the clear are up to four of their track, the nearest to the incident, with both feet seen and nobody in front. Without tracks or the video, the frame itself has to do.
- Incidents from before this need **Find everyone again**, which also works out their place again, and then **Rebuild in 3D**. The app says so when a body was made without it.
- The place matters more than the looks: in the incident this came from, the receiver's distance to the line went from 0.79 m to 0.31 m (± 0.50 m). Both are too close to call.

## Not done

- Players who are found but have the other's legs all the same: 1 of 289 others in the saved incidents was like that.
- The other two methods (SAM 3D Body alone, and the skeleton) get the better joints and place, but not the height and build.

## Commands

```powershell
# Needs saved incidents with tracks and their videos; about 25 s a player on the Arc 130V
uv run --no-sync python -m backend.vision.evaluation hidden-bodies --each 1 --most 30
```
