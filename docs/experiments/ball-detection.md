# Ball detection: a general detector, the soccer detector, or a ball-only network

**Date:** 2026-12-02
**Scope:** find the ball in a broadcast frame. Each detection gives the ball's centre, its apparent size (box width and height), the detector's confidence and the frame's timestamp (frame index, PTS, seconds). Several candidates per frame are returned, most confident first; the tracker ([ball-tracking.md](ball-tracking.md)) chooses among them.
**Code:**
- [`backend/vision/ball`](../../backend/vision/ball):
  - `heatmap.py`: the ball-only network (`BallNet`) and `HeatmapBallDetector`, the app's ball detector;
  - `train.py`: its training (`python -m backend.vision.ball.train`);
  - `detector.py`: the `BallDetector` interface, and `RFDetrBallDetector` (an RF-DETR network's ball class, optionally on tiles);
  - `metrics.py`: matching by centre distance, AP, top-1 scores and misses by condition;
  - `models.py`: `BallDetection` and the track's models.
- [`backend/vision/evaluation/ball_benchmark.py`](../../backend/vision/evaluation/ball_benchmark.py): the `evaluation ball` command.
- Weights: `models/ball/ball-heatmap.pt` (the 3-frame network; git-ignored), its record `ball-heatmap.json`.

**Status:** implemented; the ball-only network is the app's ball detector. Since 2026-12-28 the tiled role detector looks as well in the 25 frames around the incident ([both together](#both-together-near-the-incident-2026-12-28)).

- **A separate ball detector is used.** The ball-only network with the frames before and after reaches AP 74.7 on three unseen GSR matches (`test`, scored once), against 65.6 for the role detector's ball class, 71.4 for the role detector on tiles and 41.2 for COCO RF-DETR. Its top-1 F1 (76.2) ties the tiled role detector's (75.9) at under a third of the time per frame (0.22 s against 0.77 s on an Arc 130V, reading the frames included).
- **The neighbouring frames help with fast balls.** The same network on one frame finds 27% of fast balls on `test`, with three frames 38% (`valid`: 24% and 45%); AP 68.2 against 74.7.
- **Still hard:** balls at a player's feet (54% found), small distant balls (47%) and fast ones (38%). The tiled role detector finds more small balls (64%) and balls at players (64%); combining the two was tried later ([below](#both-together-near-the-incident-2026-12-28)).

## The problem

The ball is 10–20 px across in a 1080p broadcast frame (GSR: median box 14 px). It is blurred into a streak when kicked, hidden by a player's legs, white against white lines, and its size changes with distance. A detector made for objects in general sees a 1080p frame at about 576–960 px wide, where the ball is 5–10 px.

## Candidates

1. **A general object detector:** RF-DETR Medium with its COCO weights ("sports ball"), the project's people detector before fine-tuning.
2. **A soccer detector:** the project's fine-tuned role detector (`rf-detr-roles-v2.pth`, [player-detection.md](player-detection.md)), whose fifth class is the ball. Every query's ball score is read (not only queries whose best class is the ball, since a ball at a player's feet often scores higher as "player").
3. **Either, on tiles** (as SAHI): the whole frame plus 2×2 overlapping tiles (15% overlap), each run at the network's input size, so the ball is seen near its full resolution. Candidates are pooled and merged by centre distance.
4. **A small custom detector**, trained for the ball alone (below), on one frame or with the frames before and after.

Third-party ball detectors were not evaluated. The widely used broadcast-football ball models are YOLOv8 weights that need the `ultralytics` package (AGPL-3.0), a new dependency with a licence the project does not otherwise carry.

## The ball-only network

`BallNet` (`heatmap.py`):

- **Backbone:** ResNet-18 with ImageNet weights, up to its third stage (stride 16).
- **Neck:** a small feature pyramid back to stride 4 (a 1080p frame gives a 480×272 grid).
- **Heads** (CenterNet): a heatmap of ball centres, each centre's offset within its cell, and the ball's log width and height.
- **Three frames.** The frames before and after are stacked with the current one as 9 input channels. The first convolution starts with the ImageNet weights on the middle frame and zero on the others, so training starts from a single-frame network and learns what the neighbours add. A moving ball changes place between the frames while a line, the penalty spot or a sock does not move with it.
- **Full resolution.** The network is fully convolutional and runs on the whole 1920×1080 frame (padded to a multiple of 32).
- **Output:** local maxima (3×3) of the heatmap scoring at least 0.05, at most 20, as centre, width, height and score.

**Training** (`train.py`):

- **Data:** GSR `train` (3 matches) and the `valid` clips the role detector also trained on (3 matches). The role detector's 15 held-out `valid` clips are held out here too, so both are compared on clips neither trained on.
- **Examples:** a random frame of a random clip, with its neighbours, cut to a 512×512 square at a random scale (0.75–1.33×), around the ball in 80% of examples and anywhere in the rest. Random mirroring and colour jitter, the same in all three frames.
- **Targets:** a Gaussian at the ball's centre (σ one cell, more for a large ball), plus offset and size there. Loss: CenterNet's focal loss, L1 on the offset, 0.1 × L1 on the log size.
- **Schedule:** 8,000 updates of 8 examples, AdamW 5e-4 with warm-up and cosine decay, bf16 on the Arc 130V (0.43 s per update, about an hour).
- **Choosing:** fixed before training: every 1,000 updates the network is scored on the held-out clips (one frame a second); the best AP is kept, and its best-F1 top-1 threshold is the display threshold. Both runs kept their last update.

| update | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 | 6,000 | 7,000 | 8,000 |
|---|---|---|---|---|---|---|---|---|
| 3 frames, AP | 69.3 | 72.0 | 77.1 | 75.1 | 79.0 | 80.4 | 79.6 | **80.7** |
| 1 frame, AP | 70.1 | 72.0 | 72.4 | 73.2 | 72.8 | 75.2 | 75.7 | **75.7** |

**Running it on the Arc 130V.** The first runs died after a few hundred updates with `UR_RESULT_ERROR_OUT_OF_RESOURCES`, then `DEVICE_LOST`, at about 1 GB of GPU memory. The loss selected the examples that had a ball, so its tensors changed shape from batch to batch. With every shape fixed (a mask instead of a selection), 700 synthetic updates ran with flat memory. Running other heavy work at the same time (tests, type checks) still made it fail now and then, so training saves its state every 250 updates and `--resume` continues with the same examples in the same order.

## Method

- **Frames:** one a second of each clip. The held-out `valid` clips (15 clips, 450 frames, 422 balls) for comparing and choosing thresholds; `test` (49 clips from 3 other matches, 1,470 frames, 1,356 balls) scored once, with every threshold taken from `valid`.
- **Matching:** a predicted ball is right when its centre is within 10 px of the annotated centre (1080p; about one ball diameter). A box overlap of 0.5 is too strict for an object this small: 4 px off-centre on an 11 px ball already fails it.
- **AP:** every candidate, matched greedily by score, one per ball; COCO's 101-point interpolation. **Candidate recall:** the share of balls some candidate (score ≥ 0.05, or ≥ 0.15 for the RF-DETR reports) found: what a tracker can choose from.
- **Top-1:** each frame's best candidate, shown when it reaches the threshold (best F1 on `valid`). Precision: the share of shown balls that are right; recall: the share of balls shown right.
- **Conditions,** for top-1 recall: size (box diagonal under 14 px, 14–22, 22 or more); speed (the annotated centre's motion to the neighbouring frames: under 5 px per frame, 5–15, 15 or more: a fast ball is blurred); and whether the ball's centre is inside a person's box (at a player's feet or partly hidden).

## Results

### Held-out `valid` clips (used for choosing)

| detector | AP | cand. recall | top-1 P / R / F1 | fast | at a person | small | s/frame |
|---|---|---|---|---|---|---|---|
| COCO RF-DETR | 40.4 | 64% | 73.4 / 41.2 / 52.8 | 25% | 9% | 29% | 0.15 |
| COCO RF-DETR, tiles | 52.0 | 77% | 71.6 / 56.6 / 63.2 | 31% | 33% | 50% | 0.49 |
| role detector (v2) | 67.1 | 77% | 81.3 / 64.9 / 72.2 | 31% | 38% | 54% | 0.20 |
| role detector, tiles | 74.0 | 84% | 83.4 / 73.7 / 78.2 | 39% | 57% | 66% | 0.77 |
| ball network, 1 frame | 75.7 | 87% | 89.6 / 71.1 / 79.3 | 24% | 61% | 66% | 0.12 |
| **ball network, 3 frames** | **80.7** | **93%** | 87.2 / 75.8 / **81.1** | **45%** | 60% | 68% | 0.22 |

The ball network's epoch and threshold were chosen on these clips, so its numbers here are optimistic; the role detector was trained on the same matches but not these clips. Times include reading the JPEG frames.

By the rule fixed before the single-frame run (higher held-out AP; a tie to the cheaper one-frame network), the 3-frame network was chosen.

### `test` (three unseen matches, scored once)

| detector | AP | cand. recall | top-1 P / R / F1 | fast | at a person | small |
|---|---|---|---|---|---|---|
| COCO RF-DETR | 41.2 | 67% | 70.1 / 42.9 / 53.3 | 27% | 14% | 21% |
| COCO RF-DETR, tiles | 52.3 | 78% | 69.6 / 57.3 / 62.8 | 33% | 39% | 30% |
| role detector (v2) | 65.6 | 77% | 76.3 / 66.5 / 71.1 | 36% | 50% | 48% |
| role detector, tiles | 71.4 | 84% | 77.5 / 74.3 / 75.9 | 36% | **64%** | **64%** |
| ball network, 1 frame | 68.2 | 84% | 80.5 / 67.6 / 73.5 | 27% | 54% | 44% |
| **ball network, 3 frames** | **74.7** | **90%** | **81.5** / 71.5 / **76.2** | **38%** | 54% | 47% |

Times per frame are those of the `valid` table; some `test` runs were slowed by the machine sleeping.

Balls by condition on `test`: 181 fast, 368 at a person, 89 small, of 1,356. The 3-frame network's top-1 errors are 1.8 px from the annotation (median) when right. It showed a ball in 20 of the 114 frames with no annotated ball.

**Readings:**

- **General vs soccer vs ball-only.** The general detector finds fewer than half the balls and almost none at a player's feet. Fine-tuning on football (the role detector) helps most; a network for the ball alone at full resolution helps again, mostly by putting the ball among its candidates (90% against 77%), which is what the tracker needs.
- **Three frames.** The neighbouring frames help with fast balls (38% against 27%; on `valid` 45% against 24%) and overall AP (+6.5), and do not hurt elsewhere. They double the time per frame (0.22 s against 0.12 s).
- **Tiles.** Running the role detector on tiles mostly finds small balls and balls at players; it ties the ball network's top-1 F1 but takes 3.5× as long and produces more candidates in frames without a ball (46 of 114, against 20).
- **`valid` was optimistic** for the ball network (AP 80.7 against 74.7 on `test`), more than for the role detector (67.1 against 65.6): its epoch and threshold were chosen there.

## Both together, near the incident (2026-12-28)

The two networks miss different balls. `detector.fuse` puts their candidates together: the role detector's log-odds count a quarter, raising a candidate it has too and lowering one it does not have, and what only it has joins as a middling candidate. It takes about 0.2 s a frame more ([faster than it was](#making-it-faster)), so the app does this only for the incident's frame and 12 either side, about 10 s with starting up, then cached; and only [when the ball is not clear there](#only-when-the-ball-is-not-clear).

Judged after the tracker ([ball-tracking.md](ball-tracking.md#the-path-over-the-whole-clip-2026-12-28)), which can already pick a weak candidate, in windows of 25 frames around a touch, scored inside the windows only (F1):

| | Every frame | Within 3 frames of a touch | Ball at a person | Balls at a person |
|---|---|---|---|---|
| `valid`, ball network alone | 91.6 | 89.6 | 90.4 | 312 |
| `valid`, both | 92.4 | 90.8 | 92.1 | |
| `test`, ball network alone | 83.5 | 83.5 | 73.3 | 402 |
| `test`, both | **85.2** | **85.6** | **78.1** | |

- **27 settings were compared on `valid`** (12 clips, up to 3 windows each). The gain there was small, so the rule was fixed before `test`: that one setting, once, kept only with 2 points more at a person. It gained 4.8 (recall 67.9 to 74.4%, precision 79.6 to 82.1%) on 48 clips, one window each.
- **Without a tracker** the gain is small: on the held-out `valid` frames the best candidate's F1 goes from 81.1 to 82.5, and 60 to 65% of the balls at a person are found.
- The true ball was already among the ball network's candidates in 93% of those frames. What both together improve is mostly which one is believed.

### Only when the ball is not clear

Where the ball network is sure, the second detector changes next to nothing. So the ball is followed once without it, and it looks (`pipeline.SecondLook`) unless the ball was detected with a score of 0.5 or more in the incident's frame and the two on either side. The same windows as above (`valid` with all 15 clips now), F1 with the ball at a person / near a touch, and how many windows it was used in:

| Used when | `valid` | `test` | Saved incidents |
|---|---|---|---|
| never | 90.4 / 88.4 | 73.3 / 83.5 | 0 of 27 |
| always | 91.5 / 88.9 | 78.1 / 85.6 | 27 |
| **not all 5 frames ≥ 0.5** | 91.8 / 89.1, 23 of 43 | 78.1 / 85.6, 26 of 48 | 24 |
| fewer than 3 of the 5 ≥ 0.5 | 91.7 / 89.2, 12 of 43 | 78.1 / 85.4, 16 of 48 | 20 |
| fewer than 4 of the 5 ≥ 0.4 | 91.7 / 89.2, 14 of 43 | 74.3 / 83.8, 13 of 48 | 19 |

- **On real incidents it is nearly always used:** 24 of the 27 saved ones, 12 of the 14 different moments. The benchmark's touches (54% used) are read from annotations that need the ball in view at the feet; a pass someone chose to analyse has it hidden or blurred by the kick far more often.
- **Looking only at the unclear frames** instead of all 25 did worse on `valid` than not looking (89.1 against 90.4).
- `test` had been used for the setting itself, so this is not a second held-out result.

### Making it faster

At first the frame and its four tiles went through the network one after another. Two ways to save time, on the same windows (`test` had been used before; all windows searched, F1 with the ball at a person / near a touch):

| Search | `valid` | `test` | 25 frames, from a cold start |
|---|---|---|---|
| none | 90.4 / 88.4 | 73.3 / 83.5 | |
| frame and tiles, one by one | 91.5 / 88.9 | 78.1 / 85.6 | 20.5 s |
| **frame and tiles in one batch, half precision** | 91.5 / 88.9 | 78.5 / 85.9 | **6.8 s** |
| one tile-sized crop around the ball's path | 91.2 / 88.8 | 77.9 / 86.4 | 4.9 s |
| the same, 2/3 of a tile | 90.9 / 88.8 | 73.1 / 83.8 | |
| the same, half a tile | 90.2 / 88.1 | 72.6 / 83.0 | |

The time is on an Arc 130V, with the graphics card's preparation for the first frame (about 2.5 s) and without loading the network (1.4 s, and some 6 s more if nothing has used RF-DETR since the backend started). Through the app, with nothing loaded or cached, following the ball in incident 4832 (75 frames) went from 55 to 35 s, with the same ball.

- **The batch is used.** On the 22 saved incidents whose video was at hand, the path is the same as with the slow search in every frame around the pass.
- **The crop is not**, although it ties on the annotated clips. It can only confirm the path already found, and the second look is there for when that path is wrong. In the saved incidents 39 frames came out differently, and in one with a header (aea8, marked by hand) the ball was lost at the pass, which the whole search puts 8 px from the mark. It would save 2 to 3 s more.
- **Batch sizes matter at the start:** the card prepares itself again for each new one, so the frame alone and then four tiles took 11.5 s.

## Remaining problems

- **Balls at a player's feet** (54% found) and **small distant balls** (47%) are missed most. The tiled role detector finds more of both; both are run near the incident ([above](#both-together-near-the-incident-2026-12-28)).
- **Fast balls** (38%) are blurred and, in GSR, often annotated imprecisely: their annotated centre jumps about along a smooth path the detections follow (see [ball-tracking.md](ball-tracking.md)), so part of this figure is the annotation.
- **Six training matches** of a few European leagues in wide broadcast views. Close-ups, other balls, night games and other broadcasters are not measured.
- **Licences.** The ResNet-18 ImageNet weights are BSD (torchvision); the trained weights are derived from GSR (GPL-3.0), as the role detector's are. They are not committed.

## Reproducing

```powershell
# Train the 3-frame network (about an hour on an Arc 130V; --resume continues a stopped run), and the 1-frame one
uv run --no-sync python -m backend.vision.ball.train --frames 3 --iterations 8000 --workers 2 --out models/ball/ball-heatmap-f3.pt
uv run --no-sync python -m backend.vision.ball.train --frames 1 --iterations 8000 --workers 2 --out models/ball/ball-heatmap-f1.pt
# Compare on the held-out valid clips (one frame a second)
uv run --no-sync python -m backend.vision.evaluation ball --detector heatmap --weights models/ball/ball-heatmap-f3.pt --clips heldout --report data/reports/ball/ball-f3-heldout.json
uv run --no-sync python -m backend.vision.evaluation ball --detector rfdetr --weights models/rf_detr/rf-detr-roles-v2.pth --shape 544 960 --tiles 2x2 --clips heldout --report data/reports/ball/ball-v2-tiles-heldout.json
uv run --no-sync python -m backend.vision.evaluation ball --detector rfdetr --clips heldout --report data/reports/ball/ball-coco-heldout.json
# test, once, with the valid threshold
uv run --no-sync python -m backend.vision.evaluation ball --split test --detector heatmap --weights models/ball/ball-heatmap-f3.pt --threshold-from data/reports/ball/ball-f3-heldout.json --report data/reports/ball/ball-f3-test.json
# The app's detector
Copy-Item models/ball/ball-heatmap-f3.pt models/ball/ball-heatmap.pt; Copy-Item models/ball/ball-heatmap-f3.json models/ball/ball-heatmap.json
```
