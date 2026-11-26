# Player, official and ball detection with RF-DETR

**Date:** 2026-11-25/26
**Scope:** detect the players, goalkeepers, referees, other people and the ball in an incident's selected frame. Each detection has a box, a score, a class and an optional mask, in the frame's original pixels. Ball-specific handling (tracking, height, contact) is separate work; here the ball is one more detected object.
**Code:**
- [`backend/vision/detection`](../../backend/vision/detection):
  - `classes.py`: the classes and label mapping;
  - `models.py`: the result schema;
  - `masks.py`: RLE and box geometry;
  - `detector.py`: the `PlayerDetector` interface and `RFDetrDetector`;
  - `overlay.py`: the debug image;
  - `train.py`: fine-tuning;
  - `__main__.py`: the command line.
- [`backend/vision/evaluation`](../../backend/vision/evaluation):
  - `soccernet_gsr.py`: the dataset reader;
  - `detection_metrics.py`: matching, AP and thresholds;
  - `detection_benchmark.py`: the `detection` command.
- API: [`backend/api/detection.py`](../../backend/api/detection.py), `detection_service.py`, `detection_models.py`.
- UI: `apps/web/src/detection/` (the **Player detection** view).

**Status:** implemented and tested.
- The app uses a fine-tuned RF-DETR Medium. It tells players, goalkeepers, referees and other people apart.
- Thresholds and a per-frame role limit were chosen on the GSR validation clips and scored once on held-out test clips. People AP50 is 94.2, against 87.2 for COCO weights. Ball AP50 is 37.9, against 24.6.
- Roles from a single frame are the weak point: a team whose kit looks like a referee's can be called referees (below).

## Question

RF-DETR was chosen as the initial detector. Its released weights are trained on COCO and know "person" and "sports ball", not players, goalkeepers or referees. How well do they find the people and the ball in broadcast frames? What does it take to get roles?

## Output contract

Each frame gives a `FrameDetections` (schema version 1). It holds:

- the image size and the SHA-256 of its pixels;
- the detector's provenance: package version, device, each network's variant, weights file and hash, what it was trained on, its input size and labels, the thresholds;
- warnings;
- the detections.

Each detection has:

- **`box`:** `x_min, y_min, x_max, y_max` in **source pixels**. These are continuous coordinates with the origin at the top-left corner of the top-left pixel (`source_pixels_top_left`), the same frame as annotations and calibration clicks. The network sees a resized copy; its normalised boxes are scaled by the original width and height, and nothing else. Boxes are clipped to the frame, never rescaled.
- **`class_name`:** one of `player`, `goalkeeper`, `referee`, `other_person`, `person` or `ball`. `person` means the model cannot tell the role; it is never guessed into one.
- **`confidence`:** the model's score for that class. It is not a calibrated probability.
- **`class_scores`:** the same object's score for every other class, for example how close a goalkeeper came to being a player.
- **`role_limited_from`:** set when the per-frame role limit changed the class.
- **`mask`:** optional. It is uncompressed COCO run-length encoding over the whole frame (column-major, runs starting with zeros), which `pycocotools` reads directly. `mask_source` says where it came from: the detector itself, or a segmentation network's detection matched by box IoU of at least 0.5.

**Saved per incident.** `detections.json` ties the result to the frame by PTS, exact time and pixel hash. If the stored frame's pixels no longer match the incident's hash, the API refuses to detect (409). `detections_debug.png` sits beside it.

### One detection per object

RF-DETR's own post-processing ranks (query, class) pairs. One object can therefore come out twice: as "player 0.6" and as "referee 0.5". `RFDetrDetector` instead decodes each query once: its best class is the detection's class, and every class's score goes into `class_scores`. The input is prepared exactly as RF-DETR's `predict` prepares it.

On a test frame the boxes and top scores were identical (IoU 1.0). Only the second-class duplicates disappear: 22 detections instead of 25. The COCO model's benchmark numbers did not change. That model has only two classes, and a person scoring as a ball is rare.

## Data and metrics

**Dataset.** [SoccerNet Game State Reconstruction 2025](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025) (GPL-3.0, kept locally in `data/samples/soccernet-gsr`). It has 30 s broadcast clips at 1920×1080. Every frame boxes each player, goalkeeper, referee (assistants included), "other" person on the field of play, and the ball. Spectators and staff behind the boards are not labelled, so detecting them counts as a false positive. That is the right call here: they are not relevant to offside.

| Split | Clips | Use |
|---|---|---|
| `train` | 57 | fine-tuning (every 10th frame: 4,275 frames) |
| `valid` | 58 | choosing the checkpoint, thresholds and role limits (1 frame per second: 1,740 frames, 28,390 people, 1,636 balls) |
| `test` | 49 | held out; scored once with everything frozen (1,470 frames, 21,268 people, 1,368 balls) |

`other_person` is rare: 16 annotations in `valid` and 52 in `test`. Its numbers are noisy.

**Metrics** (`detection_metrics.py`):

- **AP50:** a prediction matches an unmatched annotation of the same class at IoU ≥ 0.5, greedily by score. AP is COCO's 101-point interpolated area.
- **`people`:** every person prediction against every person annotation, whatever the role. This compares a detector that knows roles with one that does not.
- **Role confusion:** for people matched in `people`, the predicted class against the annotated role.
- **Thresholds:** each class's display threshold maximises F1 on `valid`. Precision, recall and F1 on `test` are reported at those thresholds.
- **Recall by size:** box height as a share of frame height, under 5% (small), 5–10% (medium) and at least 10% (large). A player 50 px tall in 1080p is "small".

## Experiment 1: COCO weights as they are

RF-DETR Medium (COCO, 576×576 input) on `valid`:

| | AP50 | precision | recall | F1 | recall small / medium / large |
|---|---|---|---|---|---|
| people | 85.9 | 90.3 | 88.0 | 89.1 | 52.9 / 87.3 / 95.6 |
| ball | 19.5 | 53.8 | 24.6 | 33.7 | 24.6 |

Thresholds at best F1: person 0.36, ball 0.44. These became the COCO model's display thresholds in the app (`PRETRAINED_THRESHOLDS`).

**An aspect-preserving input does not help.** A 576×1024 input gave people AP50 85.9 again and ball 23.0.

**No roles.** All 22,984 matched players, 2,114 referees and 967 goalkeepers came out as "person". The pretrained detector also finds people in the stands, at low scores.

**Conclusion.** COCO weights cannot meet the requirement to tell players, goalkeepers and referees apart, and they miss half the small players. Both are measured weaknesses that justify fine-tuning.

## Experiment 2: fine-tuning on GSR

**Setup** (`python -m backend.vision.detection.train`):

- **Model:** RF-DETR Medium from its COCO weights, with a new five-class head (player, goalkeeper, referee, other_person, ball).
- **Data:** GSR train clips, every 10th frame.
- **Input:** 544×960, which keeps the 16:9 aspect.
- **Augmentation:** horizontal flip, a random zoom-in crop (60–100% of the frame) and colour jitter.
- **Optimiser:** AdamW with RF-DETR's parameter groups (layer-decayed backbone rate), 300 warm-up updates, then cosine decay. Batch 2 × 4 accumulated, bf16 autocast, gradient clipping 0.1, and an EMA of the weights.
- **Schedule:** 5 epochs.
- **Checkpoint choice:** fixed before training. Keep the epoch with the best mean AP50 of player, goalkeeper, referee and ball on every 50th `valid` frame.

**Running it on an Intel Arc 130V (XPU).**

- RF-DETR's trainer is built on PyTorch Lightning, which has no XPU accelerator, so `train.py` is a plain loop around RF-DETR's `LWDETR` network and `SetCriterion` loss.
- Gradient checkpointing and PyTorch's `foreach` AdamW both failed with out-of-memory errors on the integrated GPU. Without them, a batch of 1 peaked at 1.9 GB, and batches of 2 trained without trouble.
- An epoch took about 35 minutes.

| epoch | player | goalkeeper | referee | ball | people | mean of four |
|---|---|---|---|---|---|---|
| 1 | 88.3 | 75.4 | 37.6 | 30.3 | 93.1 | 0.579 |
| **2 (kept)** | 89.1 | 83.9 | 38.9 | 33.9 | 94.0 | **0.614** |
| 3 | 89.8 | 82.7 | 36.3 | 33.1 | 94.9 | 0.605 |
| 4 | 90.5 | 84.0 | 33.9 | 34.8 | 95.0 | 0.608 |
| 5 | 90.0 | 85.1 | 34.0 | 34.6 | 95.2 | 0.609 |

Epochs 4–5 are slightly better on everything except referees. The pre-set rule kept epoch 2, and it was not overridden after seeing the table.

### Why referees score low on `valid`

Players and referees were confused in both directions on the full `valid` run: 1,132 players were called referees and 576 referees players. The errors are concentrated in a few clips. In one, a whole team in yellow is called "referee", while the referee in black is not (`SNGS-040`, frame 501). A single crop cannot tell a referee-coloured kit from a referee. Telling them apart needs context: who else wears that kit in the frame, or over time.

### Per-frame role limits

A broadcast frame shows at most a referee and an assistant or two, and at most two goalkeepers. `apply_role_limits` keeps the highest-scoring N of a class per frame. The rest take their next most likely class of the same kind (person or ball) from `class_scores`, and keep their confidence: the model was that sure someone is there, and only the role was changed, by the limit rather than the model.

**Selection rule, fixed before comparing:** the highest mean F1 of player, goalkeeper, referee and ball at best-F1 thresholds on `valid`, provided people F1 falls by no more than half a point.

| limits (on `valid`) | player F1 | referee F1 | goalkeeper F1 | ball F1 | mean | people F1 |
|---|---|---|---|---|---|---|
| none | 84.1 | 41.0 | 79.6 | 45.8 | 62.6 | 93.9 |
| referee ≤ 3 | 88.8 | 46.4 | 79.5 | 45.8 | 65.1 | 93.9 |
| referee ≤ 3, goalkeeper ≤ 2 | 88.8 | 46.4 | 79.7 | 45.8 | 65.0 | 93.9 |
| referee ≤ 2 | 90.0 | 51.1 | 79.5 | 45.8 | 66.6 | 93.9 |
| **referee ≤ 2, goalkeeper ≤ 2 (adopted)** | 90.0 | 51.1 | 79.7 | 45.8 | **66.65** | 93.9 |

The last two rows are practically equal. A first version moved a detection with its (low) score for the new class, which pulled the best-F1 thresholds down to 0.02–0.03; keeping the original confidence fixed that. The adopted limits and the thresholds chosen under them are stored in the model's record, `models/rf_detr/rf-detr-roles.json`: player 0.36, goalkeeper 0.29, referee 0.39, other_person 0.22, ball 0.25.

## Held-out result (`test`, scored once)

Thresholds and limits were chosen on `valid` as above; the COCO model uses its own `valid` thresholds.

| | AP50 | precision | recall | F1 | recall small / medium / large |
|---|---|---|---|---|---|
| **fine-tuned:** people | **94.2** | 93.6 | 94.0 | **93.8** | 63.3 / 92.8 / 96.6 |
| player | 94.2 | 93.1 | 94.3 | 93.7 | 56.5 / 93.0 / 96.8 |
| goalkeeper | 85.8 | 79.7 | 85.6 | 82.6 | 38.9 / 90.9 / 79.5 |
| referee | 71.7 | 90.1 | 68.9 | 78.1 | 51.3 / 58.1 / 87.8 |
| other_person (52) | 51.8 | 22.7 | 55.8 | 32.2 |   |
| ball | **37.9** | 55.1 | 48.0 | **51.3** | 48.0 |
| **COCO:** people | 87.2 | 89.1 | 89.2 | 89.2 | 48.6 / 86.8 / 93.6 |
| ball | 24.6 | 55.7 | 30.3 | 39.2 | 30.3 |

**Roles of matched people on `test`** (rows: predicted, columns: annotated):

| | goalkeeper | other | player | referee |
|---|---|---|---|---|
| goalkeeper | 642 | 0 | 7 | 76 |
| other_person | 0 | 29 | 2 | 16 |
| player | 92 | 16 | 17,576 | 229 |
| referee | 4 | 0 | 4 | 1,235 |

**Readings:**

- **People.** Fine-tuning raised people AP50 by 7 points and small-player recall from 49% to 63%.
- **Ball.** Ball AP50 rose from 25 to 38. The ball is still the hardest object, as expected; its own handling is separate work.
- **Referees.** On `test` they are much better than on `valid` (F1 78 against 51). The `test` clips happen to have fewer referee-like kits, which shows how much the role error varies from clip to clip. Do not read 78% as a general figure.
- **Small goalkeepers and referees.** These are found poorly (39% and 51% recall), and referees are mistaken for goalkeepers 76 times.

## Open problem: referees are harder than goalkeepers

**Status:** open. It is left as it is for now. The explanation below fits the measurements, but it has not been tested directly: the experiments that would test it are listed after it.

### What is observed

Goalkeepers are found and labelled well; referees less so.

| Held-out `test` | goalkeeper F1 | referee F1 | errors |
|---|---|---|---|
| | 82.6 | 78.1 | 92 goalkeepers called players; 229 referees called players, 76 called goalkeepers |

| Validation | referee F1 | other observations |
|---|---|---|
| | 51.1 | in one clip, a whole yellow-kitted team was called "referee" (`SNGS-040`) |

In the app, a referee in **white** is often labelled a player.

### Why (the working explanation)

Nothing in the code looks at colour. The network learned whatever visual cues separated the roles in its 57 training clips, and kit colour is among the strongest. Goalkeepers have cues besides colour; referees mostly do not.

**What a goalkeeper has:**
- **Position:** near a goal, usually inside the penalty area, often with the goal frame or the area lines in view. The detector sees the whole frame, so it can use that context.
- **Look:** gloves, a long-sleeved and often unusual kit, and a typical stance (crouched, arms out).
- **Consistency:** "a distinct kit, alone, near the goal" holds in almost every clip.

**What a referee lacks:**
- **No positional cue.** The referee moves through the middle of play among the players, so the kit is nearly the only signal. Assistants are small, at the edge of the frame and often cut off. Recall for small referees was 8% on `valid` and 51% on `test`.
- **Kits change from match to match.** Referees wear black, yellow, red, green, blue and more. Fifty-seven clips show only a handful of referee kits, so the model seems to have learned absolute colours ("black or yellow means referee") rather than the real rule: the one kit that belongs to neither team. That would explain the yellow team called referees in validation.
- **White leans "player".** White is one of the most common team colours, so a white-shirted referee looks like a player to the model.
- **Imbalance.** There are about ten player boxes for every referee box (24,860 against 2,477 in `valid`). When the model is unsure, "player" is the likely answer.
- **Augmentation kept colour as a shortcut.** Training jittered brightness, contrast and saturation but never shifted hue, so absolute colour stayed a reliable cue.

The detector's self-attention over all detections could in principle learn the relative rule ("this kit appears once"). With this little data it has not.

### Experiments that would confirm it

1. **Greyscale.** Benchmark `valid` and `test` on greyscale frames. If referee accuracy collapses while goalkeepers hold up, colour is the main referee cue and position carries goalkeepers.
2. **Errors by shirt colour.** Take the median shirt colour of each annotated referee crop (upper half of the box), then break the referee-to-player errors down by colour. Watch white especially, and compare with how often each referee colour appears in `train`.
3. **Per clip.** Referee F1 for each clip, against the referee's and the teams' kit colours. Checks whether the errors come from a few clips with similar kits.

### Possible fixes (not implemented), most promising first

1. **Team classification, then roles by elimination.** This is the planned team-classification step:
   - Cluster the people's kit colours across the frame, or better across a clip.
   - The two large clusters are the teams.
   - A small cluster away from the goals is the referee, one near a goal a goalkeeper, one on a touchline an assistant.
   - Each detection's `class_scores` (every role's score for the same object) can be combined with the cluster evidence instead of being thrown away.

   This uses colour relative to the other people in the frame, so it works whatever the referee wears.
2. **Voting along a track.** A referee is a referee in every frame. Once players are tracked, a vote over the track would fix single-frame mistakes, and per-frame limits could become per-track limits.
3. **Retraining.**
   - Add hue shifts (and possibly kit-colour swaps) to the augmentation, so the network cannot rely on absolute colour and has to compare.
   - Train on more GSR frames and clips (only every 10th training frame was used), so it sees more referee kits.
   - Weight the referee class more heavily against the 10:1 imbalance.

   Each change needs a new run and a fresh validation/test comparison.
4. **Position as an input.** With a calibration, each person's pitch position is known. A person on a touchline near the halfway line is very likely an assistant, and one inside a penalty area near the goal line likely a goalkeeper. This could feed the same role decision as fix 1.

## Known failures and limits

- **Roles from one frame.** A team whose kit looks like a referee's (yellow, black) can be labelled referees, and a referee in a common team colour (white especially) can be labelled a player. The per-frame limit corrects some of this, not all. See [Open problem: referees are harder than goalkeepers](#open-problem-referees-are-harder-than-goalkeepers).
- **`other_person`** has too few examples in GSR (16 in `valid`) to train or measure well. Staff and ball crew behind the boards are sometimes detected, and sometimes called referees (seen in the incident frames).
- **Small and distant people.** About a third of people under 5% of the frame height are still missed at the chosen thresholds.
- **Domain.** GSR is mostly wide broadcast views of a few leagues. Close-ups, replays and unusual angles are not measured.
- **Masks.** Masks come from RF-DETR's COCO segmentation model (`RFDETRSegMedium`), matched to each box by IoU of at least 0.5. Mask quality is not measured: GSR has no masks. A box with no matching segmentation has no mask.
- **Thresholds.** These are display thresholds; every detection scoring at least 0.15 is kept, and the UI can lower the threshold. The scores are not probabilities.
- **Licences.** RF-DETR's code and Medium and segmentation weights are Apache-2.0. The fine-tuned weights are derived from GSR (GPL-3.0); check that before distributing them. Weights are not committed.

## Reproducing

```powershell
# COCO baseline
uv run --no-sync python -m backend.vision.evaluation detection --split valid --variant RFDETRMedium --report data/reports/detection-coco-medium-valid.json
uv run --no-sync python -m backend.vision.evaluation detection --split test --variant RFDETRMedium --thresholds-from data/reports/detection-coco-medium-valid.json --report data/reports/detection-coco-medium-test.json
# Fine-tune (about 3 hours on an Arc 130V), then choose thresholds and limits on valid
uv run --no-sync python -m backend.vision.detection.train --epochs 5 --step 10 --batch 2 --accumulate 4
uv run --no-sync python -m backend.vision.evaluation detection --split valid --report data/reports/detection-roles-valid.json
uv run --no-sync python -m backend.vision.evaluation detection --rescore data/reports/detection-roles-valid.json --role-limits referee=2,goalkeeper=2
uv run --no-sync python -m backend.vision.detection.train --thresholds data/reports/detection-roles-valid.json --role-limits referee=2,goalkeeper=2
# Held-out, once
uv run --no-sync python -m backend.vision.evaluation detection --split test --thresholds-from data/reports/detection-roles-valid.json --role-limits referee=2,goalkeeper=2 --report data/reports/detection-roles-test.json
```

Reports (every prediction and annotation, so they can be scored again) are in `data/reports/detection-*.json`.
