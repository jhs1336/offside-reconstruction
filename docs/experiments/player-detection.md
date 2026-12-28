# Player, official and ball detection with RF-DETR

**Date:** 2026-11-25/26; duplicates, kit check, retraining and role corrections 2026-11-26
**Scope:** detect the players, goalkeepers, referees, other people and the ball in an incident's selected frame. Each detection has a box, a score, a class and an optional mask, in the frame's original pixels. Ball-specific handling (tracking, height, contact) is separate work; here the ball is one more detected object.
**Code:**
- [`backend/vision/detection`](../../backend/vision/detection):
  - `classes.py`: the classes and label mapping;
  - `models.py`: the result schema;
  - `masks.py`: RLE and box geometry;
  - `detector.py`: the `PlayerDetector` interface and `RFDetrDetector`;
  - `duplicates.py`: one detection per person;
  - `kit.py`: kit-colour descriptors;
  - `roles.py`: the kit check of roles;
  - `train.py`: fine-tuning, with kit recolouring;
  - `overlay.py`: the debug image;
  - `__main__.py`: the command line.
- [`backend/vision/evaluation`](../../backend/vision/evaluation):
  - `soccernet_gsr.py`: the dataset reader;
  - `detection_metrics.py`: matching, AP and thresholds;
  - `detection_benchmark.py`: the `detection` command;
  - `role_benchmark.py`: the `roles` command (merging and the kit check, per match).
- API: [`backend/api/detection.py`](../../backend/api/detection.py), `detection_service.py`, `detection_models.py`, `detection_corrections.py` (role corrections).
- UI: `apps/web/src/detection/` (the **Player detection** view).

**Status:** implemented and tested.

- **Retrained detector (the app's default).** The app uses RF-DETR Medium retrained on six GSR matches with kit recolouring ([Experiment 6](#experiment-6-retraining-with-kit-recolouring-and-six-matches)). It tells players, goalkeepers, referees and other people apart. On the three unseen `test` matches:
  - referee AP50 is 91.8, against 71.7 for the first fine-tune;
  - frames with an offside-breaking error (an official shown as a player, a player shown as an official, or someone shown twice) are 4.6%, against 29.9% for the first pipeline.
- **Duplicates** of one person are merged ([Experiment 3](#experiment-3-one-detection-per-person-duplicate-merging)).
- **The kit check of roles** ([Experiments 4](#experiment-4-checking-roles-against-the-kits-in-the-frame) and [5](#experiment-5-goalkeepers-or-referees-and-context-from-the-clip)) corrects the first detector's systematic role errors. It uses the frame's calibration, when there is one, to tell goalkeepers from referees. It no longer helps the retrained detector, so it is off for it.
- **Roles can be corrected with a click** ([Correcting a role by hand](#correcting-a-role-by-hand)).
- **What is left:** duplicates that slip through, missed small and distant people, and leagues and camera views GSR does not cover.

## Question

RF-DETR was chosen as the initial detector. Its released weights are trained on COCO and know "person" and "sports ball", not players, goalkeepers or referees. How well do they find the people and the ball in broadcast frames? What does it take to get roles?

## Output contract

Each frame gives a `FrameDetections` (schema version 2; version 1 results are still read). It holds:

- the image size and the SHA-256 of its pixels;
- the detector's provenance: package version, device, each network's variant, weights file and hash, what it was trained on, its input size and labels, the thresholds;
- `kit_check`: what the kit check did (people checked, team kits found, roles changed);
- warnings;
- the detections.

Each detection has:

- **`box`:** `x_min, y_min, x_max, y_max` in **source pixels**. These are continuous coordinates with the origin at the top-left corner of the top-left pixel (`source_pixels_top_left`), the same frame as annotations and calibration clicks. The network sees a resized copy; its normalised boxes are scaled by the original width and height, and nothing else. Boxes are clipped to the frame, never rescaled.
- **`class_name`:** one of `player`, `goalkeeper`, `referee`, `other_person`, `person` or `ball`. `person` means the model cannot tell the role; it is never guessed into one.
- **`confidence`:** the model's score for that class. It is not a calibrated probability.
- **`class_scores`:** the same object's score for every other class, for example how close a goalkeeper came to being a player.
- **`role_limited_from`:** set when a per-frame role limit changed the class (no longer used by default; see Experiment 4).
- **`merged_duplicates`:** how many other queries for the same person were merged into this detection (Experiment 3).
- **`network_class`, `role_rule`:** set when the kit check changed the class: the network's own class, and the rule (`team_kit` or `odd_kit`).
- **`kit_group`:** which of the frame's two team kits (0 or 1) the person wears, or `null` for neither. It is not a team identity across frames.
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

The last two rows are practically equal. A first version moved a detection with its (low) score for the new class, which pulled the best-F1 thresholds down to 0.02–0.03; keeping the original confidence fixed that. The adopted limits and the thresholds chosen under them were stored in the model's record, `models/rf_detr/rf-detr-roles.json`: player 0.36, goalkeeper 0.29, referee 0.39, other_person 0.22, ball 0.25.

**Superseded.** The kit check of Experiment 4 replaces these limits, and the record now holds thresholds chosen for it.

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

## Experiment 3: one detection per person (duplicate merging)

**Problem.** Two of the network's queries can find the same person, typically with different roles: a goalkeeper came out as "player 0.45" and as "goalkeeper 0.30" in an incident frame. For offside this is serious. A duplicated defender counts twice, so the "second-last defender" can be the same person as the last.

**Change** (`duplicates.py`). Same-kind boxes (person or ball) that overlap by IoU of at least 0.6 are merged, greedily by confidence. The kept box is the most confident one. Each class's score becomes the highest any merged query gave it, so a merged "player 0.45 / goalkeeper 0.30" stays open between the two roles for the kit check below. `merged_duplicates` counts the queries folded in.

**Choosing the IoU on `valid`.** The rule fixed beforehand was "best people F1, ties to the higher IoU". People F1 was flat between 0.6 and 0.7 (94.32 against 94.33), but 0.7 left about twice as many duplicates (113 against 60 of the shown people). Because duplicates matter so much for offside, 0.6 was taken. That choice departs from the stated tie rule, and it was made after seeing the `valid` numbers.

**Held-out (`test`, with the old roles and limits otherwise unchanged).** Frames showing someone twice fell from 15.0% to 2.5%. People F1 went from 93.8 to 94.0. Frames with any offside error (defined below) fell from 29.9% to 19.2%.

## Experiment 4: checking roles against the kits in the frame

### Errors that break an offside decision

AP and F1 per class do not say how often a frame is unusable for offside. `detection_metrics` now also counts, per frame, at the display thresholds:

- an official (or other non-player) shown as a player or goalkeeper;
- a player or goalkeeper shown as an official or other person;
- someone shown twice.

All three can move the offside line. "Any" is a frame with at least one of them.

### The network fails by match, not at random

GSR has **only three matches per split** (its `game_id`): `valid` holds matches 2, 3 and 5, and `test` holds matches 7, 8 and 11. The detector was trained on three matches, so it knows three sets of kits. The old pipeline, per match:

| match (split) | official shown as player | player shown as official | duplicate | any | referee F1 |
|---|---|---|---|---|---|
| 2 (valid) | 1.7% | 0.7% | 17.0% | 18.9% | 90.6 |
| 3 (valid) | 88.9% | 97.9% | 22.1% | 98.6% | 0.2 |
| 5 (valid) | 3.5% | 3.0% | 8.4% | 13.5% | 90.2 |
| 7 (test) | 0.2% | 1.0% | 9.8% | 10.8% | 94.9 |
| 8 (test) | 1.8% | 0.2% | 13.7% | 15.3% | 90.8 |
| 11 (test) | 61.4% | 0.7% | 22.6% | 71.4% | 38.0 |

In four matches the network's roles are nearly right. In two they are systematically wrong:

- **Match 3:** the yellow-and-black team is called "referee", while the referee in black is called a player.
- **Match 11:** the referee in black, between a white team and a maroon team, is called a player in most frames.

Both failures confuse absolute colour with role. The cue the network misses is relative: a team is many people in one kit, and an official wears the kit neither team wears.

### Kit colour (`kit.py`)

Each person's shirt (15% to 50% of the box height) and shorts (50% to 72%), over the middle 60% of the width, become two colour histograms. Grass pixels are left out. The histograms have 12 hues for coloured pixels and 4 grey levels (black to white) for the rest. Kits are compared by the Hellinger distance (0 for the same colours, 1 for disjoint ones), weighted 0.65 for the shirt and 0.35 for the shorts.

The design was compared on **`train` annotations only**:

| descriptor | same-team vs cross-team pairs (AUC) | referees vs players by distance to the 3rd most similar kit (AUC) |
|---|---|---|
| mean Lab colour, shirt and shorts | 0.945 | 0.880 |
| hue × 2 brightness levels, grass within 14 hue steps | 0.963 | 0.937 |
| **hue only, grass within 10 hue steps (adopted)** | **0.974** | **0.952** |

The brightness split was dropped because it made a yellow shirt in sunshine and the same shirt in shadow look like two kits. That was visible in match 3, where half the pitch is in shadow.

### Attempt A: a learned combiner (not adopted)

**What was built.** A small network was fitted on `valid`, because the detector's scores on `train` frames are overconfident. It was an ensemble of five multilayer perceptrons. Its inputs, for each person:

- the network's role scores;
- the distances to the nearest kits;
- the distances to the frame's two team kits, for the whole kit and per shirt and shorts;
- the box geometry;
- when calibrated, the pitch position (touchline, penalty area).

**Cross-validated on `valid` by clip:**
- frames with any offside error: 46% → 22%;
- referee F1: 51 → 81.

**Scored once on `test`, it failed:**
- officials shown as players: 23.0% of frames, against 18.3% before (16.7% with merging alone);
- referee F1: 78.1 → 75.3.

It overturned 202 correct, confident "referee" calls. The cross-validation had grouped folds by clip, but `valid`'s 58 clips come from three matches. So every fold trained on the same kits it was tested on. In effect the combiner had learned `valid`'s three matches.

**Leave-one-match-out** over the six `valid` and `test` matches confirmed this. These runs used the earlier descriptor and a shared threshold of 0.3. Frames with an official shown as a player:

| | match 2 | 3 | 5 | 7 | 8 | 11 |
|---|---|---|---|---|---|---|
| network | 0.9% | 82.5% | 1.9% | 0.2% | 1.8% | 64.3% |
| MLP ensemble | 3.7% | 58.4% | 10.2% | 0.6% | 22.3% | 30.2% |
| logistic regression | 8.7% | 55.9% | 16.8% | 2.9% | 16.7% | 11.0% |
| MLP, overriding only at ≥ 0.9 | 1.5% | 71.9% | 6.1% | 0.2% | 7.9% | 47.1% |

Every learned variant partly fixed the two bad matches and broke the good ones. With six matches to learn from, it could not tell when to trust the network. Pitch positions did not change that. Neither the combiner nor the position input was kept.

### Attempt B: two kit rules (adopted, `roles.py`)

**Kit groups.** In each frame, the people scoring at least 0.3 are compared. The first kit group is centred on the person with the most kit-mates (distance under 0.35). A second group is found the same way among people farther than 0.45 from the first. A group needs at least three people, so a referee and an assistant in the same kit are not a team.

**Team kit** (always on). A group of at least four people, more than half of whom the network calls referees, is a team: those people become players. At most three officials are on the pitch. Over all six matches this rule fired only in match 3: 340 times, with a real referee inside the group 7 times (measured with the earlier descriptor).

**Odd kit** (on by default). It applies when both teams are found, to a person the network calls a player:
- whose kit is farther than 0.5 from both teams' mean kits;
- and whose box is less than 20% covered by another person's.

Such a person becomes a goalkeeper or a referee, whichever the network scored higher. On `train` annotations, 98% of players are within 0.45 of their own team's mean kit, so the 0.5 limit comes from `train`. Over the six matches, 4.5% of players are farther than 0.5 from both teams, against 82% of referees and 87% of goalkeepers. Kit colour is unreliable for blurred, small or overlapped people, and that 4.5% is the rule's cost.

The per-frame role limits are dropped: the team-kit rule replaces them. They also pushed a third real official into "player". With them, match 2's officials-as-players frames went from 0.9% to 1.7%.

**Variants measured and rejected.** These were measured on all six matches, at a shared 0.3 threshold:

- **Minimum box height for the odd-kit rule (5% or 8% of the frame).** It traded the same way: less harm in the good matches, less help in the bad ones.
- **Choosing goalkeeper only with a network goalkeeper score of at least 0.05.** It moved errors from referees-as-goalkeepers to goalkeepers-as-referees. A goalkeeper is often the last defender, so that is no better. Any-error frames over the six matches went from 29.5% to 29.9%; only match 11 improved.
- **Pooling kits over a whole clip (30 frames) before deciding.** Officials shown as players: 16.4% of frames, against 16.2% for the per-frame rules. It would need several detector runs per incident, for no gain.

### Result

Display thresholds were chosen again on `valid` for the new pipeline (best F1 per class):

| | player | goalkeeper | referee | other person | ball | role limits |
|---|---|---|---|---|---|---|
| **new** | 0.29 | 0.29 | 0.29 | 0.22 | 0.25 | none |
| old | 0.36 | 0.29 | 0.39 | 0.22 | 0.25 | referee ≤ 2, goalkeeper ≤ 2 |

Per match, with duplicate merging and both kit rules (`evaluation roles`):

| match (split) | official shown as player | player shown as official | duplicate | any | referee F1 |
|---|---|---|---|---|---|
| 2 (valid) | 0.9% (1.7%) | 1.5% (0.7%) | 2.6% (17.0%) | **5.0%** (18.9%) | 89.4 (90.6) |
| 3 (valid) | 51.4% (88.9%) | 88.3% (97.9%) | 4.4% (22.1%) | **94.1%** (98.6%) | 27.1 (0.2) |
| 5 (valid) | 1.8% (3.5%) | 5.4% (3.0%) | 3.3% (8.4%) | **10.0%** (13.5%) | 88.7 (90.2) |
| 7 (test) | 0.2% (0.2%) | 5.2% (1.0%) | 2.5% (9.8%) | **7.9%** (10.8%) | 91.4 (94.9) |
| 8 (test) | 1.6% (1.8%) | 3.2% (0.2%) | 1.8% (13.7%) | **6.3%** (15.3%) | 88.1 (90.8) |
| 11 (test) | 42.1% (61.4%) | 2.1% (0.7%) | 5.2% (22.6%) | **46.9%** (71.4%) | 59.4 (38.0) |
| all `valid` | 19.5% (33.9%) | 34.2% (36.7%) | 3.5% (16.0%) | **38.9%** (46.0%) | 55.5 (51.1) |
| all `test` | 12.7% (18.3%) | 3.5% (0.6%) | 3.0% (15.0%) | **18.4%** (29.9%) | 80.4 (78.1) |

The old pipeline's figures are in brackets.

**Readings:**

- **Every match has fewer unusable frames.** Most of the gain in the good matches comes from duplicate merging. In the bad ones it comes from the kit rules.
- **The odd-kit rule's cost.** In the good matches, players shown as officials rise by 1 to 4 points of frames.
- **Match 3 is still mostly unusable.** Its kits are split by sun and shade, and the yellow team is still often labelled referee.
- **These are development numbers, not held-out ones.** The kit rules and the descriptor's final form were designed after the `test` matches had been looked at, during attempt A. No untouched held-out set remains. The last clean held-out results are attempt A's failure and the duplicate merging.

**In the app.** On the incident that prompted this work (Leicester–Arsenal), the network had called two officials players and shown the goalkeeper twice:
- the referee in white, as "player 0.77";
- the flag-carrying assistant, as "player 0.60";
- the goalkeeper, as "player 0.45" and "goalkeeper 0.30".

After the change, the referee and assistant are referees (odd kit) and the goalkeeper is one "goalkeeper 0.45". The 10 players of the two teams are unchanged.

## Experiment 5: goalkeepers or referees, and context from the clip

**Problem.** After Experiment 4, more referees came out as goalkeepers. Over the six matches, referees labelled goalkeeper rose from 108 (the network alone) to 292; on `test` from 76 to 169. For offside that helps nothing, because a goalkeeper counts as a defender. The odd-kit rule chose between goalkeeper and referee by comparing two network scores that were both close to zero.

**Method.** The experiments below were run on all six `valid` and `test` matches. Each prediction is shown at a single threshold of 0.3, and "mean any" is the mean over matches of the frames with an offside-breaking error. Like Experiment 4's rules, these were designed with all six matches in view.

### Context from the clip (tried; one idea kept, as a per-frame check)

An incident is one frame of a video, so the frames around it could be detected too. On GSR each test frame was given the frames of its clip within ±6 s (13 frames at one per second), and several ways of using them were tried:

| variant | mean any | referees labelled goalkeeper |
|---|---|---|
| network alone | 30.9% | 108 |
| per-frame kit check (Experiment 4) | 28.2% | 292 |
| kit clusters over the clip: two most frequent kits are teams, the other kits goalkeeper or referee by the network's votes pooled over all their appearances | 36.9% | 257 |
| the same, with fragments joining a team only when their votes agree | 31.7% | 249 |
| per-frame rules, goalkeeper or referee decided by votes of the same kit pooled over the clip | 28.1% | 247 |
| odd-kit rule only when the network sees a referee in under half the clip's frames | 24.8% | 82 |
| **odd-kit rule only when the network sees no referee in this frame** | **24.9%** | 72 |

The last two rows both use position, introduced below.

**Why clusters over a clip did not help.** A team's kit splits into several clusters under sun and shade, and a fragment voted "player" was taken for an official. In match 8 a referee's kit lay close to a team's kit and was merged into the team. A cluster's error repeats in every frame of the clip, whereas a single frame's error stays in that frame.

**What did help** was learning when the odd-kit rule should act. In the four matches where the network gets roles right, it flipped 103 players, 46 goalkeepers and 1 referee: almost all its flips were mistakes. In matches 3 and 11 it flipped 580 referees. What distinguishes the two cases is whether the network sees the referee at all. In the good matches it confidently labels a referee in 73–91% of frames; in match 11, where it calls the referee a player, in 29%.

Checking this in the clip and checking it in the frame give the same result (24.8% against 24.9%). The per-frame check is used, so no extra frames are decoded or detected. Tracking people through the clip was not attempted: the network's role errors are the same frame after frame (a kit, not a moment, fools it), so voting along a track would repeat them.

### Pitch position decides goalkeeper or referee

Among the people the odd-kit rule flips (six matches), measured cues for goalkeeper against referee:

| cue | goalkeepers | referees |
|---|---|---|
| feet in a penalty area (GSR's annotated positions) | 91.5% | 2.8% |
| network scores goalkeeper above referee, this frame | 91% | 32% |
| the same, pooled over the clip's frames | 87% | 25% |
| another confident goalkeeper in the frame | 4% | 23% |

Of all the people the network itself labels goalkeeper, 104 referees and 24 goalkeepers stood more than 8 m outside both penalty areas. Of those within 8 m, 3 were referees and 1,264 goalkeepers.

### Adopted rules (`roles.py`)

- **The odd-kit rule acts only when no one in the frame is a referee** with a score of at least 0.5 (after the team-kit rule).
- **With a calibration, the odd-kit rule decides goalkeeper or referee by position:** a goalkeeper if the person's feet are within 2 m of a penalty area, else a referee. Without a calibration, the network's two scores decide, as before.
- **Keeper position (calibrated frames only):** a goalkeeper in an odd kit standing more than 8 m outside both penalty areas is a referee.

The app passes the incident's calibration, when it has one of the same frame, to the detector (`calibration_updated_at` in `detections.json`). GSR has no calibration per frame. For the benchmark (`evaluation roles --positions`), a homography is fitted per frame to the annotated people's feet and their annotated pitch positions (RANSAC, 1 m; median error 0.1 m).

### Result (same detector; thresholds chosen on `valid` with positions)

| `test` match | with a calibration | without | Experiment 4 | original pipeline |
|---|---|---|---|---|
| 7 | 4.8% | 4.8% | 7.9% | 10.8% |
| 8 | 4.7% | 4.0% | 6.3% | 15.3% |
| 11 | **33.8%** | 55.2% | 46.9% | 71.4% |
| all | **13.1%** | 18.9% | 18.4% | 29.9% |
| referees labelled goalkeeper | **42** | 161 | 169 | 76 |
| referees labelled player | 81 | 81 | 33 | 229 |

These are frames with an official shown as a player, a player shown as an official, or someone shown twice. Referee F1 is 83.5 with a calibration and 80.2 without.

Referees labelled players rose from 33 to 81, because the odd-kit rule now waits while the network sees another official. Referees counted as players or goalkeepers together fell from 202 to 123.

On `valid`, with positions, frames with an error are 39.5%, against 38.9% for Experiment 4. Match 2 is 6.1% (5.0%), match 3 93.7% (94.1%) and match 5 11.2% (10.0%). The keeper-position check turns a few goalkeepers standing outside their area into referees.

## Correcting a role by hand

The kit check cannot fix everything, and an offside decision rests on a few people near the line. In the **Player detection** view:

- **Click a person** on the frame. A small menu opens with Player, Goalkeeper, Referee and Other person.
- **Pick one.** That is the whole correction: no box is drawn. A person the detector found only with a low score is picked too: the click finds every kept detection, shown or not. Correcting one shows it.
- **Back to automatic** undoes it.

When boxes overlap, the click picks the smallest box under the pointer: the person in front.

**What is stored.** The correction is saved in `detections.json`: the detection's `class_name` becomes the chosen role, `source` becomes `corrected`, and `automatic_class` keeps the system's role. Anything reading the file therefore sees the final roles. The debug image marks corrected roles.

**Detecting again** replaces the detections. Each correction moves to the new detection whose box overlaps its old box by IoU 0.5 or more; any that match nothing are dropped, with a warning.

**API:** `PUT /api/incidents/{id}/detection/detections/{detection_id}/role` with `{"class_name": "referee"}`, and `DELETE` on the same path.

## Experiment 6: retraining with kit recolouring and six matches

**Why.** The detector was trained on GSR `train`, which is three matches, so it saw three referee kits. It learned absolute colours ("black or yellow means referee"). The rules of Experiments 4–5 work around that after the fact; this experiment removes the cause.

**Changes** (`train.py`):

- **Kit recolouring** (`--recolour 0.6`). In 60% of training frames, every kit identity gets its own random recolouring: each team's players, each team's goalkeeper, the referees, and anyone else alone. The recolouring is a hue shift and a saturation change, sometimes also a tint of a white, grey or black kit, or a light/dark swap. It is applied to the non-grass, non-skin pixels of their boxes.
  - Absolute colour stops being a cue; "who wears the same kit as whom" stays true.
  - The grass test here is tighter than the kit descriptor's (6 hue steps instead of 10), so yellow kits, close to grass green, are recoloured too.
- **Six matches** (`--extra-split valid --holdout-every 4`). Training uses `train` and `valid` (matches 1–6), except every 4th `valid` clip: 15 clips, 450 frames at one per second, from all three `valid` matches. Those held-out clips choose the epoch and the display thresholds. They come from training matches, so they are optimistic; the real measurement is `test` (matches 7, 8, 11), whose kits the network never saw.
- **Schedule.** Every 15th frame (5,000 frames an epoch), 5 epochs, other settings as in Experiment 2. An epoch took about 45 minutes on the Arc 130V.
- **Checkpoint.** The same rule as before, fixed in advance: the best mean AP50 of player, goalkeeper, referee and ball on the held-out clips. It kept epoch 3.

| epoch | player | goalkeeper | referee | ball | mean |
|---|---|---|---|---|---|
| 1 | 93.8 | 88.7 | 87.6 | 31.4 | 0.753 |
| 2 | 95.3 | 91.7 | 90.8 | 37.7 | 0.789 |
| **3 (kept)** | 96.5 | 94.9 | 92.1 | 38.7 | **0.806** |
| 4 | 96.6 | 96.6 | 91.1 | 37.4 | 0.804 |
| 5 | 96.8 | 94.9 | 91.1 | 38.6 | 0.804 |

Weights: `models/rf_detr/rf-detr-roles-v2.pth`. The first detector's weights are kept.

### Result on `test` (unseen matches)

**AP50, which does not depend on thresholds:**

| | people | player | goalkeeper | referee | ball |
|---|---|---|---|---|---|
| first detector | 94.2 | 94.2 | 85.8 | 71.7 | 37.9 |
| **retrained** | **95.2** | **95.2** | **88.0** | **91.8** | **40.2** |

**Offside-breaking errors per match.** The retrained detector uses duplicate merging only, with thresholds chosen on the held-out `valid` clips (`evaluation roles`):

| `test` match | original pipeline | first detector, kit check, calibration (Exp. 5) | **retrained** |
|---|---|---|---|
| 7 | 10.8% | 4.8% | **1.9%** |
| 8 | 15.3% | 4.7% | 5.8% |
| 11 | 71.4% | 33.8% | **6.2%** |
| all | 29.9% | 13.1% | **4.6%** |
| referees labelled player / goalkeeper | 229 / 76 | 81 / 42 | **9 / 0** |
| referee F1 | 78.1 | 83.5 | **90.5** |

What remains is mostly duplicates (3.2% of frames; match 8: 3.9%).

**The kit check no longer helps.** With the retrained detector:

| configuration | any | players lost |
|---|---|---|
| merging only | 4.6% | 0.3% |
| kit check with positions | 5.0% | 0.7% |
| kit check without positions | 5.0% | 0.9% |

On an incident frame it turned a player cut off by the frame edge (his kit only half visible) into a goalkeeper. So each model's record now says whether the app applies the kit check: `kit_check` in `rf-detr-roles-v2.json` is `false`, in `rf-detr-roles.json` `true`. It is set when the thresholds are stored from a report post-processed by `evaluation roles`.

The app now prefers the retrained detector when installed (`ROLE_CHECKPOINTS`). The incident frame that prompted this work comes out right with no rules at all:
- referee in white: "referee 0.63";
- assistant: "referee 0.76";
- goalkeeper: once, "goalkeeper 0.64".

**Duplicate merging, checked again.** At IoU 0.5 instead of 0.6, duplicates on `test` fall from 3.2% to 1.4% of frames, but people recall falls from 94.5% to 94.0%. That is about 100 people merged into a neighbour, against 30 fewer duplicates. A missed defender breaks an offside decision too (the offside counts above do not include missed people), so 0.6 stays.

**Caveats:**
- Recolouring and the extra matches were not tried separately: each run takes about four hours.
- `test` was already used to design the kit rules and the descriptor, but not to train or select this detector.
- All GSR matches are from a few European leagues in wide broadcast views.

## Remaining problems

- **Duplicates.** Two detections of one person whose boxes overlap less than IoU 0.6 (often a partial box) still appear in 3% of `test` frames with the retrained detector. Merging more aggressively merges real neighbours (see Experiment 6).
- **Missed people.** The app now suggests who is missing, from a closer look at the incident frame and from the tracks: [missed-players.md](missed-players.md). What follows is without them. Recall for people under 5% of the frame height is about 60–68%. A missed defender breaks an offside decision as much as a wrong role does. The offside counts here do not include missed people; people recall is reported beside them.
- **Kits and leagues GSR does not have.** Six training matches is still few. On footage unlike GSR's, the first detector's failure (a whole team or a referee labelled by colour) may come back. The kit check can be turned on for any model: `RFDetrSettings(kit_check=DEFAULT_KIT_CHECK)`, or `role_settings(use_kit_check=True)`.
- **People off the pitch.** Stewards and staff behind the boards are sometimes shown as players, at low scores. One click marks them "other person".

The next steps, if needed:

- detect the frames around an incident and track people, to vote on roles over time and catch duplicates that move apart;
- train with more matches and views;
- with a calibration, mark people far outside the pitch as "other person".

## Known failures and limits

- **Roles from one frame.** With the first detector, a team whose kit looks like a referee's (yellow, black) can be labelled referees, and a referee in a common team colour (white especially) a player. The kit check corrects some of this, not all. The retrained detector makes these errors far less often on unseen GSR matches (Experiment 6). See [Remaining problems](#remaining-problems).
- **Kit check needs both teams in view.** The odd-kit rule acts only when two team kits are found (three or more people each); in a close-up the network's roles stand.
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
# Retrained detector: train (about 4 hours), benchmark, choose thresholds on the held-out valid clips, then test
uv run --no-sync python -m backend.vision.detection.train --epochs 5 --step 15 --batch 2 --accumulate 4 --recolour 0.6 --extra-split valid --holdout-every 4 --out models/rf_detr/rf-detr-roles-v2.pth
uv run --no-sync python -m backend.vision.evaluation detection --split valid --variant RFDETRMedium --weights models/rf_detr/rf-detr-roles-v2.pth --shape 544 960 --report data/reports/detection-roles-v2-valid.json
uv run --no-sync python -m backend.vision.evaluation detection --split test --variant RFDETRMedium --weights models/rf_detr/rf-detr-roles-v2.pth --shape 544 960 --report data/reports/detection-roles-v2-test.json
uv run --no-sync python -m backend.vision.evaluation roles --report data/reports/detection-roles-v2-valid.json --held-out-clips models/rf_detr/rf-detr-roles-v2.json --no-kit-check --out data/reports/detection-v2-merge-heldout.json
uv run --no-sync python -m backend.vision.detection.train --thresholds data/reports/detection-v2-merge-heldout.json --out models/rf_detr/rf-detr-roles-v2.pth
uv run --no-sync python -m backend.vision.evaluation roles --report data/reports/detection-roles-v2-test.json --no-kit-check --thresholds-from data/reports/detection-v2-merge-heldout.json
# First detector, duplicate merging and the kit check (with GSR positions standing in for a calibration), per match
uv run --no-sync python -m backend.vision.evaluation roles --report data/reports/detection-roles-valid.json --positions --out data/reports/detection-kitcheck2-valid.json
uv run --no-sync python -m backend.vision.detection.train --thresholds data/reports/detection-kitcheck2-valid.json
uv run --no-sync python -m backend.vision.evaluation roles --report data/reports/detection-roles-test.json --positions --thresholds-from data/reports/detection-kitcheck2-valid.json
#   ... and for frames without a calibration
uv run --no-sync python -m backend.vision.evaluation roles --report data/reports/detection-roles-test.json --thresholds-from data/reports/detection-kitcheck2-valid.json
# The old pipeline, for comparison
uv run --no-sync python -m backend.vision.evaluation roles --report data/reports/detection-roles-valid.json --no-merge --no-kit-check --role-limits referee=2,goalkeeper=2 --out data/reports/detection-baseline-valid.json
uv run --no-sync python -m backend.vision.evaluation roles --report data/reports/detection-roles-test.json --no-merge --no-kit-check --role-limits referee=2,goalkeeper=2 --thresholds-from data/reports/detection-baseline-valid.json
```

The raw reports keep every query, unmerged (`evaluation detection` runs without post-processing), so each step can be scored again from them. The rules have changed since Experiment 4, so its exact numbers come from the code of that time; the commands above give the current rules.

Reports (every prediction and annotation, so they can be scored again) are in `data/reports/detection-*.json`.
