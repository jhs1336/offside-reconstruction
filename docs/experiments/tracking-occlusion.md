# Tracking through occlusion: overlap, motion, appearance, re-identification, and correction by hand

**Date:** 2026-12-01
**Scope:** keep each person's identity while players overlap. This follows [player-tracking.md](player-tracking.md), whose remaining errors were mostly where an attacker and a defender overlap. Five cues are tested: bounding-box overlap, motion prediction, track history, appearance embeddings and re-identification. Whatever the tracker still gets wrong, the user can now fix by hand: pick a detection in a frame and say which track it belongs to.
**Code:**
- [`backend/vision/tracking`](../../backend/vision/tracking):
  - `appearance.py`: DINOv2 crops embedder;
  - `reid_head.py`: the trained re-identification head;
  - `refine.py`: the offline second pass (split, link);
  - `trackers.py`: the online options tested here, all off by default;
  - `pipeline.py`: the second pass in the app;
  - `corrections.py`: corrections by hand.
- [`backend/vision/evaluation`](../../backend/vision/evaluation):
  - `reid_train.py`: the `reid-train` command;
  - `player_tracking_benchmark.py`: overlap episodes, windows, `--embeddings`, `--refine`, `--reid-head`, `--embed-every`;
  - `tracking_cache.py`: embeddings beside the cached detections.
- API: [`backend/api/track_corrections.py`](../../backend/api/track_corrections.py); `team_corrections.rekey_tracks`; `player_tracking.py` (the second pass, carrying corrections over).
- UI: `apps/web/src/video/TrackCorrectionSection.tsx`, `PlayerTrackOverlay.tsx`, `SequenceViewer.tsx`, in the **Frame sequence** view.

**Status:** implemented and tested; the second pass is the app's default.

- **The tracks are refined after tracking.** A re-identification head, trained on SoccerNet GSR identities, embeds every other frame's people. A second pass then joins the pieces of one person and cuts a track where its looks change at an overlap. On three unseen GSR matches (`test`, scored once), it raises HOTA from 69.18 to 70.76 and IDF1 from 83.87 to 86.70, with 848 identity switches instead of 902. On 8 s windows, the length the app tracks, HOTA goes from 73.34 to 74.10 and IDF1 from 90.56 to 91.92. Every match improves. It costs about 10 s per tracking job.
- **Motion prediction in the image does not help.** None of slowing lost tracks, growing their boxes or OC-SORT's re-update beat the tuned tracker. With the camera's motion taken out, a short occlusion is already predicted as well as it can be.
- **A general image model cannot tell teammates apart; a trained head can.** DINOv2 separates a player from a teammate no better than kit colour does: 0.63 against 0.66 (1.0 is perfect, 0.5 chance). A small head trained with a contrastive loss on GSR `train` reaches 0.85, or 0.89 averaged over 10 crops. It also separates opponents better than kit colour.
- **Appearance helps only offline.** Used in the online association, even the trained embedding adds identity switches.
- **Most jumps between players are brief.** A track that moves to another player usually stays there only 3 to 5 frames, while one box covers both, and then comes back. No cue here fixes those. While they last, the two players stand in one place, so the jump barely moves anyone's position.
- **The user can correct any detection's track.** They click a box in the frame and choose an existing track, a new track or no track, for that frame or from that frame on. "From that frame on" exchanges the rest of both tracks, so one click undoes an ID swap. Teams, keypoints and ground positions follow. Corrections can be undone and are carried over when the people are tracked again.

## Question

Where two players overlap, the tracker can:

- **swap** them (two tracks exchange people);
- let one track **jump** to the other player, so that player gets a new ID;
- **break** the hidden player's track, so they come back under a new ID.

Which of the five cues, used online (frame by frame) or offline (once all the tracks are known), reduces these errors? And, for the errors left, how can the user fix them?

## Data and metrics

The data and protocol follow [player-tracking.md](player-tracking.md):

- the cached detections of the app's detector on SoccerNet GSR;
- settings chosen on the 15 held-out `valid` clips (750 frames each; matches 2, 3 and 5);
- `test` scored once: 49 clips, first 375 frames, three other matches.

The tracker is tuned BoT-SORT (`botsort-tuned`), the app's. Its offline output is scored: each track's whole history, as the app stores it.

Besides HOTA, AssA, IDF1, identity switches (IDSW) and **jumps** (a track moving from one annotated person to another, by kind), two measures were added:

- **Overlap episodes** (`occlusion_episodes`): every time two annotated people overlap at IoU 0.3 or more. Overlaps less than 5 frames apart are joined. Episodes where both were tracked 10 frames before are counted by what their tracks were 10 frames after:
  - **kept**: both IDs are on the same people;
  - **swapped**: the two IDs exchanged people;
  - **changed**: at least one person has another ID.

  They are also counted for opponents only.
- **Windows** (`--window 200`): each clip cut into independent runs of 200 frames, the ±4 s the app tracks around an incident. Tracks break less often in a short window, so everything scores higher.

## Diagnosis: where the errors come from (`valid`)

| | HOTA | IDF1 |
|---|---|---|
| Tuned BoT-SORT | 64.69 | 75.34 |
| Perfect IDs on the same detections (oracle) | 76.1 | 97.0 |
| Tracker's tracks, pieces of one person perfectly joined | 72.76 | 92.43 |
| Tracker's tracks, cut wherever they change person | 63.61 | 72.73 |
| Both | 75.38 | 96.37 |

- **Broken tracks cost more than swaps.** Joining the pieces of each person recovers most of the gap to the oracle. Cutting tracks where they change person alone recovers nothing: each cut is a new break.
- **One box for two people.** At 326 of 467 jumps (70%), the person the track left had no box of their own in that frame: one detection covered both. In 17% of annotated people overlapping another (1,685 of 9,738), the person was not detected at all. No association can keep an identity that has no box. Duplicate merging hid only 982 of 176,269 annotated people (0.6%).

Baseline on `valid`:
- **Whole clips:** HOTA 64.69, IDF1 75.34, 480 identity switches. Jumps: 147 within a team, 286 between the teams, 34 involving officials. Overlap episodes kept, swapped, changed: 321 / 46 / 49 (opponents 193 / 25 / 33).
- **Windows:** HOTA 74.65, IDF1 93.56; overlap episodes 301 / 43 / 46.

## Experiment 1: motion prediction and bounding-box overlap, online

All changes are to `trackers.py` and all are off by default. On whole `valid` clips:

| Change | HOTA | Verdict |
|---|---|---|
| None (tuned BoT-SORT) | 64.69 | |
| Lost tracks slow down (`lost_velocity_decay` 0.97, 0.9, 0) | below 64.69 | worse |
| OC-SORT re-update of a found track (`reupdate`) | 64.70 | no change |
| Lost tracks' boxes grow 2% or 5% per frame (`lost_buffer`) | below 64.69 | worse |
| A lost track may match anywhere if its kit matches (`lost_proximity_cost`) | 65.12 | small, kit only |

Camera-motion compensation already moves each prediction with the pan. What is left of a player's motion over a short occlusion is a straight line, which the Kalman filter already gives.

## Experiment 2: kit colour and track history, online

| Change | HOTA | Notes |
|---|---|---|
| Kit as appearance (`appearance`) | 65.17 | swapped 37 (−9), but changed 57 (+8) |
| … kit updated only from boxes overlapping no other (`isolated_iou` 0.1) | 65.27 | |
| … a gallery of a track's last 30 kits, nearest one (`gallery` 30) | 64.40 | worse |
| Kit gate (no match across kits) | 63.03 | worse, as in player-tracking.md |
| Kit match cost 0.15 instead of 0.25 | 64.80 | |

None of these is clearly better, and the app keeps the tracker as it was.

## Experiment 3: the offline second pass with kit colour

`refine.py` runs once the tracks are finished, with the whole of each track known:

1. **Split.** Along a track, compare the mean looks of 10 isolated detections (overlapping no other box by IoU 0.1) before and after each point. Cut where they differ most, if by more than `split_distance`, and repeat in each part.
   - Only points where something happened (`split_events`) are considered: between the two isolated detections, the track overlapped another box or went unseen.
   - A cut is only a proposal. The two parts are joined again unless another link costs less than `keep_cost`.
2. **Link.** Every piece that ends is compared with every piece that starts within 2 s.
   - **Looks:** mean looks at the end and at the start, at most `max_link_distance` apart.
   - **Motion:** where the first piece would be by then, moved on by its own velocity and by the camera's motion. The distance to the start of the second, in box heights, is at most 1 plus 3 per second of gap, and weighs 0.1 per box height.
   - Pairs are joined by the minimum-cost assignment up to `max_link_cost`. Nothing is joined across a cut.

With kit colour (on whole clips):

| | HOTA | IDF1 |
|---|---|---|
| Tracker | 64.69 | 75.34 |
| Link only | 65.41 | 76.83 |
| … looser (0.3 looks, 0.4 cost) | 65.51 | 77.06 |
| Split anywhere, then link | 50–60 | |
| Split at events, keep cost 0.25, then link | 65.66 | 77.26 |

On windows, the best of these gives HOTA 74.89 and IDF1 94.08. Splitting wherever kit colour changes cuts far too often: one player's kit histogram varies too much from pose to pose.

## Experiment 4: appearance embeddings and a trained re-identification head

**How well does each feature separate people?** On `valid`, annotated people matched to isolated detections, 25 or more frames apart. The table gives the AUC: the chance that two crops of one person are nearer than a pair of other people (1 perfect, 0.5 chance).

| Feature | Same vs teammate, one crop | Same vs teammate, mean of 10 | Same vs opponent, one crop | Same vs opponent, mean of 10 |
|---|---|---|---|---|
| Kit colour | 0.656 | 0.679 | 0.971 | 0.976 |
| DINOv2-small, raw | 0.634 | 0.674 | 0.769 | 0.829 |
| DINOv2-small + trained head | **0.852** | **0.894** | 0.966 | **0.986** |

**The features and the head:**
- **Raw features:** DINOv2 ViT-S/14 (`facebook/dinov2-small`, self-supervised, not trained on football). Its input is a 224 × 112 crop with 5% margin; its output is the class token and the mean patch token, each normalised.
- **The head:** two layers, 768 → 256 → 128, trained on frozen features of every 5th frame of the 57 GSR `train` clips (138,449 annotated crops).
  - Each batch is 16 players of one clip, 4 crops each, at least 25 frames apart. Most of the hardest negatives are therefore teammates in the same kit.
  - 6,000 steps take about 30 s on the CPU.
  - GSR's track IDs follow one person through a clip, so they are identity labels.

**The loss matters.**
- Batch-hard triplet loss, with margin 0.3 or soft, collapsed every crop to one point: the loss stayed at the margin (0.29) or at ln 2 (0.68). In these batches the hardest teammate is often indistinguishable.
- A supervised contrastive loss (temperature 0.1) learnt.
- Its variants were within noise of one another on `valid` (same vs teammate, one crop / mean of 10):
  - 0.852 / 0.894 as chosen;
  - 0.852 / 0.894 at temperature 0.05;
  - 0.829 / 0.874 at temperature 0.2;
  - 0.846 / 0.889 with 32 players per batch;
  - 0.846 / 0.888 with a 512-wide layer;
  - 0.822 / 0.873 with 20,000 steps, slightly overfitting.

The defaults were kept.

**In the tracker (`valid`, with the head):**

| | HOTA | IDF1 | IDSW | Cross-team jumps | Overlaps kept/swapped/changed | Windows HOTA | Windows IDF1 |
|---|---|---|---|---|---|---|---|
| Tracker | 64.69 | 75.34 | 480 | 286 | 321/46/49 | 74.65 | 93.56 |
| Online appearance, cost 0.15 | 63.62 | 73.89 | 611 | 396 | 293/55/68 | 74.11 | 92.59 |
| Online appearance, cost 0.2 | 63.91 | 74.06 | 626 | 406 | 295/52/69 | 74.18 | 92.70 |
| Online gate at 0.35 | 64.73 | 75.34 | 514 | 290 | 321/44/51 | 74.61 | 93.49 |
| Link only | 65.77 | 77.73 | 438 | 288 | 330/46/40 | 74.90 | 94.11 |
| Split (0.15) and link | 65.87 | 77.83 | 439 | 289 | 331/45/40 | 74.91 | 94.12 |
| Split (0.1), keep 0.25, link | 66.02 | 77.94 | 452 | 292 | 332/44/40 | 75.00 | 94.22 |
| … embedding every 2nd frame | **66.23** | 78.12 | 454 | 287 | 333/42/41 | **75.08** | **94.34** |
| … embedding every 3rd frame | 66.18 | 78.23 | 449 | 288 | 333/43/40 | 75.05 | 94.30 |

- **Online, appearance hurts.** It lets a track take a detection farther away that looks alike. With teammates still only 85% separable, that happens to the wrong one often enough.
- **Offline, the trained head beats kit colour** on both whole clips and windows. Changing the link limits (looks 0.15 to 0.25, cost 0.3 to 0.35) moved HOTA by less than 0.1.
- **Every 2nd frame is enough.** Linking compares means over up to 10 isolated detections, so it loses nothing.

**Why splitting fixes so few jumps.** For each jump of the tracker's tracks on `valid`:

| Jumps | Count | Track stays on the other person, median | Stay 10 frames or less | Of those staying longer: looks before vs after differ by > 0.15 |
|---|---|---|---|---|
| Within a team | 166 | 5 frames | 63% | 33% of 40 |
| Between teams | 303 | 3 frames | 68% | 26% of 77 |

- Two-thirds of the jumps are excursions of a few frames while one box covers both players, after which the track comes back. The looks before and after are those of the same person, so there is nothing to split.
- Even among longer jumps, few show a clear change of looks. The jump is then often an annotated person matched to a box that covers two people, rather than the track following someone else.
- About 20 cross-team jumps on `valid` are of the kind splitting could fix.

## Held-out result (`test`, scored once)

Tuned BoT-SORT, then the chosen second pass: trained head, every 2nd frame, split at 0.1, keep cost 0.25.

| | HOTA | AssA | IDF1 | IDSW | Jumps within / between teams | Overlaps kept/swapped/changed |
|---|---|---|---|---|---|---|
| Whole clips, tracker | 69.18 | 65.37 | 83.87 | 902 | 373 / 938 | 723/167/263 |
| Whole clips, refined | **70.76** | **68.36** | **86.70** | **848** | 399 / 961 | **750/151/252** |
| Windows, tracker | 73.34 | 73.46 | 90.56 | 802 | 364 / 930 | 702/153/250 |
| Windows, refined | **74.10** | **74.98** | **91.92** | **755** | 386 / 954 | **726/142/237** |

By match, the refined tracks score higher in every one of the three, on both whole clips and windows:

| Match | Whole clips: HOTA | Whole clips: IDF1 | Windows: HOTA | Windows: IDF1 |
|---|---|---|---|---|
| 7 | 69.28 → 71.42 | 81.73 → 85.64 | 74.51 → 75.29 | 90.43 → 91.72 |
| 8 | 69.33 → 70.57 | 84.04 → 86.24 | 72.99 → 73.83 | 89.44 → 90.95 |
| 11 | 68.82 → 70.22 | 85.73 → 88.15 | 72.48 → 73.15 | 91.80 → 93.08 |

**The cost:** jumps rise by about 2.5%, for example 930 → 954 between the teams on windows. Some links join two different people. On `valid` the rise was within noise (286 → 287), so it was not seen before the test.

## In the app

- **Second pass** (`pipeline.track_frames` with `refine` and `embed`; `refine.APP_REFINE`, `APP_EMBED_EVERY = 2`).
  - During tracking, every other frame's people are embedded while the image is at hand.
  - At the end, the tracks are refined. A joined track keeps the ID of its first piece; a piece cut off and joined to nothing gets a new ID.
  - `TrackerInfo.refine` records the settings. The panel says "broken tracks joined by appearance".
  - Cost: about 10 s per ±4 s job (1,800 crops on the Intel GPU), plus 25 s to load the model on the first job.
  - Without the head file (`models/reid/reid-head.npz`, made by `reid-train`; weights are not in git), the tracks are kept as the tracker made them, with a warning.
- **Correction by hand.** In the Frame sequence view, under **People through the frames → Correct the tracks**, tick "Pick a person". People on no track are now kept (`PlayerTracking.untracked`) and drawn grey and dashed. Click a box, then choose:
  - **Belongs to** an existing track (those in the frame first), **a new track**, or **no track**.
  - **This frame on** (the default): the rest of both tracks change places, which fixes a swap or a jump in one step.
  - **This frame only.** Someone on no track always goes on the chosen track in their frame only.

  How corrections are stored and kept:
  - The record keeps the tracker's own assignment and the corrections in order. **Undo last** and **Undo all** replay the rest.
  - Teams follow the detections (`rekey_tracks`): each frame keeps its automatic team, and a team set by hand stays with the track that kept most of that track's detections.
  - Keypoints are now stored with their detection ID, and untracked people's too, so they follow. Ground positions are worked out again.
  - Tracking again remakes each correction on the detection at IoU 0.5 or more in the same frame, with the old tracker's IDs mapped to the new run's tracks (`match_tracks`). A correction that cannot be matched is dropped, with a warning.
  - On a stored real incident (22 tracks, 1,415 observations), one correction takes about 4 s, most of it working out the ground positions again.

## Remaining problems

- **One box for two people.** Most remaining errors are frames where the detector gives one box for two players. Any fix has to start in detection, for example keeping overlapping boxes, or segmentation masks.
- **Brief excursions** of a track onto the player it overlaps are not fixed. Their effect on positions is small, because the two players are within a box of each other.
- **Wrong links** add about 2.5% jumps. A stricter rule for pieces of different teams, or links that need looks on both sides (now a link with no isolated detection on one side is judged by motion alone), could be tried on `valid`; `test` has been used.
- **Teammates** are separated at 0.85–0.89 AUC, not perfectly. Shirt numbers would settle most of the rest.
- A re-keyed track's **team margin** is estimated from the tracks its detections came from, not measured again. Single frames' colours are not kept.

## Reproducing

```powershell
# Embeddings of the cached detections (DINOv2, downloaded once to models/reid/)
uv run --no-sync python -m backend.vision.evaluation player-tracking --split valid --embeddings --trackers botsort-tuned
uv run --no-sync python -m backend.vision.evaluation player-tracking --split test --clips all --embeddings --trackers botsort-tuned
# The re-identification head: cache GSR train features (about 9 min on the Intel GPU), then train (30 s)
uv run --no-sync python -m backend.vision.evaluation reid-train --build
# Experiment 3 (kit colour) and 4 (head) on the selection clips; any refine setting with --refine KEY=VALUE
uv run --no-sync python -m backend.vision.evaluation player-tracking --trackers botsort-tuned --refine feature_metric=kit max_link_distance=0.3 max_link_cost=0.4
uv run --no-sync python -m backend.vision.evaluation player-tracking --trackers botsort-tuned --reid-head models/reid/reid-head.npz --embed-every 2 --refine feature_metric=cosine split_distance=0.1 keep_cost=0.25 [--window 200]
# Online options: --set appearance=True feature_metric=cosine appearance_cost=0.15 isolated_iou=0.1 (with --reid-head)
# Held-out, once
uv run --no-sync python -m backend.vision.evaluation player-tracking --split test --clips all --trackers botsort-tuned [--window 200] --report data/reports/tracking-occlusion/test-base.json
uv run --no-sync python -m backend.vision.evaluation player-tracking --split test --clips all --trackers botsort-tuned --reid-head models/reid/reid-head.npz --embed-every 2 --refine feature_metric=cosine split_distance=0.1 keep_cost=0.25 [--window 200] --report data/reports/tracking-occlusion/test-refined.json
```
