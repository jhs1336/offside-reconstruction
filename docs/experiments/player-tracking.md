# Multi-object tracking of the people: ByteTrack and BoT-SORT

**Date:** 2026-11-26
**Scope:** follow every person through the frames around an incident. Detection ([player-detection.md](player-detection.md)) finds the people in one frame. Tracking decides which detections in successive frames are the same person, and gives each person one ID for as long as they can be followed. Every observation (track ID, detection, timestamp) is stored. The ball is not tracked here.
**Code:**
- [`backend/vision/tracking`](../../backend/vision/tracking):
  - `trackers.py`: ByteTrack and BoT-SORT, one association loop with BoT-SORT's changes as settings;
  - `kalman.py`: the two Kalman filters;
  - `matching.py`: costs and the assignment;
  - `gmc.py`: the camera's motion between frames;
  - `models.py`: observations and tracks;
  - `pipeline.py`: detector and tracker over video frames;
  - `overlay.py`, `__main__.py`: debug drawing and the command line.
- [`backend/vision/evaluation`](../../backend/vision/evaluation):
  - `tracking_cache.py`: detections of every GSR frame, cached;
  - `tracking_metrics.py`: HOTA, MOTA and IDF1;
  - `player_tracking_benchmark.py`: the `player-tracking` command.
- API: [`backend/api/player_tracking.py`](../../backend/api/player_tracking.py), `player_tracking_models.py`.
- UI: `apps/web/src/video/PlayerTrackPanel.tsx`, `PlayerTrackOverlay.tsx`, in the **Frame sequence** view.

**Status:** implemented and tested.

- **BoT-SORT is the app's default.** On three unseen GSR matches (`test`, scored once), tuned BoT-SORT reaches HOTA 69.2 and IDF1 83.9 with 902 identity switches. Tuned ByteTrack reaches HOTA 67.3 and IDF1 80.8 with 1314. BoT-SORT is ahead in each of the three matches.
- **Camera-motion compensation is the whole difference.** ByteTrack with BoT-SORT's camera-motion compensation scores as BoT-SORT does (HOTA 68.9 on `test`). BoT-SORT's other change, a Kalman state with the box width, adds nothing here.
- **Remaining errors are occlusions.** A track that jumps from one player to another usually jumps between the two teams: 938 such jumps on `test` against 373 within a team. Each happens where two players overlap and one box covers both. Kit colour cannot separate them, because the box's colours are a mix of both kits ([Experiment 3](#experiment-3-kit-colour-as-appearance)).

## Question

The trackers must keep an attacker's and a defender's identities apart through the second or so around a pass, while the camera pans and players cross. Two trackers are compared:

- **ByteTrack** (Zhang et al., 2022);
- **BoT-SORT** (Aharon et al., 2022): ByteTrack plus camera-motion compensation, a different Kalman state and optional appearance.

The comparison uses the same detections, published settings first and then settings tuned for this detector.

## Method

Both trackers run the same steps for each frame (`trackers.py`):

1. **Detect:** the app's detector (RF-DETR, duplicates merged), people only; every role counts as one kind.
2. **Predict:** each track's Kalman filter moves it one frame on. BoT-SORT then moves every prediction by the camera's motion since the last frame.
3. **Compare:** each confident detection (score at least `high_threshold`) with each track's prediction. The cost is 1 − IoU × score, and both tracked and recently lost tracks take part.
4. **Associate:** minimum-cost assignment, no pair above `match_cost`.
5. **Second chance:** tracks still unmatched are compared with the unsure detections, by IoU alone. An occluded player scores low but is still that player.
6. **Confirm:** a track started in the last frame must match now, or it is dropped as a false start.
7. **New IDs:** each remaining detection at least `new_track_threshold` starts a track.
8. **Update:** the matched filters. A track unmatched this frame is lost. A lost track that matches again later keeps its ID.
9. **Retire:** a track lost for longer than `lost_s`. Of two tracks on one person, the younger is dropped.

**Camera motion** (`gmc.py`) follows BoT-SORT's sparse-flow method:

- corners (on a grey image at half size) are followed with Lucas-Kanade;
- a similarity (rotation, uniform zoom, translation) is fitted by RANSAC;
- corners on the previous frame's people are left out. Players carry most of the strong corners on a pitch, and they do not move with the camera.

On GSR the estimate never failed: there were 0 frames without one in 29,625 frames.

**Kalman filters** (`kalman.py`):

- ByteTrack's state is centre, aspect ratio and height.
- BoT-SORT's is centre, width and height, the form a camera-motion transform can act on directly.

**Offline result.** The tracker is fed one frame at a time, and the stored answer is every confirmed track's whole history. That includes each track's first detection, which an online tracker cannot report because a track is confirmed only in its second frame. The online answer is scored too; it is within 0.1 HOTA of the offline one throughout.

## Data and metrics

SoccerNet Game State Reconstruction labels every frame (25 fps) with a box and a track ID per person. The detector was retrained on most of `valid` ([player-detection.md](player-detection.md), Experiment 6), so the data is used as follows:

- **Selection:** the 15 `valid` clips the detector was not trained on, every frame (750 per clip). That is 11,250 frames, 176,269 annotated boxes and three matches.
- **Test:** the 49 labelled `test` clips, the first 375 frames (15 s) of each. That is 18,375 frames, 278,806 boxes and three other matches. It was scored once, with settings chosen on selection.

The detector runs once per frame and its output is cached (`tracking_cache.py`, about 0.3 s per frame on an Arc 130V). Each tracker then runs on identical detections, in about 2 ms per frame.

The metrics follow TrackEval's definitions (`tracking_metrics.py`), with box IoU as the similarity, over people of every role:

- **HOTA:** the geometric mean of detection accuracy (DetA) and association accuracy (AssA), over IoU thresholds 0.05 to 0.95.
- **IDF1:** the share of detections carrying the one ID globally assigned to their person.
- **MOTA:** dominated by detection.
- **IDSW:** an annotated person matched to a different track than before.

The detector limits DetA, which is the same for every tracker to within about 1 point. **AssA, IDF1 and IDSW are what the trackers change.**

**Track jumps** (benchmark only): a track moving from one annotated player to another, at IoU 0.5. Jumps are counted by kind:

- **same team:** between two players of one team;
- **other team:** between the two teams, which swaps an attacker and a defender (the error that matters most for offside);
- **involving a goalkeeper or official.**

GSR annotates identities across the whole 30 s clip, including a player who leaves the picture and comes back much later. A tracker retires such a track and gives a new ID, which costs AssA and IDF1. Within the ±4 s an incident needs, this matters less than the scores suggest.

## Experiment 1: published settings and BoT-SORT's three changes

Selection clips, offline, published settings (ByteTrack's MOT17 settings; BoT-SORT's without re-identification):

| Tracker | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | Jumps: same / other team / keeper or official |
|---|---|---|---|---|---|---|---|
| ByteTrack | 61.99 | 73.35 | 52.51 | 91.73 | 71.21 | 713 | 154 / 336 / 44 |
| BoT-SORT | **63.95** | 73.59 | **55.68** | 91.98 | **74.55** | **452** | 121 / 277 / 28 |
| ByteTrack + width state | 61.95 | 73.46 | 52.38 | 91.82 | 71.08 | 665 | 152 / 327 / 40 |
| ByteTrack + width state + camera motion | 64.01 | 74.15 | 55.37 | 92.57 | 74.32 | 492 | 141 / 284 / 31 |
| BoT-SORT without camera motion | 61.80 | 72.72 | 52.64 | 91.07 | 71.27 | 584 | 137 / 323 / 36 |

- **Camera motion is all of BoT-SORT's gain.** Removing it from BoT-SORT loses 2.2 HOTA. Adding it to ByteTrack gains 2.0.
- **The width state changes nothing.**
- **Broadcast cameras pan fast.** A player standing still moves tens of pixels a frame, more than a far player's box is wide. Without compensation, the prediction misses and the player gets a new ID or another player's.

Per match (HOTA, ByteTrack / BoT-SORT):

| Match | ByteTrack | BoT-SORT |
|---|---|---|
| 2 | 58.98 | 61.90 |
| 3 | 65.88 | 65.92 |
| 5 | 59.86 | 63.34 |

Match 3 has the stillest camera.

## Experiment 2: tuning for this detector

The published thresholds were set for detectors on MOT17. Each tracker was tuned on the selection clips by coordinate descent over:

- `high_threshold`: 0.3 to 0.7;
- the new-track margin above it: 0 to 0.2;
- `lost_s`: 0.5 to 5 s;
- `match_cost`: 0.7 to 0.9;
- `second_match_cost`: 0.4 to 0.6.

The objective was pooled offline HOTA, over two rounds.

| Tracker | Published HOTA | Tuned HOTA | Tuned IDF1 | Chosen settings |
|---|---|---|---|---|
| ByteTrack | 61.99 | 63.25 | 73.04 | high 0.3, new 0.5, match 0.9, second 0.4, lost 0.5 s |
| BoT-SORT | 63.95 | 64.69 | 75.34 | high 0.5, new 0.6, match 0.9, second 0.4, lost 2 s |

- **Most of the gain is the looser first match** (`match_cost` 0.9, IoU × score ≥ 0.1). Fast players and a moving camera leave predictions with little overlap.
- **Lost-track buffer.** With camera motion compensated, a lost track's prediction stays useful, so BoT-SORT keeps lost tracks for 2 s. ByteTrack does better retiring them after 0.5 s, before its uncompensated prediction drifts onto someone else.
- **Every match.** Tuning raised HOTA in each of the three selection matches for both trackers (BoT-SORT: 61.90 → 62.09, 65.92 → 67.10, 63.34 → 64.06).
- **Identity switches.** BoT-SORT's tuned settings switch IDs slightly more often (480 against 452) while keeping them longer overall (IDF1 75.3 against 74.6).

The tuned settings are `BYTETRACK_TUNED` and `BOTSORT_TUNED`, which the app uses.

## Experiment 3: kit colour as appearance

The track jumps of Experiment 1 go across teams twice as often as within a team. That suggests the kit should help: two players of different teams look different. Two uses of the kit descriptor ([player-detection.md](player-detection.md), `kit.py`) were tried with BoT-SORT:

- **As BoT-SORT's appearance cue (`appearance`):** a close pair (IoU cost at most 0.5) whose kits match (distance at most 0.25) may cost its kit distance instead, whichever is lower. The track's kit is a running average.
  - Pooled HOTA: published 64.36 (+0.4), tuned 65.17 (+0.5).
  - Per match it helps two matches and hurts the third (tuned, match 5: 64.06 → 63.32).
  - **Not adopted** (`appearance` stays off).
- **As a gate (`kit_gate`, beyond the published tracker):** a track may not take a detection whose kit differs from its own by more than the gate.
  - The gate was tried at 0.35, 0.5 and 0.65.
  - It never reduced the cross-team jumps (at 0.5: 274 against 277) and lowered HOTA (63.26).
  - **Not adopted.**

**Why not:** the jumps were examined on three clips.

- At a jump, the detection overlaps a second annotated player with a median IoU of 0.57, so one box is covering two overlapping players.
- The detection's kit differs from the track's previous detection by a median of only 0.13, so the box's colours are a mix of both kits.
- 40 of 63 cross-team jumps went back to the first player within the clip. 24 lasted 10 frames or more.

The errors happen when an attacker and a defender overlap. Box overlap cannot settle them, and nor can colour from one box.

## Held-out result (`test`, scored once)

| Tracker | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | Jumps: same / other team / keeper or official |
|---|---|---|---|---|---|---|---|
| ByteTrack (published) | 65.97 | 72.63 | 60.13 | 90.04 | 78.30 | 1495 | 447 / 1095 / 119 |
| BoT-SORT (published) | 68.63 | 72.72 | 64.93 | 90.27 | 83.44 | 802 | 353 / 890 / 85 |
| ByteTrack (tuned) | 67.34 | 72.84 | 62.46 | 90.34 | 80.78 | 1314 | 439 / 1113 / 124 |
| **BoT-SORT (tuned, the app's)** | **69.18** | 73.41 | **65.37** | 90.98 | **83.87** | 902 | 373 / 938 / 90 |
| ByteTrack + camera motion (published) | 68.90 | 73.48 | 64.78 | 91.02 | 83.13 | 909 | 364 / 924 / 84 |

Per match (HOTA, tuned ByteTrack / tuned BoT-SORT):

| Match | ByteTrack | BoT-SORT |
|---|---|---|
| 11 | 68.07 | 68.82 |
| 7 | 67.52 | 69.28 |
| 8 | 66.30 | 69.33 |

What held from selection:

- **BoT-SORT beats ByteTrack** in every match, with published and with tuned settings.
- **Camera motion is the difference** again.
- **Tuning gains are small but hold:** +0.6 HOTA for BoT-SORT and +1.4 for ByteTrack.

The tuned BoT-SORT switches IDs more often than the published one (902 against 802) while keeping them longer overall (IDF1 83.9 against 83.4). The test clips' first 15 s score higher than the selection clips' full 30 s: fewer players leave and come back within 15 s.

## In the app

- **Window:** `POST /api/incidents/{id}/player-tracks` detects and tracks every frame from `before_s` before the incident frame to `after_s` after it (default ±4 s: 201 frames at 25 fps, about a minute on an Arc 130V).
  - It runs in the background with BoT-SORT by default; ByteTrack can be chosen.
  - It uses its own copy of the detector without masks. Masks would double the time and tracking needs boxes only.
- **Stored result:** `player_tracks.json`. For every observation it holds the track ID, the frame (video frame index, PTS, seconds) and the detection as the detector gave it (box in source pixels, role, scores).
- **Track summaries:** each track also has a summary:
  - first and last frame;
  - frames in between where it was not seen;
  - mean score;
  - **a role by score-weighted vote over its observations.** One frame's role flicker (a goalkeeper called a player in one frame) does not change the person's role. The vote does not rewrite any detection.
- **Cuts:** when the incident has a camera track ([camera-tracking.md](camera-tracking.md)), its shot boundaries inside the window are cuts. The tracker starts afresh there with new IDs, since motion cannot follow a person across a cut. Without a camera track, cuts are not known in advance.
  - `reset_on_lost_motion` (off) would also start afresh wherever the camera's motion cannot be measured. On GSR that never happened, so it is untested.
- **Frame sequence view:** each frame shows every tracked person's box in a colour and number that stay with them. The panel lists the tracks in the frame on screen.

A run on a 60 s Premier League broadcast clip (`leicester_60s.mkv`, 3 s from 28 s, by the command line) followed the ten people in view through a fast pan, each for all 75 frames with no gap. They were nine outfield players and the goalkeeper. An eleventh track started when another player came into the picture. The goalkeeper's track came out `goalkeeper` by vote (53.7 against 3.6 for player) although some of its frames said player.

## Remaining problems

- **Overlapping opponents.** Most remaining identity errors happen where an attacker and a defender overlap, and they swap the two (Experiment 3). Followed up in [tracking-occlusion.md](tracking-occlusion.md): a second pass by trained appearance, and corrections by hand. Motion in the image cannot settle them, nor can colour from one shared box. Candidates:
  - re-checking identities once the two separate, by kit and by which side each comes out;
  - a motion model on the pitch (from the camera track) in place of image pixels.
- **Players who leave and come back** get a new ID. Re-identification across gaps longer than 2 s would need appearance that tells teammates apart, such as shirt numbers.
- **Roles per track.** The track's voted role is reported but not fed back into detections or the kit check.
- **No cuts without a camera track.** Without one, a cut inside the window is not handled. The camera-motion estimate never failed on GSR, so its use as a cut signal is untested.
- **The ball** is not tracked.

## Reproducing

```powershell
# Cache the detector's output (every frame of the held-out valid clips; the first 375 frames of each test clip)
uv run --no-sync python -m backend.vision.evaluation player-tracking --split valid --clips held-out --build --trackers bytetrack
uv run --no-sync python -m backend.vision.evaluation player-tracking --split test --clips all --build --frames 375 --trackers bytetrack
# Experiments 1 and 3 (published settings, BoT-SORT's changes, kit colour) on the selection clips
uv run --no-sync python -m backend.vision.evaluation player-tracking --trackers bytetrack,botsort,bytetrack+xywh,bytetrack+cmc,botsort-cmc,botsort+kit,botsort+gate --report data/reports/player-tracking-valid-published.json
# Experiment 2: tuned settings against published, per match (the sweep itself: any setting with --set KEY=VALUE)
uv run --no-sync python -m backend.vision.evaluation player-tracking --trackers bytetrack,bytetrack-tuned,botsort,botsort-tuned,botsort-tuned+kit --report data/reports/player-tracking-valid-tuned.json
# Held-out, once
uv run --no-sync python -m backend.vision.evaluation player-tracking --split test --clips all --trackers bytetrack,botsort,bytetrack-tuned,botsort-tuned,bytetrack+cmc --report data/reports/player-tracking-test.json
# A video: every observation as JSON, and each frame with its tracks drawn on
uv run --no-sync python -m backend.vision.tracking data/samples/smoke/leicester_60s.mkv --start 28 --seconds 3 --draw <dir>
```
