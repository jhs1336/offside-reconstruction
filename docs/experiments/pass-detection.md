# Pass detection: every touch of the ball, and the frame it happened

**Date:** 2026-12-02
**Scope:** find every moment a player touches the ball in a whole video, or a stretch of it the user picks, before any incident exists. List the touches in time order, each with its contact frame, how likely it is a real touch, and who touched it with what. The user steps through the frames around one and creates an incident at the frame they choose. The system suggests; the user decides the frame.
**Code:**
- [`backend/vision/passes`](../../backend/vision/passes):
  - `trajectory.py`: breaks in the ball's detected path (Approach A);
  - `interaction.py`: the players' feet and heads at a break (Approach B);
  - `spotter.py`: the ball-action spotter, T-DEED (Approach C), vendored in [`third_party/tdeed`](../../third_party/tdeed) (GPL-3.0);
  - `scoring.py`: the touch model, pass or touch, the contact-frame rule;
  - `touches.py`: A, B, C and scoring together (`find_touches`);
  - `pipeline.py`: the chunked scan of a stretch of video;
  - `labels.py`: the hand-labelled contacts (ground truth);
  - `models.py`: `TouchRecord`, `ScanChunk`.
- Ball tracker: `ball/tracker.py` now flags the detections its kick rule took (`BallTrackPoint.kick`), and `ball/pipeline.py` stores each frame's camera motion and cut flag (`BallFrameDetections.camera`, `.cut`).
- Evaluation:
  - [`evaluation/pass_detection_benchmark.py`](../../backend/vision/evaluation/pass_detection_benchmark.py): the `evaluation pass-detection` command;
  - `evaluation/pass_cache.py`: the people's keypoints in every cached GSR frame.
- API:
  - [`backend/api/pass_scan.py`](../../backend/api/pass_scan.py), `pass_scan_models.py`, `video_store.py`: scans stored under `data/videos/<video_id>/pass_scans/`;
  - `backend/api/contact_labels.py`: the labelling tool's routes;
  - `incident_models.py`: `CandidateRecord`, the touch an incident was made from.
- UI:
  - **Frame selection** tab: the "Find passes" panel (`apps/web/src/passes/`), the touch strip under the timeline, the suggested contact drawn on the frame;
  - **Contact labels** tab: `apps/web/src/labels/`.

**Status:** implemented and tested. **First measurements (2026-12-03)** on the first three labelled `valid` clips (32 contacts) are below ("Results on the first labels"). The touch models are now fitted on those three clips. Three clips is little: the numbers will move as more are labelled, and `test` is not yet scored.

## What the user sees

1. In **Frame selection**, load a video. In **Find passes**, set a start and end on the frames (or tick "The whole video") and press **Scan for passes**. The scan runs in the background in chunks of 30 s. Touches appear as each chunk finishes, and the scan can be stopped and resumed.
2. Every touch found is listed **in time order**, not ranked: a stretch holds many passes, and each one is a result of its own. Each shows its time, whether it looks like a **pass** (the ball left fast) or a **touch** (a dribble, a first touch), the body part and the confidence. The less likely ones (below 30%) are hidden until "Show less likely" is ticked: missing the touch that matters is worse than showing one too many. "Passes only" hides the other touches.
3. Clicking a touch (in the list or on the strip under the timeline) goes to its contact frame and selects it. The contact strip shows the frames either side. The frame shows where the ball's paths meet (a ring) and the player who most likely touched it (a box), for three frames either side.
4. The user steps to the contact frame they judge right, selects it and confirms it, then saves. The new incident records that it came from this suggestion: `selection_method: "automatic_candidate_confirmed"`, and `candidate` holds the scan, the touch, the frame suggested, its confidence and `offset_frames` (chosen minus suggested). The backend fills these from the stored scan, not from the client. This is recorded only when the frame confirmed is within 25 frames of the touch.

Picking out *the* pass the offside question is about is not attempted. That needs the offside reconstruction at every touch: for example, a forward pass with a team-mate beyond the second-last defender. It is a next step.

## Design

### A. Breaks in the ball's path (`trajectory.py`)

A touch changes the ball's velocity at once while its position stays continuous. So around each moment τ the **detected** ball positions are fitted two ways:

- **one path:** position quadratic in time;
- **a broken path:** quadratic before τ and after it, meeting at τ.

Only detected points count. Interpolated or predicted points are not evidence, and the tracker's smoothed positions blur the break; the detections' own centres are used.

All positions are first moved into one frame's pixels through the camera's motion between frames (the ball tracker's own estimate). No fit crosses a cut.

**Gain.** The gain is the fall in squared error from the one path to the broken one, in units of the detection noise (2.5 px). τ is searched on a half-frame grid, with 3–6 points each side within 20 frames. Peaks within 4 frames are merged.

**Curvature prior.** A free quadratic fits almost any break as a curve: a V with a gap fitted 12 points to within 58 px² in total. So the curvature has a prior of 1 g (9.81 m/s²) at the ball's distance, converted to pixels through the ball's apparent size (a ball is 0.22 m across). The fits are the most probable paths under that prior, not least squares. On synthetic paths this removed false breaks from straight and lofted balls and kept true kicks.

**Where the break is.** The moment is found on **one fixed set of points**, 4 each side plus the merging window, with **straight** paths, at a tenth of a frame. Comparing gains of different τ on different point sets put the synthetic kick 2–3 frames off. Curved paths can meet anywhere inside a gap, while straight ones meet only where they cross.

On 10 noisy synthetic kicks (noise 1.5 px), the contact time was off by:

| Case | Error (frames) | Before the localisation change |
|---|---|---|
| Ball seen at contact | ≤ 0.2 | ≤ 0.3 |
| Ball hidden for 3 frames at contact | ≤ 0.3 in 9 of 10, 1.7 in one | up to ±2 |

**Onsets.** A ball at rest, or rolling slowly at a player's feet, is often hidden by the kicker and hard to detect. Its path then starts already fast, with nothing before the touch to fit. That was the first kick-off checked by eye (SNGS-021, frame 166): the resting ball scored 0.15–0.4 at the player's feet and was never tracked.

Where a run of detections starts after at least 3 undetected frames moving at ≥ 4 px/frame, an **onset** event is made. A run seen from a shot's first frames is excluded: that ball was simply in another shot before. The onset's time is put half a frame before the first detection. Its path is extended back up to 6 frames, and the frame where it meets a foot becomes the contact frame (`touches.onset_path`). On SNGS-021 this put the kick-off at frame 166; by eye the touch is between frames 166 and 167.

**What each break carries:** contact time (continuous) and frame, contact point, gain, an F statistic, velocity in and out, change of speed and angle, speeds in m/s (through the ball's size, rough), points and gaps either side, residual, whether the tracker's kick rule fired within 2 frames, and the onset flag.

### B. Who touched it (`interaction.py`)

For every person detected in the frames either side of the contact, the pose network's keypoints (SynthPose) give the following. Keypoints are used only at confidence ≥ 0.3, lower than for ground positions, because a foot at the ball is often blurred.

- **Distance:** from the contact point to each part's nearest keypoint, in **body heights** (the person's box height), so that it does not depend on the zoom:
  - left foot: ankle, malleoli, heel, toes;
  - right foot: the same;
  - head: nose, eyes, ears.

  The rest of the body counts (box distance + 0.15 body heights) only when nearer than every named part: a ball on the chest or thigh. The nearest person within 1 body height is the likely toucher.
- **Foot motion:** the nearest foot's displacement over the frame before, with camera motion removed, and its cosine with the ball's new velocity. A kick swings the foot where the ball goes.
- **Second distance:** the next nearest person, which is small in a tackle.
- **Closest frame:** where the toucher's foot or head was nearest the *detected* ball (or an onset's extended path), within 3 frames. This is a second estimate of the contact frame, independent of the fit.

### Touch confidence, kind and contact frame (`scoring.py`)

- **Confidence:** a logistic model over the break's numbers, the interaction's and the spotter's. It is fitted on the labelled `valid` clips with `evaluation pass-detection --fit` (one entry per combination of players and spotter) and saved in `backend/vision/passes/touch_model.json` with its provenance (clips, settings, date). Where no entry is fitted, a hand-set model is used, marked "hand-set, not measured" in each scan's settings.
- **Kind:** **pass** when the ball leaves at ≥ 7 m/s (≥ 6 px/frame without a size), else **touch**. Unmeasured.
- **Contact frame:**
  - `trajectory` (the app's default): `floor(τ + 0.5)`. On the first labels it was the most often exact;
  - `spotter`: the spotter's peak when there is one within 3 frames of the break (its "any action" score at least 0.2, rising above a neighbour), else the trajectory's frame;
  - `interaction`: the closest frame instead;
  - `combined`: the closest frame when it is within one frame of the trajectory's;
  - onsets use the spotter's peak with `spotter`, else the closest frame.

  Which rule is best is to be chosen on `valid`.
- **With the spotter** (Approach C, below): three more features (its "any action" score near the break, the probability that the action sends the ball away, and how far its peak is), the **action** (PASS, CROSS, DRIVE...) shown in the list, and the kind taken from the action when its probability is at least 0.2. A spotter peak of at least 0.5 with no break within 6 frames becomes a touch of its own: the ball hidden, or not detected. Its confidence is the spotter's score times 0.25 (few were contacts on the first labels), so it is hidden by default.

### The scan (`pipeline.py`, `api/pass_scan.py`)

A scan runs in chunks of 750 frames (30 s at 25 fps), each with 50 frames of overlap either side, so no break at a chunk's edge lacks its path; only touches inside the chunk are kept. Each chunk is saved as soon as it is done, which is what makes stop and resume work. For each chunk:

1. **Cuts:** the camera-tracking scan (cheap).
2. **Ball:** detection and tracking on every frame. This is the expensive part, about 0.2 s per frame.
3. **Spotter:** the same decoded frames go to the ball-action spotter, when it can load (about 0.07 s per frame). Its scores are stored with the chunk.
4. **Breaks:** found in the ball's path.
5. **People and keypoints:** only in the frames within 4 of each break and each strong spotter peak (6 more back for an onset). There are about 30 breaks per 30 s, so roughly 270 frames at about 0.5 s each (detector and pose).
6. **Scoring:** each break becomes a touch, and each lone spotter peak.

The scan reads frames through its own reader and a 96 MiB cache, so it does not push out the frames being viewed. It shares the ball detector, the people detector and the pose network with the other jobs.

**Cost:** a rough 0.3 s per frame overall, so a 30 s stretch takes a few minutes and a 45-minute half several hours. The panel shows the estimate before starting and the time left while running. Scans of the same video are kept and listed.

## Ground truth: labelling contacts

No dataset in the project says when the ball was touched. GSR has one coarse action per clip, and "pass" is not one of its classes. So contacts are labelled by hand in the **Contact labels** tab, on the GSR clips whose ball candidates and detections are already cached:

- `valid`: 15 held-out clips of 750 frames each, for tuning;
- `test`: about 16 of the 49 clips (first 375 frames each), scored once at the end.

Labels are stored in `data/labels/contacts/gsr/<split>/<clip>.json`.

**Convention** (`labels.py`):

- **A contact** is every time a player plays or touches the ball: a pass, shot, cross, dribbling touch, first touch, header, block or deflection off the body, a keeper's save or catch, or a throw-in. A bounce off the ground or post is not a contact.
- **Which frame ("frame 2"):** the frame the offside line would be drawn on: the one where the foot or head is on the ball, between the frame before the kick (foot arriving) and the frame after (ball gone). If several frames show it on the ball (a push, a trap), the middle one (of two, the earlier). If none shows it (the touch fell between frames, or was hidden), the frame nearest the moment of contact; then "seen" is unticked. This replaced an earlier "first frame showing contact" rule before any clip was labelled; for a kick, which lasts about 10 ms against 40 ms between frames, the two are usually the same frame.
- **Body part:** foot, head, body, hand or unknown.
- **Unsure:** tick it when unsure it was a touch, or unsure of the frame to within one. Unsure contacts are left out of the scores; a detection there is neither right nor wrong.
- **Toucher:** click the player who touched the ball, giving their GSR track ID.
- **Complete:** tick "every contact is labelled" when done. Only complete clips are scored, because an unlabelled touch would count as a false detection.

The tab shows GSR's own boxes and ball, and the annotated ball's path over the 15 frames before (solid) and after (dashed).

**Suggestions, to check rather than hunt.** The detector's touches for each clip are shown as blue marks on the clip's bar (faint: below the display threshold), and the status line says what is suggested near the current frame and how far away. They are written by:

```
uv run --no-sync python -m backend.vision.evaluation pass-detection --split valid --suggest
```

into `data/labels/contacts/gsr-suggestions/<split>/<clip>.json` (they are not labels). Suggestions are often a frame or two off, so the labeller steps to frame 2 and marks it there; a label within 3 frames takes the suggestion up. X dismisses one that is not a touch, and the dismissal is saved. They start hidden on `test` clips, so that the clips the detector is scored on are labelled without its hints; on `valid` they are shown, and a box hides them.

**Frames looked at** are recorded (`seen`), and the clip list shows the share. Ticking "complete" with frames never looked at shows a warning, because a touch there would count as missed or invented.

**Keys:**

| Key | Action |
|---|---|
| ← → | step one frame (Shift: five) |
| Space | play or pause |
| F / H / B / G / U | mark foot / head / body / hand / unknown |
| X or Delete | remove the contact here, or dismiss the suggestion near here |
| S | toggle sure / unsure |
| V | toggle seen / between frames |
| N / P | next / previous contact or suggestion |

## Method

```
uv run --no-sync python -m backend.vision.evaluation.pass_cache --split valid    # keypoints, ~0.26 s/frame
uv run --no-sync python -m backend.vision.evaluation pass-detection --split valid [--ball tracker|truth]
    [--stage a|ab|s] [--spotter] [--rule trajectory|interaction|combined|spotter] [--tolerance 2] [--settings K=V,...]
    [--sweep "min_gain=4,6,8;noise_px=2,3"] [--fit] [--dump FILE] [--report FILE]
```

**Inputs:**

- **Ball** (`--ball tracker`): the ball tracker replayed on the heatmap detector's cached candidates (`data/reports/ball/cache-f3`), as the app runs it.
- **People** (`--stage ab`): the cached detections, duplicates merged, with keypoints from `pass_cache`, tracked by BoT-SORT on the same detections. The app's tracker also refines by appearance; the scan itself does not track people and matches them between frames by box overlap.

**Matching:** a touch matches a labelled contact within 2 frames, one to one, nearest first. Unsure labels are left out.

**Reported:**

- recall and precision at the display threshold, and over thresholds;
- frame error: exact, within one, early or late, separately for touches seen and touches between frames, and by where the frame came from (trajectory, onset, the toucher's foot) and by kind. A mean that is steadily early or late is a bias `frame_offset` or the rule can take out;
- the false touches by cause: the tracker's ball was more than 3 ball sizes off GSR's within 2 frames ("tracker error"), GSR had no ball there ("no ball"), no foot or head was near ("nobody near"), or something else;
- recall by body part;
- precision of the touches called passes;
- how often the toucher is the labelled player (box IoU ≥ 0.5 with their GSR box).

**`--ball truth` is a weak oracle.** It was meant to separate the ball tracker's errors from the contact logic's, using the annotated ball in every frame. But **GSR's annotated ball lags the real one around kicks**. At the SNGS-021 kick-off, the annotation is at x = 1038 in frame 169 while the ball (and its detection) is at 1058. The annotated path also bends at frame 169, where the real ball was kicked at 166–167. GSR's ball boxes look interpolated between keyframes. So breaks on the annotated ball come late, and the hand labels, not GSR's ball, are the truth for timing.

## Results so far (unlabelled)

| What was checked | Result |
|---|---|
| Synthetic paths (`tests/unit/test_passes.py`) | Kicks, kicks hidden at contact, kicks under a panning camera, two touches, onsets: found within 0.5 frames (1 for hidden). Straight and lofted balls: no break. Cuts: no fit across. |
| GSR `valid`, trajectory only (`--unlabelled`) | 13–35 breaks per 30 s clip on our ball track; 19–38 on the annotated ball. The run takes 35 s for 15 clips. |
| SNGS-021 with keypoints | 29 breaks. The kick-off at frame 166 (onset) and the touch at 244 match the frames by eye; the rest are not yet checked. The output includes passes by a foot (e.g. 204, 296, 671), head contacts (300, 495, 650), dribbling touches, two breaks with nobody near, and several "body" contacts. These are to be judged against labels. |
| Pose cache | 229–261 ms per frame on the Arc GPU (fp16); 15 `valid` clips built, `test` not yet. |
| The app's scan, real models, `chelsea_60s.mkv` frames 250–999 (30 s) | 255 s (0.34 s per frame: ball on all 750 frames, people on 147). 16 touches, 14 shown. An incident made from one recorded its candidate. **One false touch checked by eye:** frame 806 is a close-up of a player with no ball in view, scored a 100% pass. The ball detector's candidates in close-ups are not the ball, and the hand-set model trusts any big break. |

## Results on the first labels (2026-12-03)

Three `valid` clips labelled by the user (SNGS-021, 025, 029: 32 sure contacts, every touch including dribbles), matched within 2 frames. Reports in `data/reports/passes/round3/`.

**Before fitting** (the hand-set model, threshold 0.3):

| Run | Shown | Precision | Recall | Exact frame | Within 1 | Mean error |
|---|---|---|---|---|---|---|
| Ball path alone (`--stage a`) | 75 | 0.36 | 0.84 | 74% | 96% | +0.15 |
| Ball path + feet (`ab`) | 73 | 0.38 | 0.88 | 68% | 96% | +0.14 |
| `ab`, frame from the feet (`interaction`) | 73 | 0.37 | 0.84 | 63% | 96% | −0.04 |
| `ab`, `combined` | 73 | 0.38 | 0.88 | 68% | 96% | +0.21 |
| Spotter alone (`s`, its peaks) | 37 | 0.43 | 0.50 | 31% | 75% | +0.81 |
| `ab` + spotter, ball-path frame | 75 | 0.39 | 0.91 | 66% | 97% | +0.17 |
| `ab` + spotter, spotter's frame | 74 | 0.30 | 0.69 | 36% | 82% | +0.64 |

- **The frame:** the ball path's is exact for about 70% of touches and within one frame for 96%, with no early bias (+0.14 frames on average; the user had seen touches early). The spotter's peak is late by a median of one frame, spread from −1 to +3, so a fixed shift would not fix it. The scan keeps the ball path's frame (`rule="trajectory"`).
- **False touches** are almost all "other": the ball was where GSR has it and someone was near. That is the part a fitted model can fix.
- **The spotter's own touches** (peaks with no break near): 1 of 6 was a contact, so their confidence is scaled by 0.25 and they are hidden by default.

**Fitting** (leave one clip out: fit on two, score the third, pooled):

| Model | AUC | Best F1 | Precision at recall 0.8 |
|---|---|---|---|
| Ball path + feet | 0.92 | 0.73 | 0.55 |
| Ball path + feet + spotter | 0.96 | 0.79 | 0.70 |
| Spotter's features alone | 0.89 | 0.70 | 0.60 |

So the spotter earns its place as evidence for the touch model. All four models (with and without players, with and without the spotter) are now fitted on the three clips and saved in `touch_model.json`. With them, the suggestions shown per `valid` clip fell from about 25 to about 10.

**The app, re-scanning `leicester_60s.mkv` frames 196–360** with every model: 14 touches, **4 shown** (before: 13, nearly all shown). These are passes at 245 and 326, and touches at 281 and 346. The rest, including the doubtful "body" touches, are hidden under "Show less likely". The spotter is quiet on this video (0.1–0.2 near the touches).

## Approach C: action recognition

**What exists:**

- **SoccerNet Ball Action Spotting (SN-BAS).**
  - **2023:** frame-timed PASS and DRIVE events in English Premier League broadcasts.
  - **2024:** 12 classes, including PASS, DRIVE, HEADER, HIGH PASS, CROSS, THROW IN, SHOT and BALL PLAYER BLOCK.
  - **Access:** the data is gated on Hugging Face ([SN-BAS-2023](https://huggingface.co/datasets/SoccerNet/SN-BAS-2023)) and needs an access request. That is your step if we want it.
- **T-DEED** ([arturxe2/T-DEED](https://github.com/arturxe2/T-DEED)), a temporal-discriminability encoder-decoder for precise event spotting. It won the SoccerNet 2024 Ball Action Spotting challenge ([results](https://arxiv.org/pdf/2409.10587)). **Its checkpoints are published** (a Google Drive folder linked from the README), including `SoccerNetBall_challenge1` (RegNetY-002 with gated shift, 12.3 M parameters, 50 MB) for the 12 SN-BAS 2024 classes. An earlier version of this page said no weights could be confirmed; that was wrong. The code is GPL-3.0.
- **Player-centric ball-action spotting (FOOTPASS, SoccerNet 2026)** ([paper](https://arxiv.org/pdf/2606.09679)): spotting *who* played the ball as well as when.

**What it is not:** a frame-exact detector on its own. Its benchmark tolerance is about a second, it knows nothing of the ball track or the players, and the checkpoint was trained on every second frame. DRIVE (carrying the ball) covers dribbling touches and BALL PLAYER BLOCK deflections, so its classes do span most touches.

### C. The ball-action spotter (`spotter.py`)

After a spike, T-DEED's `SoccerNetBall_challenge1` is part of the scan, **as evidence for the touch model, not for the frame**. The user first judged its frames better by eye, but that judgement rested on scores I had computed wrongly (below). On the first labels its frames were the worse (results below).

- **Code:** only its inference code is vendored, in `third_party/tdeed` (GPL-3.0, with BSD-3 parts from E2E-Spot), changed to run on any device. Each changed file says so at its top:
  - a CUDA tensor in the gated shift;
  - a `.cuda()` call;
  - CUDA autocast;
  - relative imports;
  - no ImageNet download.
- **Optional:** it needs the `spotter` extra (`timm==1.0.3`, pinned because the checkpoint's weights are named after that version's modules) and the checkpoint. Without either, a scan runs without it and says why in its warnings. `uv run --no-sync python -m backend.vision.passes.spotter --check` says whether it can run.
- **Removable:** deleting `third_party/tdeed` leaves the spotter unavailable and breaks nothing else. `spotter.py` holds the action names itself and imports T-DEED only when loading.
- **The checkpoint:** published by the T-DEED authors (Google Drive, linked from their README). It goes at `models/spotter/SoccerNetBall_challenge1/checkpoint_best.pt`:

  ```
  uvx gdown --folder "https://drive.google.com/drive/folders/1sxZalU_hCwL8ITZCU9VqSWE8dB94lJty" -O tdeed-checkpoints
  # then copy tdeed-checkpoints/SoccerNetBall/SoccerNetBall_challenge1/checkpoint_best.pt
  # to models/spotter/SoccerNetBall_challenge1/checkpoint_best.pt
  ```

- **Every frame, from two phases.** The model is run on the even frames and on the odd frames, and the two are interleaved, so every frame gets a score and a peak can fall on any frame. As shipped (one phase), its events could only land on every second frame. Within a phase, windows of 100 model frames start every 25, and the last is aligned to the end; a frame's scores are the mean over its windows. On the even frames of `leicester_60s.mkv` this matches the spike to 7×10⁻⁸.
- **Streaming:** a chunk's frames at 796×448 would be 900 MB, so each phase keeps only its last 100 frames (about 210 MB) and runs a window as soon as one is full.
- **Cost:** 0.074 s per frame for both phases on the Arc GPU (1670 frames in 123 s), against the scan's 0.34 s.

**A mistake, corrected.** The "any action" score was first computed as 1 − background. T-DEED moves each frame's prediction by its predicted offset and keeps the highest, so a frame no prediction lands on is all zeros, background included, and scored 1. The spike's numbers (its Leicester peaks, and a dribble at 0.35–0.48) were wrong for that reason. The score is now the actions' probabilities summed: on SNGS-021 its median is 0.07 and its peaks fall near the labels (168 against a label at 167, 196 against 194, 246 against 242, 671 against 671).

By eye, Leicester frames 304–328 are one player dribbling with the camera following; the ball-path touches at 314, 318 and 326 there look like real dribbling touches, called "body" because the feet are small.

**Measured** on the first labels: see the results below.

**Licence.** The project is AGPL-3.0, which may include GPL-3.0 code (GPLv3 §13). The weights have no licence stated by their authors and were trained on SoccerNet data, which comes under SoccerNet's terms; this project's own GSR-trained models are in the same position. This is not legal advice.

**Where else it could help:**

- As a **proposer** over a whole half: at 0.074 s a frame it could pick windows, and the ball-and-feet detector run only there. That would cut the hours of a whole-video scan.
- **SN-BAS's labels:** frame-timed actions on broadcast video, with no hand labelling. They would be a second test set once access is granted (a loader in `evaluation`, the scan run on those videos).

## Next steps

1. **Label** 5 `valid` clips in the Contact labels tab, with the suggestions; then the other 10, then about 16 `test` clips (suggestions hidden). Optionally relabel one clip later with suggestions hidden, to measure the labeller's own ±1-frame consistency: the floor for the detector.
2. **Tune on `valid`:**
   - the frame bias first: sweep `frame_offset` (0.5–1.5) and the rule (`--rule`), reading the signed error by source;
   - `min_gain`, `noise_px`, `curvature_g`, onset thresholds (`--sweep`);
   - fit the touch model (`--fit`); choose the display threshold as the highest that keeps pass recall at 95% or more, and the pass speed;
   - measure the spotter: alone, added, and its frame rule against the trajectory's; fit the model with its features.
3. **Score `test` once.**
4. **SN-BAS:** request access, add a loader, and use it as a second test set.
5. **Close-ups:** skip or down-weight shots where the people are huge or the ball's apparent size is implausible, if the fitted model does not already reject them.
6. **Later:** pick out the pass that matters for offside, using the reconstruction at each touch.
