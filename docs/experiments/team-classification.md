# Team classification by clothing colour

**Date:** 2026-11-28
**Scope:** put every detected or tracked player in one of two teams, from the colours they wear, and let the user assign or correct anyone's team. Detection ([player-detection.md](player-detection.md)) says who is a player; this says whose. Tracking ([player-tracking.md](player-tracking.md)) lets one person's colours be used over many frames.
**Code:**
- [`backend/vision/teams`](../../backend/vision/teams), a separate component:
  - `colours.py`: clothing-colour histograms (shirt and shorts, with the grass and as much background as possible left out);
  - `kmeans.py`: k-means into two clusters, with weights, fixed members and a start;
  - `classify.py`: the two kits, each person's team and margin, and the warnings;
  - `assign.py`: roles, corrections, one frame's detections, tracks;
  - `models.py`: the result (`TeamClassification`);
  - `overlay.py`, `__main__.py`: debug drawing and the command line.
- [`backend/vision/evaluation/team_benchmark.py`](../../backend/vision/evaluation/team_benchmark.py): the `teams` command.
- API: [`backend/api/teams.py`](../../backend/api/teams.py), `team_models.py`, `team_corrections.py`; the tracking job (`player_tracking.py`) classifies its tracks.
- UI: `apps/web/src/teams/`, used by the **Player detection** view (incident frame) and the **Frame sequence** view (tracks).

**Status:** implemented and tested; a first, simple method.

- **One frame.** On three unseen matches (GSR `test`, scored once) with the detector's own boxes and roles, **97.7%** of players get the right team; 98.6% of those given one. A further 2.9% of players are flagged as close calls, and those hold 60% of the wrong teams.
- **Tracks.** Two kits are fitted on every tracked frame, and each player's team is averaged along their track over a second either side. On `test` this cuts wrong teams by 21% (98.1% right). One team per whole track would be far better with perfect tracks (99.9% with the annotated identities), but it doubled the errors with the app's tracker. That tracker's identity switches between overlapping players of the two teams carry one player's team to the other.
- **Goalkeepers get no team automatically.** Their kit matches neither team. No simple rule (nearest kit, nearest team on the pitch or in the image) was right in more than 77% of frames on any split, so the user assigns them.
- **The hard cases** are overlapping players (86% right when over 30% of the box is covered, 99% otherwise) and a kit split by light: GSR match 3's yellow team, half in sun and half in shade.

## Question

Offside compares attackers with defenders, so each player's team is needed. The kits of the two teams differ by design, so colour should tell them apart without any training. The task asked for:

1. colours from the clothing region only, without the grass and as much background as possible;
2. a colour histogram per player;
3. the players clustered into two groups (k-means);
4. a team ID for each player;
5. the user able to assign or correct any team by hand.

Clothing segmentation and learned appearance embeddings are left for later. Only `colours.py` would change for them.

## Method

**Clothing pixels** (`colours.py`). For each person box:

- the **shirt** is the rows from 15% to 50% of the box height, and the **shorts** from 50% to 72%;
- **without a mask**, both regions span only the middle 60% of the box width. That leaves out most of the background between the arms and the body;
- **with a segmentation mask** (the incident frame's detections have one), only the mask's pixels count, over the whole width. A region with fewer than 30 mask pixels falls back to the box region;
- **grass** is measured in each frame and left out:
  - the grass hue is the peak of the hue histogram of the saturated pixels in the lower 60% of the frame;
  - the pixels within 10 hue steps of that peak give the grass's ranges of hue, saturation and value (2.5th to 97.5th percentiles, with a little slack);
  - a pixel inside all three ranges is grass;
  - a frame whose dominant hue is not green has no grass removed.

**Histogram.** Each region's remaining pixels are binned:

- coloured pixels (saturation and value at least 50) into 12 hues. Brightness is ignored for them, so a shirt in sun and in shade falls in the same bins;
- the rest into 4 brightness levels, black to white.

The two histograms are normalised, square-rooted and weighted 0.65 (shirt) and 0.35 (shorts). The Euclidean distance between two such features, divided by √2, is then the weighted Hellinger distance between the two colour distributions: 0 for the same, 1 for disjoint. This is the kit check's descriptor ([player-detection.md](player-detection.md), Experiment 4) with a better grass rule.

**Clustering** (`kmeans.py`, `classify.py`):

- **k-means into two kits:** Lloyd's iterations from k-means++ starts, the best of 8 restarts, with a fixed seed, so a result can be reproduced.
- **Who shapes the kits:** only confident players in clear view, with a detection score of at least 0.3 and at most 30% of the box covered by another person's box. Every player with a feature then gets the team whose kit (cluster centre) is nearer.
- **Margin:** each player's margin is (d_other − d_own) / (d_other + d_own). It is 0 when both kits are equally near, and 1 on the player's own kit.
- **Close calls:** a margin under 0.2 marks the team as a close call. It is drawn dashed and marked "?".
- **Doubtful split:** if the two kits are closer than 0.4, the split is flagged. Perhaps only one team is in view, or the teams wear similar colours.
- **Team numbering:** teams are numbered by size, with the larger as team A. When a classification is redone, the numbering agrees with the previous one.

**Roles** (`assign.py`):

- **players** (and "person" detections from a detector without roles) are clustered;
- **goalkeepers** get no team from colour (see [Goalkeepers](#goalkeepers));
- **referees and other people** get no team.

Each member records why it has no team: not a player, a goalkeeper, kit not visible, or too few players to find two kits.

**Corrections.** The user can put anyone in team A, team B or neither, including goalkeepers and referees, or send them back to automatic. In the incident frame, a hand-set player is fixed in their team while the kits are fitted again. A correction therefore also pulls the kit towards their colours, and can move other close calls. Two details matter:

- **Refitting starts from the previous teams.** Without that, moving one red player to the blue team gave a better clustering with the two cluster numbers swapped: the correction was honoured, but every other player changed team. Restarts cannot fix this, since both answers satisfy the constraint. So a redone classification starts k-means once from the previous teams, with the hand-set members moved.
- **A goalkeeper or referee put in a team by hand does not shape that team's kit.**

Corrections survive detecting or tracking again:

- they move to the new detections whose boxes overlap the old ones by IoU 0.5 or more;
- for tracks, to the new track sharing the most frames with the old one at IoU 0.5, if that is at least 3 frames and 30% of the old track.

**Tracks** (`TrackColours`, [Experiment 3](#experiment-3-pooling-along-tracks)):

- **Colours:** while tracking, every other frame's people are described.
- **Kits:** the two kits are fitted on all those observations together, so team numbers hold through the tracked window.
- **Smoothing:** each observation's kit distances are averaged along its track over 1 s either side, and the observation takes the nearer kit.
- **The track's team:** the team of most of its frames.
- **Changes of team:** a track whose team changes part-way keeps both parts, as segments. It is flagged: it is most likely an identity switch by the tracker.
- **Correction:** a track's team set by hand applies to all its frames. The kits, fitted on thousands of observations, are not refitted.

## Data and protocol

SoccerNet GSR labels every player and goalkeeper with a team (`left`/`right`). Team numbers from clustering are arbitrary. So each frame (or each tracking window) is scored under whichever pairing of clusters to teams agrees best, which is what the user sees: two kits, A and B. Only annotated players are scored. A player given no team counts as an error in "accuracy" and is left out of "accuracy among those given a team".

Boxes:

- **annotated boxes** (`--boxes gt`) measure the colours and the clustering alone;
- **detections** (`--boxes detections`) are the detector's boxes and roles from the tracking cache, with duplicates merged as in the app. A detection takes the team of the annotated person it overlaps (IoU ≥ 0.5);
- **masks** (`--boxes masks`) runs the app's detector with its segmentation masks on sampled frames.

Pooling (`--poolings`):

- **frame by frame**, every 5th frame;
- **within windows of 200 frames** (8 s, the app's ±4 s): `track`, `window` and `smooth` ([Experiment 3](#experiment-3-pooling-along-tracks)). The tracks are the annotated identities, or the app's tracker (BoT-SORT, tuned) run over each window on the cached detections.

Splits:

- choices were made on **`train`** (matches 4, 6, 9) with annotated boxes;
- they were confirmed or changed on **`valid`** (matches 2, 3, 5): all clips with annotated boxes, and the 15 clips the detector was not trained on with its own boxes;
- **`test`** (matches 7, 8, 11) was scored once with the chosen settings. Its track result led to one more choice, made on `valid` (Experiment 3), and `test` was then scored for that choice alone.

A split has only three matches, so six kits. A kit pair that defeats colour (such as navy against sky blue) may simply not be among them.

## Experiment 1: colours and grass (`train`, annotated boxes)

8,550 frames, 121,035 annotated players. "hue × light/dark" splits each hue into dark and light (value below or above 150).

| descriptor | frame by frame | one team per annotated track | match 4 (green team), frame |
|---|---|---|---|
| **hue, grass by measured range (chosen)** | 97.27% | 99.95% | 97.36% |
| hue × light/dark | 97.32% | 99.95% | 97.46% |
| RGB, 4 levels per channel | 97.33% | 99.94% | 97.49% |
| hue × light/dark, shirt only | 97.11% | 99.90% | 96.62% |
| hue × light/dark, regions 5% higher | 97.36% | 99.95% | 97.48% |
| hue × light/dark, middle 80% of the width | 97.33% | 99.90% | 97.44% |
| hue × light/dark, middle 40% of the width | 96.87% | 99.95% | 96.89% |
| hue × light/dark, no grass removal | 96.99% | 99.94% | 96.79% |
| hue × light/dark, grass by hue only | 96.32% | 99.93% | 95.54% |
| hue, grass by hue only (the kit check's descriptor) | 96.31% | 99.93% | 95.55% |

- **The grass rule matters; nothing else does here.** One team of match 4 plays in green: the grass's hue, only less saturated (saturation 60–175, against the pitch's 190–250).
  - Removing pixels by hue alone also removes those shirts. It left 1,912 players with no colour at all, against 659 with the measured range.
  - Without any grass removal, grass between the legs and around small players blurs every kit.
- **Colour spaces and regions tie** on `train`, within 0.1 point. The exceptions are a narrower crop (fewer pixels) and the shirt alone, which is worse in match 4, where the shorts tell the teams apart better.
- **Errors frame by frame** come mostly from overlapped players (12 `train` clips, final settings):

  | player | right |
  |---|---|
  | over 30% of the box covered by another person | 86% |
  | in clear view | 99% |
  | under 60 px tall | 94% |
  | over 120 px tall | 98.7% |

  At 97% per player, 29% of frames have at least one error, since a frame holds about 14 players.
- **One team per annotated track** is almost always right: 59 wrong out of 121,035.

## Experiment 2: confirmation on `valid`, and masks

**Annotated boxes**, all 58 clips (8,700 frames, 123,928 players):

| descriptor | frame | match 2 | match 3 | match 5 | per annotated track | match 3, per track |
|---|---|---|---|---|---|---|
| **hue, grass by range (chosen)** | **94.75%** | 97.32% | 91.16% | 96.87% | **98.16%** | 95.66% |
| hue × light/dark | 92.37% | 97.36% | 85.10% | 96.83% | 95.79% | 89.83% |
| RGB | 90.68% | 97.34% | 81.21% | 96.38% | 94.36% | 86.54% |
| hue × light/dark, no grass removal | 89.61% | 97.25% | 78.90% | 95.95% | 93.29% | 83.96% |
| hue × light/dark, grass by hue only | 90.48% | 97.13% | 80.66% | 96.59% | 94.00% | 85.17% |

- **Hue alone, not hue × light/dark.** The two tied on `train`. On `valid`, the split into light and dark costs 6 points in match 3. There, the yellow-and-black team is half in sun and half in shade, and a brightness split makes the two halves two kits. The kit check dropped its brightness split for the same reason. Brightness is still used for black, grey and white kits, through the four achromatic levels.
- **The grass range again beats both alternatives.**

**Detector boxes** (the 15 held-out clips, 2,250 frames, 29,329 matched players), frame by frame:

| descriptor | right | wrong team | no team |
|---|---|---|---|
| **hue (chosen)** | **96.32%** | 888 | 190 |
| hue × light/dark | 93.90% | | |
| RGB | 91.54% | | |

Only 52 of 4,447 annotated non-players (goalkeepers, referees, others) were given a team, i.e. detected as players: the retrained detector rarely makes this mistake. A cut-off for people far from both kits (`max_distance`) was therefore not needed, and is off.

**Masks** (the incident frame's case). The app's detector ran with its segmentation masks on every 50th frame of the 15 held-out clips (225 frames, 3,416 people with a mask):

| clothing pixels | right | wrong team | match 2 | match 3 | match 5 |
|---|---|---|---|---|---|
| box region | 96.21% | 92 | 98.08% | 94.23% | 96.97% |
| **mask** | **97.09%** | 66 | 98.44% | 96.04% | 97.18% |

A mask removes the background beside the body (advertising boards, other players' limbs), which a box keeps. It helps most in match 3. On `test` it made no difference (97.83% both ways, 245 frames). The app uses masks whenever detections have them.

## Experiment 3: pooling along tracks

One frame's colours are noisy for a small or half-hidden player, while the same person over 8 s gives many views. Four ways to use them were compared, all within 8 s windows:

- **frame**: each frame on its own (the reference);
- **track**: each track's features averaged and the tracks clustered, so one team per track (the first implementation);
- **window**: the kits fitted on every observation of the window, each observation then assigned on its own;
- **smooth**: as **window**, with each observation's kit distances averaged along its track over ± *h* frames.

With **annotated identities** (all of `valid`, annotated boxes), longer pooling is better: frame 94.75%, window 95.31%, smooth ±12 frames 96.23%, smooth ±25 96.61%, track 98.16%.

With the **app's tracker** on the detector's boxes (the 15 held-out `valid` clips):

| pooling | right | wrong team | no team |
|---|---|---|---|
| frame | 96.32% | 888 | 190 |
| track | 96.32% | 724 | 356 |
| window | 96.68% | 784 | 190 |
| smooth ±12 frames | 96.88% | 725 | 190 |
| **smooth ±25 frames (chosen)** | **96.90%** | 720 | 190 |

**Track** pooling was the first implementation, and it was scored on `test` before this comparison. There it **doubled** the wrong teams: 1,301, against 654 frame by frame. The tracker's main error is an identity switch between two overlapping players, usually of different teams ([player-tracking.md](player-tracking.md)). One team for the whole track then carries one player's team to the other for the rest of the window. Detections the tracker never confirmed also get no team.

**Smoothing** keeps each observation's own team, so a switch costs only the second or so around it. It still averages away a single blurred frame. It is as good as track pooling at avoiding wrong teams, and gives a team to every detection.

The choice between ±12 and ±25 frames was made on `valid`. They tie with the tracker, and ±25 is better with clean tracks.

## Margins and doubtful splits

**Close calls.** Accuracy frame by frame, by margin (annotated boxes, hue):

| margin | people (`train`) | right | people (`valid`) | right |
|---|---|---|---|---|
| 0–0.05 | 782 | 58% | 799 | 58% |
| 0.05–0.1 | 929 | 60% | 1,513 | 58% |
| 0.1–0.15 | 1,168 | 67% | 2,208 | 66% |
| 0.15–0.2 | 1,474 | 76% | 2,464 | 73% |
| 0.2–0.3 | 4,375 | 88% | 6,985 | 80% |
| 0.3–0.5 | 28,114 | 98.0% | 31,312 | 94.4% |
| ≥ 0.5 | 83,534 | 99.9% | 78,051 | 99.5% |

The cut-off of 0.2 was chosen on `train`:

| | `train` | `valid` | `test`, detector boxes |
|---|---|---|---|
| players marked as close calls | 3.6% | 5.7% | 2.9% |
| share of the errors they hold | 55% | 40% | 60% |
| players above the cut-off who are right | | 97.0% | 99.4% |

The user's checking goes where it pays.

**Two kits or one.** On `train`, frames with only one team in view gave two clusters at most 0.31 apart, while 95% of frames with both teams gave at least 0.51. So the split is flagged below 0.4. This catches alike kits, but not every frame with one team in view. On `valid`, 39 frames had one team in view, and their two clusters were 0.77–0.95 apart: the team plus a stray kit. The flag is a warning, not a guarantee.

## Goalkeepers

A goalkeeper's kit differs from both teams' by rule. Three simple rules were scored, using the annotated teams of the frame's other players:

| rule | `train` | `valid` | `test` |
|---|---|---|---|
| nearer team's mean position on the pitch (annotated positions) | 76.7% | 72.1% | 67.8% |
| nearer team's mean position in the image | 70.2% | 69.8% | 62.1% |
| nearer kit by colour | 53.4%¹ | 33.2% | 71.7% |

¹ With the hue × light/dark descriptor; the others with hue.

None is good enough to replace a click. Goalkeepers are left without a team, with a warning asking the user to set it. A better rule needs the side each team defends, from the match or from the goalkeepers' positions over time.

## Results on `test`

Matches 7, 8 and 11. These are the chosen settings: hue histograms, grass by measured range, margin 0.2, separation 0.4. Annotated boxes cover 7,350 frames and 92,950 players; the detector's boxes cover 3,675 frames and 46,886 matched players.

| boxes, pooling | right | given a team: right | wrong team | match 7 | match 8 | match 11 |
|---|---|---|---|---|---|---|
| annotated, frame | 97.20% | 97.82% | 2,016 | 97.31% | 96.21% | 98.10% |
| annotated, one team per annotated track | 99.87% | 99.88% | 114 | 99.85% | 99.77% | 99.99% |
| annotated, smoothed along annotated tracks | 98.75% | 99.32% | 626 | 98.88% | 98.15% | 99.24% |
| **detector, frame (incident frame)** | **97.73%** | **98.59%** | 654 | 97.78% | 97.65% | 97.78% |
| **detector + tracker, smoothed (tracks view)** | **98.06%** | **98.89%** | 516 | 97.97% | 98.09% | 98.12% |
| detector + tracker, one team per track (rejected) | 95.59% | 97.18% | 1,301 | 95.97% | 94.82% | 95.99% |

The other descriptors scored as on `train`: hue × light/dark 97.24%, the kit check's grass rule 96.91% (annotated boxes, frame). None of the three test matches has a kit split by light like match 3.

Of the annotated goalkeepers, referees and others, 182 of 6,335 (2.9%) were detected as players and so given a team. That is more than on `valid`, and comes from the detector, not from the colours.

## The incident frame helped by the tracks

**Date:** 2026-12-22. The incident frame's teams come from that frame alone, as only it has masks, and until now the tracks' teams were not used for it. The same player's track sees them for seconds. Can it settle the frame's close calls?

**Rule** (`teams/along.py`, `settle_close_calls`):

- the two classifications number their teams on their own, so they are matched on the players the frame is sure of (at least 3 of them, and 80%, agreeing); otherwise nothing is settled;
- a player whose team is a close call in the frame (margin under 0.2) takes the team their track has at that frame (smoothed over 1 s either side, as above);
- the close call is no longer flagged when the track is sure: one team all through, and a margin over the whole track of at least 0.2;
- everyone else, and any team set by hand, is left alone.

Measured frame by frame with the detector's boxes and the app's tracker, as in Experiment 3. The rule was chosen on the 15 held-out `valid` clips, among five; `test` was scored once.

| | right | wrong team | frames with an error | close calls left to check | wrong and not flagged |
|---|---|---|---|---|---|
| `valid`, frame alone | 96.32% | 888 | 25.9% | 1,436 | 510 |
| `valid`, with the tracks | 96.63% | 799 | 23.9% | 823 | 548 |
| **`test`, frame alone** | 97.73% | 654 | 22.5% | 1,388 | 252 |
| **`test`, with the tracks** | **98.08%** | **490** | **19.1%** | **652** | 307 |

- **A quarter of the wrong teams go, and half of the checking.** Of the 1,388 close calls on `test`, 230 were put right and 66 made wrong.
- **What it costs:** 55 more wrong teams are not flagged (of about 47,000 players), as the track was sure and wrong.
- **Rejected:** the track's team for everyone. On `valid` it fixed 88 more and broke 61 more among the players the frame was already sure of, where the tracker's identity switches count.
- **Not measured:** with the frame's masks, which the app has and this benchmark's cached boxes do not. Masks leave fewer close calls to settle.

In the app this happens in the selection (`team_from: "tracks"` on a person); `teams.json` keeps the frame's own answer.

## Appearance, and one team along a track

**Date:** 2026-12-26. This replaces the smoothing of [Experiment 3](#experiment-3-pooling-along-tracks) and the close-calls rule above.
**Code:** `teams/appearance.py`, `teams/steady.py`, `teams/along.py`; benchmark `evaluation team-tracks` ([`team_tracks_benchmark.py`](../../backend/vision/evaluation/team_tracks_benchmark.py)), which runs the app's own classes.

**Method**

1. **Colour**, as before: the two kits are fitted on every observation of the tracked seconds.
2. **Appearance embeddings.** The tracker already embeds everyone in every other frame (DINOv2 with the re-identification head), so this costs no extra model run. The clip teaches itself: the surest half of each team's clear observations are the examples, and a linear classifier learns from them what the teams look like *here*. Nobody is judged by a classifier that has seen their own track.
3. **One team along the track.** A track is a chain with two states. It may change person, seldom, but more often where two people overlap. Each observation gets the odds of its team from the whole track.
4. **The incident frame** takes a track's team wherever the track is sure (log-odds of 4 or more), not only for close calls. If the frame was sure of the other team, the player stays marked "Check".

**Results.** Detector boxes, the app's tracks with their second pass, 8 s windows. Settings were chosen on the 15 held-out `valid` clips. `test` (49 clips) was scored once with them, and once more only to add the former rule as a baseline.

| Tracks | `valid` wrong | frames with an error | `test` wrong | frames with an error |
|---|---|---|---|---|
| Smoothed colours (before) | 1,652 | 14.2% | 1,259 | 10.9% |
| Chain, colours only | 1,512 | 12.4% | 1,014 | 8.8% |
| **Chain with embeddings (now)** | **894** | **9.8%** | **1,013** | **9.1%** |

| Incident frame (without masks) | `valid` wrong | frames with an error | `test` wrong | frames with an error |
|---|---|---|---|---|
| The frame alone | 437 | 21.1% | 313 | 13.9% |
| Close calls from the tracks (before) | 386 | 17.7% | 247 | 11.0% |
| **Sure tracks for everyone (now)** | **255** | **12.9%** | **238** | **10.4%** |

- **Tracks: a fifth fewer wrong teams on `test`,** all of it from the chain. **The embeddings added nothing there.** They nearly halve the errors on `valid`, almost all in match 3, whose kits are half in sun and half in shade. So they are for hard light, and cost nothing otherwise.
- **The incident frame gains little on `test`** (247 to 238), and more people are marked to check (347 to 458). On `valid` a third of the errors go.
- **The odds can be trusted.** On `test`, teams with log-odds of 4 to 6 were right 97.8% of the time, and over 12, 100.0%.

**Tried and left out**

- **A kit embedding trained on GSR** (teammates together, opponents apart): 793 wrong instead of 946 in the prototype on `valid`, with no fewer frames in error (10.1% against 10.5%). Not worth a second set of weights learnt from three matches.
- **Learning from a correction.** One player corrected by hand was given to the classifier as an example. The total fell (1,788 to 1,335 over 45 simulated corrections), but 27 of the 45 made other players worse. A correction settles only whoever it names.
- **Four in five of the sure players having to agree** on which team is which, before tracks are used: it gave up exactly where the frame was worst. With odds, three in five are enough.

**Still wrong:** players in full sun whose kit washes out to nearly the other team's colour, for a whole window (match 3). Incidents tracked before this date keep their old track teams until the play is followed again.

## Use in the app

- **Player detection view (incident frame).** After detection, the frame's teams are classified automatically, with masks, in 20–80 ms. They are classified again whenever the detections change (detecting again, or a role corrected), and the user's team corrections carry over. Boxes are coloured by team: amber A, cyan B, grey none, and dashed for a close call. The panel shows each kit's colour and size. Clicking a person opens the role menu, which now also has Team A / Team B / Neither, and "Back to automatic" once a team is set by hand. Saved as `teams.json`.
- **Frame sequence view (tracks).** Tracking also puts the tracks in teams, saved as `player_track_teams.json`. Boxes can be coloured by each frame's team. The panel lists each track in the frame with its team, "(changes team)" for a likely identity switch, and a menu to set its team (automatic, A, B, neither) for every frame of the track.

| Endpoint | Purpose |
|---|---|
| `POST /api/incidents/{id}/teams` | Classify the incident frame's saved detections |
| `GET /api/incidents/{id}/teams` | `none`, `current` or `stale`, with the saved teams |
| `PUT`/`DELETE /api/incidents/{id}/teams/members/{detection_id}` | Set a team by hand (`{"team": 0, 1 or null}`) / back to automatic |
| `GET /api/incidents/{id}/player-tracks/teams` | The tracks' teams |
| `PUT`/`DELETE /api/incidents/{id}/player-tracks/teams/tracks/{track_id}` | The same, per track |

Team A of the incident frame and team A of the tracks come from separate classifications, and need not be the same team. The selection matches the two before it uses the tracks' teams.

## Fixed bug: no readable clothing in any track

**Found and fixed:** 2026-12-25. Tracking ended as `failed` when not one tracked person's clothing could be read in any frame:

> The people were tracked, but their teams could not be found: cannot reshape array of size 0 into shape (0,newaxis)

**When it happened**

- Nobody was tracked in the window at all.
- People were tracked, but too few of their pixels were left once the grass was taken out (`ColourSettings.min_pixels`, 8). In a synthetic image, a person 12 px tall could be read and one 10 px tall could not.

One readable person in one frame was enough to avoid it, so it should have been rare in match footage. It was found with a stand-in detector, not on a real clip. None of the 26 saved incidents with tracks shows it (one has no teams, but its tracks are older than this feature).

**Cause.** `TrackColours.classify_tracks` (`backend/vision/teams/assign.py`) put the readable observations in an array with `.reshape(n, -1)`. With `n = 0`, NumPy cannot work out the `-1` and raises `ValueError`. The incident frame was not affected: `classify` already handled these cases.

**What it did**

- The tracks, keypoints and positions were saved, but not `player_track_teams.json`.
- Track teams set by hand were lost. They are carried over only from the run just before, and that run had saved none. The next good run started without them and gave no warning.
- A project's tracking job ended `failed`. Started again, it ended `done` with the teams still missing, because the tracks themselves were up to date.

**Now.** An empty array gets a width of 1. Tracking ends `done` and saves the teams: each player's track has none, for the reason `no_colour`, with the usual "too few players" warning. Teams set by hand carry over. Two tests in `tests/unit/test_teams.py` cover the two cases, and one in `tests/integration/test_teams_api.py` covers the teams set by hand.

**Still true.** If finding the teams ever fails for another reason, the last two effects above come back: the tracks are saved without teams, so corrections are not carried over and a second project job does not try again.

## Limits and next steps

- **Overlaps.** One box covering two players of different teams has mixed colours, and the same overlap makes the tracker switch identities. The track view flags a track whose team changes. Splitting tracks at such changes would help both tracking and teams.
- **Kits split by light** (match 3). Brightness is already ignored for coloured pixels. What remains is hue shifting in deep shade, with yellow turning toward olive.
- **Kits that differ only in brightness** (navy against sky blue) would be confused by the chosen descriptor. None of the nine GSR matches has such a pair. `ColourSettings(space="hue_value")` handles it, at the cost measured above.
- **Clothing segmentation.** Segment shirt and shorts (and skin, hair, socks) inside the person mask, rather than taking fixed bands of the box. This would help small and leaning players.
- **Kits washed out by the sun.** Normalising each player's colours by the grass beside them has not been tried.
- **Goalkeepers by side.** Once the defending side is known, a goalkeeper's team follows from the goal they guard.

## Reproduce

```powershell
# Choose on train (annotated boxes; all descriptors)
uv run --no-sync python -m backend.vision.evaluation teams --split train --step 5 --poolings frame,track --report data/reports/teams-train-gt.json
# Confirm on valid: annotated boxes, the detector's boxes (tracking cache) with every pooling, and masks (runs the detector)
uv run --no-sync python -m backend.vision.evaluation teams --split valid --variants hue,hue_value,rgb,hue_value-no_grass,hue_value-grass_hue --poolings frame,track --report data/reports/teams-valid-gt.json
uv run --no-sync python -m backend.vision.evaluation teams --split valid --boxes detections --clips held-out --variants hue --report data/reports/teams-valid-heldout-detections-pooling.json
uv run --no-sync python -m backend.vision.evaluation teams --split valid --boxes masks --clips held-out --step 50 --report data/reports/teams-valid-heldout-masks.json
# Test
uv run --no-sync python -m backend.vision.evaluation teams --split test --variants hue,hue_value,hue-grass_hue --poolings frame,track --report data/reports/teams-test-gt.json
uv run --no-sync python -m backend.vision.evaluation teams --split test --boxes detections --variants hue --poolings frame,smooth --half 25 --report data/reports/teams-test-detections-smooth.json
uv run --no-sync python -m backend.vision.evaluation teams --split test --boxes masks --step 150 --report data/reports/teams-test-masks.json
```

Each `train` and `valid` run over all descriptors takes about 15–25 minutes on a laptop CPU.
