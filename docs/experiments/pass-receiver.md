# Passes, and whom each was for

**Date:** 2026-12-26
**Scope:** turn the touches of [pass detection](./pass-detection.md) into passes: who played the ball, who got it or whom it was likely for, the ball's way there, and how sure. In an incident, suggest which attacker the pass was for.
**Code:**
- [`backend/vision/passes/receiver.py`](../../backend/vision/passes/receiver.py): everyone's chance of being the receiver (the model is in `receiver_model.json`);
- [`passes/faint.py`](../../backend/vision/passes/faint.py): the ball of a pass where it was seen only faintly;
- `passes/linking.py`: following people through a flight, the two kits, touches to passes;
- `passes/pipeline.py`: the scan, with close-ups left out; `PassRecord` in `models.py`;
- [`backend/api/receivers.py`](../../backend/api/receivers.py): the suggestion in an incident (`selection.receiver`);
- `evaluation/receiver_benchmark.py`, `pass_pipeline_benchmark.py`: `evaluation pass-receiver`.

**Status:** implemented and tested. The receiver model is measured on passes that arrived. For a pass an opponent got, it cannot be.

## The nearest team-mate is usually wrong

On held-out matches the team-mate nearest the passer got the ball for 31% of the passes. The one nearest the direction it left in got 53%. So the flight is read, for every team-mate in view when the ball is played:

| Signal | What is measured |
|---|---|
| Direction | The angle between the way the ball leaves and the way to them, up to 30 degrees |
| Trajectory and movement | How near the ball and they come in the next two seconds, both going on as they do. A run onto the ball counts |
| Proximity, and who has the ball next | How far the ball is from them when it was last seen |

A softmax weighs the three, with **nobody in view** as one more answer. Everything is in the image, the camera's motion taken out, in body heights. So no calibration is needed, and the scan and an incident use the same model.

Tried on `valid`, and not kept: the pitch's own metres, and a ground plane guessed from the people's sizes (neither was better than the image); the distance from the passer, the player's speed towards the ball, and when the two would meet (no gain beyond the noise of 116 passes).

## How it is measured

GSR has no passes. It has every player's track and team, and the ball, in every frame. A player has the ball while it is at their feet and changes its way there; when it next comes to a team-mate within 60 frames, that is a pass. On the three clips with hand-labelled contacts the passes read this way were right, once longer gaps were left out.

**Not covered:** long balls, headers, and passes that did not arrive. With the whole flight seen the score is close to 100% by construction, as "at their feet" is how the receiver was found.

Fitted on `train` (130 passes, three matches), features chosen on `valid` (three others), `test` (three more) scored once:

| Flight seen | `valid`: first choice right | `test`: first choice right | `test`: among the first two | Nearest to the passer, `test` |
|---|---|---|---|---|
| 5 frames (0.2 s) | 75% of 116 | 73% of 124 | 87% | 31% |
| 10 frames | 85% | 81% | 91% | 30% |
| 20 frames | 92% | 88% | 96% | 31% |
| All of it | 100% | 97% | 100% | 31% |
| 5 frames, flights of a second or more | 60% of 50 | 61% of 70 | 80% | 19% |
| 20 frames, flights of a second or more | 80% | 82% | 93% | 18% |

**How sure it says it is** (`test`, all rows but the long flights):

| Said | Mean said | Right | Cases |
|---|---|---|---|
| under 50% | 44% | 45% | 33 |
| 50 to 70% | 60% | 66% | 89 |
| 70 to 90% | 80% | 83% | 133 |
| over 90% | 96% | 98% | 246 |

Above 70% it was right 93% of the time.

## Passes from the scan

A touch becomes a pass by what happens next (`linking.find_passes`): the same player again is no pass; a team-mate received it; an opponent got it; or nobody was seen to. The people are detected in every third frame of a flight and followed by where they were going and by their kit.

Measured on the 15 cached `valid` clips, with our own people, ball and touches (`--pipeline`):

| | Touches from 0.3 | As built |
|---|---|---|
| Annotated passes found (of 32) | 22 | 27 |
| Of those, the receiver right | 18 | 25 |
| Hand-labelled changes of player found (of 20, three clips) | 13 | 15 |

- **A faint touch can start or end a flight** (confidence from 0.1; it was 0.3). Most wrong receivers came from a reception that scored too low to be noticed, so the ball was watched far past it. These settings were chosen on these same clips.
- **Being received counts as evidence.** Passes from touches below 0.3 that a team-mate received had an annotated pass 5 times in 15, against 22 in 54 for surer ones. So the pass's confidence is at least 0.6 of how sure its end is.
- **False passes.** On the labelled clips 20 passes are listed as likely (from 0.3), up to the last label. 14 are passes, and 6 are not. One more real pass is listed with the other touches. The touch model was fitted on these same clips, so elsewhere it may do worse.
- Following people without tracks costs nothing that shows: with the tracker's IDs the receivers are the same.

**Somebody the ball rolls past** neither ends a pass nor starts one: a touch below 0.5 at which the ball turned by less than 10 degrees and kept its speed (0.7 to 1.4 times). On the labelled clips this was never a labelled contact. It is rare there, so the numbers above do not move. It came from a real scan, where a defender beside the ball's way was taken for the one who got it.

### A ball seen only faintly

A ball just played is a blur. The detector finds it but scores it 0.2 to 0.5, and the tracker needs 0.4. Such a pass could not be followed at all: 10 of the 116 likely ones on the 15 clips, and 2 of 4 in a real scan. Now, when the clear detections are not enough, faint ones that lie on the moving ball's path are used too.

| On the 15 clips | Clear detections only | With faint ones as well |
|---|---|---|
| Likely passes that could not be followed | 10 | 7 |
| Every other number in the table above | | the same |

- **How right they are:** within 10 px of the annotated ball 70% of the time, and within 20 px 87% (clear detections: 87% and 96%). The errors come mostly from tracks that were already on something else.
- **So they are a last resort.** Used in every flight, they turned three saved incidents with the right receiver into "the passer had it next": at a player's feet the path runs on to the foot. They now serve only a flight that could not be followed without them, never say who the ball came to, and never make a suggestion in an incident sure.
- **Not used for anything else:** touches, the ball's track and its height are as they were.

**Close-ups are left out.** A shot is not searched when half the people in it are taller than 45% of the picture, in three frames of it. In 2,987 frames of play the share was 21% at most. Of 124 frames taken every nine seconds from two broadcast halves, 21% were above it: faces, benches and stoppages, looked at one by one. That is most of the time of a fifth of a half saved (the ball-action spotter still sees them, as its scores need the frames around), and the false touches there. The scan still takes hours for a half.

## In an incident

`GET /api/incidents/{id}/selection` carries `receiver`, made from the player and ball tracks. The passer and the teams are the selection's, so correcting either changes it. It says who had the ball next:

- **a team-mate:** they are the receiver;
- **an opponent:** everyone's chance, by the way the ball was played. Nobody is put first;
- **the passer again:** nobody is suggested, and the app says that this may not be the moment of the pass;
- **not seen:** everyone's chance. From 70% they are put first.

Where that names nobody and the frame came from a suggested pass, the receiver of the scan is given instead, as a likely one and never put first. The two follow the ball and the people on their own and can differ: in the Leicester incident of [missed-players.md](missed-players.md#4-merged-into-whoever-is-in-front) the scan gives the receiver 54%, and the incident's own tracks 25% (64% for nobody in view). Someone added by hand is read along the track the frames around have them on.

It changes nothing in the calculation. It only decides whose answer the Offside step opens on. The user's own choice (`PUT .../selection/receiver`) replaces it, and is kept for the same person when everyone is detected again.

**On the saved incidents** (looked at by eye, no labels): the four at Leicester frames 734 to 738 all give the player who gets the ball, at 97%. The four at 756 to 758 say that the passer had it next. They are right to: the ball was played at 736, is still on its way there, and the "passer" is its receiver.

## The ball of an incident made from a suggestion

The scan can see the ball in the frame it suggests when neither the detector nor the ball track has it there. The incident then takes the scan's position, as the last of the three. How near it was to the annotated ball in the suggested frame (touches from 0.3, 15 clips):

| How the scan had it | Frames | Within 10 px | Within 20 px | Within 30 px |
|---|---|---|---|---|
| Detected | 130 | 72% | 89% | |
| Faint | 25 | 44% | 64% | 76% |
| Faint, scored 0.2 or more | 10 | 50% | 80% | 100% |
| Not seen, put on the path | 12 | 17% | 42% | |

- One put on the path is never used. A faint one is used from a score of 0.2, which was chosen on these same 25 frames.
- A faint ball is pointed out for the user to confirm or move. While the offside line is drawn at it, there is no verdict.
- On the real incident this came from (Leicester, frame 28231), it is 16 cm on the pitch from where the user had put the ball by hand.

## Not done

- **Who got it, when two players are on top of each other.** In that same scan the pass is said to have gone to an opponent, though the attacker marked as the likely receiver (94%) got it, with the goalkeeper right behind. The incident, which has the players' tracks, gets it right.
- **Whom an intercepted pass was for** has no ground truth, so it stays a list of chances.
- **Long balls and headers** are not in the measurements. Labelled contacts with their touchers would cover them.
- **Which pass matters for offside** is not picked out, as decided earlier: passes are listed in time order.
- **Restarts.** Nobody can be offside straight from a throw-in, goal kick or corner. Only a throw-in is pointed out, when the ball-action spotter recognises one.
