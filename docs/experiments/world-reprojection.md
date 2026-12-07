# Reprojection validation of the world scene

**Date:** 2026-12-07
**Scope:** phase 9, after [world coordinates](./world-coordinates.md), [players and the ball](./world-objects.md) and [goals and the recording camera](./world-goals-camera.md). The 3D scene is drawn back into the frame it was built from and compared with what the frame shows. If the scene cannot redraw a player, the reconstruction is wrong somewhere.
**Code:**
- [`backend/vision/world/reprojection.py`](../../backend/vision/world/reprojection.py): `reproject_scene`, `body_reprojection`, `ground_reprojection`, `ball_reprojection`, `decompose`; the thresholds.
- `models.py`: `SceneReprojection`, `PersonReprojection`, `PointReprojection`, `GroupReprojection`, `ReprojectionFit`, `BoxReprojection`, `LabelReprojection`, `BallReprojection`.
- [`backend/api/world.py`](../../backend/api/world.py): gathers the observations (2D landmarks, boxes, masks, hand labels, meshes, fit-time scores). `WorldStatus.reprojection` and `WorldRecord.reprojection`.
- Web: `world/ReprojectionOverlay.tsx` (the frame overlay, also over the 3D scene's Video camera view), `world/ReprojectionPanel.tsx`, `world/reprojection.ts`.
- Tests: `tests/unit/test_world_reprojection.py`, `tests/integration/test_world_api.py`, `apps/web/src/world/reprojection.test.tsx`.

**Status:** implemented, tested, and run on every stored incident with bodies (7 incidents, 3 approaches, both alignments), and in a browser on inc_6548. It needs a calibration with a full camera. A joint-by-joint comparison needs 2D landmarks of the current detections: Pose landmarks, or else the ground positions' own keypoints. Without them only boxes, masks and ground points are compared. Nothing here compares with hand labels yet: no incident with stored bodies has a labelled player (below).

## What is compared

Each object is projected through the calibration's camera (`Camera.project`: pose, focal length, principal point and the lens), where the scene finally put it, after alignment and height corrections.

| Object | Projected | Against | Independent of the fit? |
|---|---|---|---|
| Person with a body | each joint (`WorldObject.pose`): head top, nose, eyes, ears, neck, shoulders, elbows, wrists, pelvis, hips, knees, ankles, heels, toes | the 2D landmark of the same name, when its confidence is at least 0.5 | no: B and C were fitted to these landmarks, A was prompted with them |
| | the mesh's extent (cut to the frame) | the detection's box: top, bottom, sides, height ratio | yes |
| | the mesh's silhouette | the detector's mask, intersection over union, with nearer people's masks left out | yes |
| | the joints | hand labels (`data/labels/pose`), matched to the detection by box IoU at least 0.5 | yes |
| Person without a body | the ground point (at the track's height when in the air) | the midpoint of the two feet in the frame (heels and toes, else ankles); with one foot seen, its height in the frame only | partly: the ground positions use another 2D model's feet |
| Ball | its centre | its detection | no: it is put on its own ray, so more than 1 px off is a fault |
| | its apparent diameter at its 3D position (a 0.22 m ball) | the detection's size: checks the depth along the ray | yes |

Errors are in pixels and as a share of the person's **size**: the longer side of the detection box, which is the height for an upright player and the length for a diving one.

**Thresholds** (starting points; see [pose-2d](./pose-2d.md)). On these frames RTMPose-l puts about 80% of seen landmarks within 5% of the person's height of the hand labels, and about 95% within 10%. So a joint **agrees** within 5%: that is as close as the landmark can show. It is **off** up to 10%, and **far** beyond, which is more than the 2D model's error explains in most cases. A person is:

- **consistent**: median at most 5%, and at most 15% of their compared joints far;
- **inconsistent**: median over 10%, or over 40% of their joints far;
- **check**: anything between;
- **unchecked**: fewer than 4 joints confident enough to compare.

The ball: a size ratio within exp(±0.2) agrees, and beyond exp(±0.3) the depth is wrong. The detector's size has a log spread of about 0.1 ([world-objects](./world-objects.md)).

**Placement, size or pose.** The compared points' disagreement is split about their centroids:

- a **shift** of the whole figure (projected centroid minus observed): where the body stands, or how high;
- a **size** ratio (spread over spread): its depth along the camera's rays, or its stature;
- the **residual** after both: the pose.

Each says a different part is wrong. When the residual is small, the per-region list is left out of the reasons, because one shift puts every region off.

**Also reported:**

- the reconstruction's own landmark error when it was fitted, and the scene's move of the body. A body that matched when fitted and does not in the scene was broken by the placement;
- left and right exchanged, when that makes the median under 70% of the original: the 2D model swapped them, or the body faces the other way. This is reported, not applied, so a body facing the wrong way is not hidden.

## Results on the stored incidents

Every stored incident with bodies (`align=image` is the API's and the web app's default; `align=ground` moves each body sideways onto its ground position):

| Incident | Approach | Bodies | `image`: median | flagged | `ground`: median | flagged |
|---|---|---|---|---|---|---|
| inc_39bc | C | 10 | 1.1 px (1.1%) | none | 2.5 px (2.0%) | 2 check |
| inc_4034 | A | 8 | 2.1 px (2.1%) | none | 4.0 px (4.2%) | 2 inconsistent, 1 check |
| inc_4034 | B | 8 | 1.8 px (1.9%) | none | 3.8 px (3.2%) | 2 inconsistent, 1 check |
| inc_5e86 | A | 14 | 1.7 px (1.7%) | 1 check | 2.9 px (3.0%) | 3 check |
| inc_5e86 | B | 14 | 1.1 px (1.2%) | 1 check | 2.1 px (2.1%) | 1 inconsistent, 2 check |
| inc_5e86 | C | 14 | 1.4 px (1.3%) | none | 2.0 px (1.9%) | 3 check |
| inc_6548 | A | 15 | 1.8 px (1.5%) | 2 check | 2.5 px (2.4%) | 1 inconsistent, 1 check |
| inc_6548 | B | 15 | 1.4 px (1.4%) | 1 check | 2.0 px (1.8%) | 1 inconsistent, 2 check |
| inc_9af1 | A | 11 | 1.7 px (1.8%) | none | 3.4 px (3.2%) | 3 check |
| inc_9af1 | C | 11 | 1.3 px (1.1%) | none | 3.0 px (3.2%) | 1 check |
| inc_c454 | A | 11 | 1.8 px (1.8%) | none | 3.8 px (4.0%) | 3 check |
| inc_c454 | C | 11 | 1.5 px (1.5%) | none | 2.7 px (2.9%) | 2 check |
| inc_c9f6 | A | 10 | 1.0 px (0.9%) | none | 2.7 px (2.8%) | 1 inconsistent, 1 check |
| inc_c9f6 | B | 10 | 1.2 px (1.3%) | 1 check | 2.5 px (2.5%) | 1 check |
| inc_edbf | C | 8 | 1.1 px (1.2%) | none | 3.2 px (3.3%) | 2 inconsistent, 1 check |

(The medians are of the people's medians. inc_4034's C bodies are stale and were left out.)

- **Kept where their fit put them, the bodies redraw their players**: 1-2 px, under 2% of their size, with the silhouette overlap 0.57-0.75. The scene's numbers equal the fit's (within 0.05 px for A and C), as they should with no move. B's fit-time numbers can differ by up to 5 px, because B scores its fit against left/right-swapped landmarks when it chose a swap.
- **`align=ground` roughly doubles the error and adds flags on every incident.** Moving a body onto its ground position moves it off its own image. The biggest case is the header (inc_4034 / inc_edbf, the same frame). The two jumping players (det_003, det_004), placed by their track's airborne point, end up 8-15 px to the side of themselves under A, B and C alike. The check says the whole figure is shifted and the pose is unchanged (residual about 1 px), and that the placement made it worse (fitted 0.7-2.3 px). Without bodies, their ground points are 10-16 px from their feet too. So the track's point under a jumping player is about 0.3 m off where the frame shows them. That is a finding about the ground positions in the air, not about the bodies.
- **Bodies the check flags with `align=image` are fits that were poor already.** inc_6548's goalkeeper under B (det_001): shoulders, elbows, wrists and knees 12-16 px off, residual 8.4 px, mask overlap 0.31. B's skeleton is narrower than the player. A and C fit the same player at 1.1 px. inc_6548's det_015 under A is a player cut by the frame's bottom edge: 6 joints compared, one far.
- **The ball.** It is checked by size where it was detected, and agrees on inc_6548 (×0.86), inc_c9f6 (×0.96) and inc_39bc (×0.90). The header's ball (inc_4034 / inc_edbf, from the ball track, 1.92 m up) is **check**: at its 3D position it would look 10.9 px across, but the track's size is 8.4 px (×1.29). Either the ball is further from the camera than the contact cue put it, or the track's size is small. inc_5e86's and inc_c454's balls were clicked: no size, so unchecked or judged by the path alone.

**Speed.** Drawing the meshes' silhouettes is most of the time: about 70 ms per body (37k triangles), so 1-3 s for 8-15 bodies the first time a scene is built. It is cached by mesh file, detections, calibration, person and offset. A scene built again, after a change to the selection, adds about 0.2 s (inc_6548, 15 bodies). A change of alignment moves the bodies and draws them again.

## A bug found on the way

`reconstruction/scoring.silhouette` drew all of a mesh's triangles with one `cv2.fillPoly` call. That call fills by parity: where two triangles overlap, as a closed mesh's front and back faces do everywhere, they cancel. On a 12-triangle box it gave an overlap of 0.40 instead of 0.96. It now draws one triangle at a time (`cv2.fillConvexPoly`, about 20 ms for an 18k-face body). On the real bodies the effect was small, because SAM 3D Body's triangles are below a pixel and their edges were drawn anyway: under 0.005 for A, up to 0.03 for B's coarser mannequin. Silhouette overlaps stored before this fix (`silhouette_iou` in `bodies_*.json`, and the quality scores built on them) are slightly low; reconstructing again updates them. The world check's own overlaps use the fixed drawing.

## The web app

- **Reprojection check** (Offside selection panel): the scene's verdicts and the 2D landmarks used, then **To look at** (the flagged people, worst first; a click selects one). For the selected person: their verdict, error, shift / size / pose, box, silhouette, fit-time error and the scene's move, hand labels when there are, a table by region (marks ✓ ◐ ✕ beside the colours) and the reasons. For the ball: centre, size and path.
- **Show on the frame**: each projected joint (filled dot) and its landmark (ring), joined by a line. Agrees is thin and green, off is dashed amber, far is thick red, and landmarks too weak to count are dotted grey. Hovering a point gives its numbers. The selected person is drawn on top with their box and the body's extent, and a verdict tag; the others are faded. The ball's size at its 3D position is drawn dashed, against its detection.
- **Video camera** in the 3D scene: **Reprojection** draws the same overlay over the view through the recording camera, with a legend. It is off while orbiting, since it lines up only at the camera, and the floating name labels are hidden under it. With **Video** faded in, the dots sit on the player and the render.

Checked in headless Chrome on inc_6548 with B's bodies: 15 people drawn on the frame and in the camera view, det_001 flagged with the numbers above, and the overlay gone while orbiting. The console warnings are the known drei `Html` label issue ([world-goals-camera](./world-goals-camera.md)).

## Limits

- **Consistent is not correct.** A body further along the rays and larger draws the same figure (the unit test does exactly that and gets "consistent"). The size ratio catches a body at the right place but the wrong size, not a body at the wrong depth with the right size. The ball's size is the one depth cue checked here.
- **The landmarks are partly the fit's own targets**, so agreeing with them is partly by construction. The box, the mask and hand labels are not. Hand labels are wired in (matched by box) but no stored scene has a labelled player. The 11 labelled players of fully calibrated incidents (inc_5e27, inc_c8ed, inc_da30, inc_1f78, inc_f1a5) have no stored bodies. `body report` already scored the bodies' fit-time projections against them ([pose-2d](./pose-2d.md)), and with `align=image` the scene projects the same points.
- **The thresholds are the 2D model's error, not fitted to "wrong" bodies.** There are no labelled wrong reconstructions to fit them on. The box and silhouette add reasons, not verdicts: an occluded player's box and mask show only what is seen.
- **The incident frame only.** The per-frame cameras of the camera track, and bodies over neighbouring frames, are not reprojected here.
