# The final scene and the 3D viewer

**Date:** 2026-12-07
**Scope:** the end of phase 9. The pieces built in [world coordinates](./world-coordinates.md), [players and the ball](./world-objects.md), [goals and the recording camera](./world-goals-camera.md) and the [reprojection check](./world-reprojection.md) are put together into one document per incident, the **final scene**. The 3D viewer loads that document and compares the scene with the footage from five views.
**Code:**
- [`backend/api/scene.py`](../../backend/api/scene.py), [`scene_models.py`](../../backend/api/scene_models.py): `FinalScene`, its routes, the `components` list, storing with a copy of the meshes. `world.assemble` is factored out of the world route so both share it.
- [`backend/vision/world/coherence.py`](../../backend/vision/world/coherence.py): `check_scene`, the coherence rules; `SceneCheck` in `world/models.py`.
- [`backend/vision/evaluation/final_scene_report.py`](../../backend/vision/evaluation/final_scene_report.py): the `final-scenes` command.
- Web: `scene/Viewer.tsx` (the **3D viewer** tab, which replaces the hand-made mock scene), `use-final-scene.ts`, `final-scene.ts` (pure: the plane in the frame, the inspector's facts), `viewer.css`, `world/scene-api.ts`. `IncidentScene` gains the views, the orthographic cameras, the offside plane and double-click focus; the Offside selection view gets the same views. `virtual-camera.ts` gains `distortPixel` / `framePixel` (world point to frame pixel, lens included).
- Removed (the mock viewer): `Scene.tsx`, `mock-scene.ts`, `CameraRig.tsx`, `DisplayPanel.tsx`, `display-options.ts`, `camera-presets.ts` and their tests.
- Tests: `tests/integration/test_scene_api.py`, `tests/unit/test_world_coherence.py`, `apps/web/src/scene/final-scene.test.ts`, `viewer.test.tsx`.

**Status:** implemented and tested. A scene needs detections and a calibration. Each other part is used when it is there and reported missing when it is not. Built for all 31 saved incidents: 19 make a scene and 8 of those have every part. Checked in a browser (headless Chrome, SwiftShader WebGL) on four of them: inc_edbf (a header, hybrid bodies), inc_6548 (another broadcast, appearance bodies, one failed check), inc_f1a5 (no bodies) and inc_dea0 (homography only).

## The final scene

`GET /api/incidents/{id}/scene` builds one self-contained document from the saved inputs as they are now:

| Field | What it holds |
|---|---|
| `incident` | video, frame index, time, frame size, how the frame was chosen |
| `frame_url` | the incident frame, for the comparison |
| `selection` | the people (class, team, kit) and roles, the ball, the attack, the reference line |
| `offside` | the offside analysis of this scene: boundary, margins, uncertainty, and the system's own beside the user's ([`offside-analysis.md`](./offside-analysis.md)) |
| `world` | every object's final world position, the bodies' placements and joints, the goals, the recording camera |
| `bodies` | the reconstruction drawn and the URL of its meshes (one GLB, a mesh per person) |
| `reprojection` | the scene drawn back into the frame |
| `components` | each part of the scene (below): `ok`, `partial` or `missing`, with why |
| `checks` | what does not fit (below), warnings first |

`approach=auto` (the default) draws the reconstruction the user measures offside on, else the first current one of hybrid, appearance and geometric. Hybrid comes first: it fits the appearance meshes to the frame and the ground positions, which halves their ground offset (see [body-hybrid](./body-hybrid.md)). `approach=none` draws simple figures. A reconstruction made before the detections or the calibration last changed is never used.

`POST` stores the scene as `scene.json` with a copy of its meshes (`scene_bodies.glb`), so reconstructing the bodies again later does not change a stored scene. `GET .../scene` reports whether the stored scene was made from the same inputs (`stored_current`). `GET /api/scenes` lists every incident with the files it has towards a scene; the viewer's list uses it.

### Components

| Part | `ok` | `partial` | `missing` |
|---|---|---|---|
| Analysis frame | always | | |
| Pitch calibration | a full camera | homography only (no heights, no bodies) | (no scene) |
| Camera model | position, focal length, lens | | homography only |
| Detected players | with teams | no teams classified | |
| Tracked players | player tracks with ground positions at this frame (who is in the air) | a camera track but no usable player tracks | no camera track (or it disagrees with the calibration) |
| Body models | every person with a role has a body | some role holders without one | none current |
| Ball | on the ground or in the air | height unclear | not in the frame |
| Goals | both | | |
| Offside boundary | the calculated line | a lower limit: the ball or the second-last opponent is not known | attack not chosen, or neither is known |

The offside boundary is an estimate from the offside analysis, not a decision. It replaced the selection's feet-based reference line.

### Coherence checks

`world.coherence.check_scene` applies simple physical rules to the placed objects and adds the reprojection check's verdicts:

| Check | Rule | Severity |
|---|---|---|
| overlap | two people on the ground closer than 0.35 m (a torso is about 0.4 m across) | warning |
| off_pitch | a person more than 6 m outside the lines | warning |
| below_ground | a body's joint or foot more than 5 cm below the pitch | warning |
| floating | lowest foot above 0.3 m with no track saying they are in the air | warning |
| stature | standing height outside 1.5-2.1 m | warning |
| body_offset | a body kept more than 1 m from where the frame shows the person's feet | warning |
| reprojection | verdict `inconsistent` (warning) or `check` (info). A person in the air without a body is always info: their ground point is under them, not at their feet | warning / info |
| ball_height | centre above 12 m | warning |
| ball_unknown | ground or air is unclear | info |
| camera | below 2 m (warning), or over the pitch itself (info) | |

The thresholds are rules of thumb, not measured error rates. A check points at an object to look at; passing every check does not prove the scene right.

## Results on the saved incidents

`uv run --no-sync python -m backend.vision.evaluation final-scenes --report data/reports/final-scenes.json`, approach `auto`:

- 31 incidents: 12 make no scene (9 have no calibration, 3 no detections).
- 19 make a scene. 8 have every part: inc_9af1, inc_4034, inc_edbf, inc_c454, inc_5e86, inc_39bc, inc_6548 and inc_c9f6, with 8-15 people, all with bodies (hybrid on 5, appearance on 3). On inc_4034 the hybrid bodies are older than the calibration, so `auto` fell back to appearance.
- 5 more have a full camera and tracks but no bodies. 4 have only a homography: no camera, heights or bodies.
- Building one takes 0.1-3 s. Most of that is the reprojection check's silhouettes, the first time.
- Reprojection: the median joint error per scene is 1.0-2.3 px (1280 × 720). With bodies placed `align=image` this mostly reflects the fit itself (see [world-reprojection](./world-reprojection.md)).
- Checks over the 19 scenes: 6 warnings.
  - `body_offset` on inc_6548 det_015 (3.27 m) and inc_c9f6 det_005 (1.27 m): bodies that redraw their player (2.4 px) but stand metres from the feet the frame shows. This is the depth-along-the-ray error the reprojection check cannot see.
  - `reprojection` on 4 people without bodies (inc_f1a5 ×3, inc_f633 ×1): ground points 8-22 px from the feet.
  - inc_f633's two jumpers (no bodies) are reported as info, not warnings.
- No overlaps, nobody off the pitch, in the ground or floating, no implausible statures.

## The 3D viewer

The **3D viewer** tab replaces the hand-made mock scene. It lists the incidents with how far each has got (bodies by approach, tracks, stored). Incidents without a calibration or detections are greyed out. Opening one loads its final scene and draws it with the components the Offside selection view already used:

- every detected person at their world position, with their reconstructed body (or a simple figure) in their team's colour, a ring in their role's colour, and a dashed line to the pitch when they are in the air;
- the ball, with its fitted path and a line down to the pitch when raised;
- both goals, the pitch markings, the recording camera with its frustum;
- the offside plane at the calculated boundary, with each attacker's distance to it. A slider moves it and **To the boundary** puts it back.

**Bodies** chooses the reconstruction (best available, hybrid, appearance, geometric, none). **Scene** switches between the live scene and the stored one. **Store this scene** and **Scene JSON** store or download it. Clicking a person or the ball, in 3D or on the footage, opens the inspector: class, team, role, feet and pitch position, how it was placed, facing, uncertainty, the body's stature and quality, how far the body stands from the feet seen, the reprojection verdict, and the checks that concern it. Clicking a check selects its object.

### Views

| View | Camera | Use |
|---|---|---|
| Video camera | the recording camera exactly: position, rotation with roll, focal length, principal point, lens after rendering | compare with the footage: fade the video in, Difference, Reprojection, Orbit (as before) |
| Free 3D | perspective, orbit / pan / zoom; starts over the people from the camera's side; double-click a point to orbit about it | inspect from anywhere |
| Top-down | orthographic, straight down, the whole pitch fitted, the camera's touchline at the bottom; pan and zoom only | positions on the pitch to scale |
| Side-on | orthographic, looking across the pitch from the camera's side, centred on the offside plane, 24 m wide; pan and zoom only | the plane is a vertical line, and every x is drawn where it is whatever its distance |
| Along the line | perspective, standing on the plane 12 m beyond the nearest person within 15 m of it (at most 8 m beyond the touchline), looking across | the plane as a broadcast offside line |

Every view except Video camera looks from the recording camera's side of the pitch, so left and right match the video. The plane's fill has no area when seen edge-on, so the plane also has upright edges over both touchlines. Those edges are the line seen in Side-on and Along the line. The recording camera is hidden in those two views, where its rays only cross the sky.

**Footage.** With **The footage next to the 3D scene** on, the frame is shown beside the scene with its zoom. It can draw the offside plane through the recording camera (lens included: `framePixel` matches the backend's `Camera.project` within 0.1 px on the fixture), the people and their roles, and the reprojection check. This shows where the plane chosen in 3D falls in the original footage.

## Checked in the browser

Headless Chrome against a private backend, with the screenshots read by eye:

- **inc_edbf** (a header; hybrid bodies; two players and the ball in the air). The Video camera render lines up with the frame, and the plane drawn in the footage at the ball's x passes through the ball. Top-down fits the pitch, with the camera's footprint. Side-on shows the two jumpers off the ground beside the plane, with the ball 1.9 m up between them. The first version of Along the line stood 8 m beyond the touchline, 55-65 m from the play, and the players were specks. It now stands 12 m beyond the nearest player near the line.
- **inc_6548** (chelsea, appearance bodies). Clicking the `body_offset` check selects det_015 and shows the body standing 3.27 m from the feet seen, next to a 2.4 px reprojection: consistent in 2D, wrong in depth.
- **inc_f1a5** (no bodies) draws figures and lists its three reprojection warnings. **inc_dea0** (homography only) has no Video camera view; the other views work, and the footage cannot show the plane (no camera).
- Console: one React warning per floating label on load ("synchronously unmount a root"). It comes from drei's `Html` under StrictMode, was already there in the Offside selection scene, and does not depend on the view.

## Not done

- The stored scene keeps the offside analysis made when it was stored. The Offside selection view always calculates from the saved inputs as they are now, not from a stored scene.
- A body's depth along its camera ray is only checked by `body_offset` (its distance from the feet seen), which is not measured against ground truth. No saved incident has 3D ground truth.
- The offside plane is as good as the analysis behind it: see the limits in [`offside-analysis.md`](./offside-analysis.md).
- One frame only: the scene is the incident frame. The tracks are used for who is in the air and the ball's path; the viewer does not play the surrounding frames.
