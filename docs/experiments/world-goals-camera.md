# Goals and the recording camera in the world scene

**Date:** 2026-12-07
**Scope:** phase 9, after [world coordinates](./world-coordinates.md) and [players and the ball](./world-objects.md). The two goals are built from the pitch's dimensions, and the camera that recorded the video becomes an object of the scene that can be drawn and looked through. A virtual camera at its pose renders the scene as the video sees it, so the video, the render and the 3D scene can be compared.
**Code:**
- [`backend/vision/world/goals.py`](../../backend/vision/world/goals.py): `build_goals(dims)`, `GoalSpec` (the assumed net).
- [`backend/vision/world/camera.py`](../../backend/vision/world/camera.py): `world_camera(camera, dims)` with its frustum and footprint (moved out of `scene.py`).
- `models.py`: `WorldGoal`, `GoalMember`, `GoalNet`, `GoalNetPanel`, `CameraFrustum`; `WorldCamera` gains `principal_point_px`, `lens_model`, `pan_deg`, `tilt_deg`, `roll_deg`, `frustum`; `WorldScene.goals`. New fields have defaults, so older `world.json` records still load.
- Web: `scene/WorldGoals.tsx`, `scene/RecordingCamera.tsx` + `recording-camera.ts`, `scene/VirtualCamera.tsx` + `virtual-camera.ts` (the math, pure); `IncidentScene` uses them. `@types/three` (already installed through drei) is now a direct dev dependency.
- Tests: `tests/unit/test_world_goals_camera.py`, `tests/integration/test_world_api.py`, `apps/web/src/scene/virtual-camera.test.ts` (against `virtual-camera.fixture.json`, made by the backend's `Camera.project`), `recording-camera.test.ts`.

**Status:** implemented and tested. The goals need only the calibration's pitch size. The recording camera, its frustum and the virtual camera need a calibration with a full camera (`projection: "camera"`); a homography-only calibration has goals and no camera. Checked on real incidents: goals projected onto 4 frames, the virtual camera rendered in a browser on 2.

## Goals

The posts and crossbar are the segments the camera fit already measures the goal frame against (`calibration/camera_model/goal_frame.py`), so the goals in the scene and the calibration agree by construction:

| Part | Where | Source |
|---|---|---|
| Posts | on the goal line (`x = 0`, `x = length`), centred across the width, 7.32 m apart between inner edges, 12 cm round, up to the crossbar's top (2.56 m) | Laws of the Game |
| Crossbar | lower edge 2.44 m up, spanning the posts' outer edges | Laws of the Game |
| Net | a box: hung from the back of the posts and crossbar, flat roof 2 m back, back down to the pitch 2 m behind the line, two sides; strings every 12 cm | assumed (`GoalSpec`) |
| Supports | L-shaped stanchions (roof bar, rear upright), ground bars along each side and across the back, 4 cm | assumed |

Members carry `standard: true` (Laws) or `false` (assumed). Goal width and pitch size come from `PitchDimensions`, so a 100 × 64 m pitch moves the right goal to `x = 100` and centres both on `z = 32`.

**Check on real frames.** Of the 14 incidents with a full camera, 9 show a goal. Projecting the goals through the calibrated camera onto four of them (inc_1f78, inc_6548, inc_c9f6, inc_5e86; 1280 × 720):

- the posts and crossbar land within about 2-3 px of the real ones on inc_1f78, inc_6548 and inc_c9f6;
- on inc_5e86 the far post is about 7 px off. The pitch lines show the same error there, so the calibration causes it, not the goal model;
- the 2 m box net covers the real nets' visible extent on inc_1f78 and inc_6548 (judged by eye, not measured). Net shapes differ between grounds; `GoalSpec` is where to change it.

## The recording camera

`WorldCamera` now carries everything needed to draw the camera and to look through it:

- pose: centre `C`, rotation `R` (world to OpenCV camera axes; kept to 1e-7 so a virtual camera stays within a hundredth of a pixel), its axes as world directions, pan / tilt / roll;
- intrinsics: focal length, principal point (the frame centre for every calibration so far), frame size;
- lens: the division model about the frame centre, `k`, with the formulas in the model's docstring;
- frustum: the rays through the frame's four corners (lens included), where they meet the pitch (or `None` above the horizon), and the **footprint**: the frame's border cast onto the pitch plane and cut to the pitch plus 15 m. Above the horizon a border ray is followed horizontally to 2 km and then cut, so the footprint stays a closed polygon.

In the 3D scene (any view but **Video camera**) it is drawn at its pose: a body with its lens, its frame 8 m ahead with a mark on the top edge (so the roll shows), the frustum's edges down to the pitch, the optical axis to its target, and the footprint as a translucent area. **Recording camera** turns it off.

## Looking through it: the virtual camera

The old **Video camera** view used a perspective camera with a look-at target and a vertical field of view. That loses the roll, the principal point and the lens. Now the view sets the scene's camera from the world scene every frame:

- position `C` and orientation from `R`: a three.js camera's local axes are R's rows (right, minus down, minus forward), so the roll is kept;
- an OpenGL projection built from the focal length and principal point, not from a field of view;
- the lens after rendering: the scene is rendered through the pinhole camera onto the canvas as usual, the canvas is copied into a texture, and each frame pixel `d` samples the copy at `o + (d - o) / (1 + k |(d - o)/s|²)`. That is the backend's undistortion, closed form, so one lookup per pixel. A barrel lens (`k < 0`) needs a larger render (`1 / (1 + k)`); every real calibration so far has `k > 0`, which needs none. Pointer events go through the same mapping, so a click picks what is drawn under it.

  The first version rendered into a separate render target instead. three.js draws into one in linear colour with no tone mapping, so transparent parts and anti-aliased edges were blended in linear light and tone mapped only at the end: with the lens on, the net looked nearly solid, line edges brighter and thicker (an edge pixel of a pitch line at 25% coverage: 96 without the lens, 159 with it) and the sky darker. The target was also sized with `Math.round` against the canvas's `Math.floor`, one pixel off at some widths, which blurred even the frame's centre. Copying the canvas gives the lens exactly the pixels the scene has without it, at the canvas's size. Measured in headless Chrome on inc_1f78: at the frame's centre (where the lens moves nothing) lens on and off now differ by 0.1 of 255 on average (2.1 before); the net's brightness 88.8 against 86.7 without the lens (113.5 before). What remains is the warp's own resampling: edges about 3-5% softer than without the lens, and only away from the centre.

The canvas keeps the frame's aspect ratio, including when the height limit binds, because the projection is the frame's.

**Orbit** lets the view move from the camera, keeping its focal length and lens. It orbits about the camera's target (where its optical axis meets the pitch) with an up vector chosen so the first frame is still the exact view: the direction nearest world up that is square to the camera's right, which leans only by the camera's roll. (The camera's own image up leans with its tilt and turned into a strong roll as soon as the view swung; caught in the browser check.) Turning Orbit off goes back to the exact view; the browser check found the two images identical (mean difference 0.001 of 255).

**Compare.** In this view, **Video** fades the incident frame in over the render (pixel for pixel), and **Difference** shows the whole frame's difference from the render on its own (the slider does not matter): lines that agree cancel out. Both are off while orbiting, since the video lines up only at the camera. **Lens** turns the distortion off, to see what it changes. The view buttons and these controls share one bar along the bottom, which wraps when the scene is narrow.

### Checks

- **Matrices against the backend.** `virtual-camera.test.ts` projects world points seen across the frame (corners included) through the three.js matrices and the lens mapping, and compares them with the backend's `Camera.project` (exported to `virtual-camera.fixture.json`): within 0.05 px for inc_1f78's camera (`k = 0.028`; the lens moves the corners 14 px) and for a synthetic barrel lens (`k = -0.08`, roll 2°; 54 px). Principal point shifts and the roll are tested separately.
- **In a browser.** Headless Chrome (SwiftShader WebGL) on inc_1f78 (left goal) and inc_6548 (right goal): through the virtual camera the pitch markings, the penalty area and the goals lie on the video's. In difference mode, lines near the frame's edges show double without the lens and cancel with it. Clicks with the lens on picked the players at both edges of the frame (det_000, det_008) and in the middle.
- Not checked: a calibration with a barrel lens on real data (none exists); a principal point off the frame centre (the camera model never fits one); the per-frame cameras of the camera track (the virtual camera is the incident frame's).

**Known issue, older than this work:** in the dev build, some people's floating labels never appear (`Attempted to synchronously unmount a root while React was already rendering`, once per person at load). drei's `Html` makes a React root per label, and StrictMode's double mount breaks some of them. Picking those people still works.
