# World coordinates: every object in one 3D frame

**Date:** 2026-12-06
**Scope:** the first step of reconstructing the incident as one scene. Every reconstructed object (people, their 3D bodies, the ball, the camera) is converted into one world frame by the same dedicated functions, and each object records how it got there.
**Code:**
- [`backend/vision/world`](../../backend/vision/world): `frames.py` (the coordinate frames and every conversion between them), `transform.py` (`Similarity`: `world = s R p + t`, composable), `models.py` (`WorldScene`, `WorldObject` and the steps), `scene.py` (the pipeline per object, and the scene).
- API: [`backend/api/world.py`](../../backend/api/world.py), [`world_models.py`](../../backend/api/world_models.py); a stored scene is `world.json` beside the incident.
- UI: `apps/web/src/world/` (client and hook); the 3D scene of the **Offside selection** view (`scene/IncidentScene.tsx`, `scene/incident-scene.ts`) now draws every object at its world-scene position.
- Tests: `tests/unit/test_world.py`, `tests/integration/test_world_api.py`, `apps/web/src/selection/selection.test.tsx`.

**Status:** implemented and tested. Nothing here is a measurement: the conversions are exact geometry, checked by round trips. Two choices (the `align` default and the 5 cm lift) are explained below.

## The frames

| Frame | What it is | Where it occurs |
|---|---|---|
| `image` | frame pixels `(u, v)` from the top-left, lens included | detections, landmarks, masks, the ball |
| `undistorted` | the same without the lens: the pinhole image `K [R \| t] P` | inside the camera model |
| `camera` | OpenCV axes (x right, y down, z forward), metres, origin at the camera centre | SAM 3D Body's mesh (approach A), after its axis flip |
| `body_model` | a body model's posed mesh about its own origin, camera axes | approach C's fitted body |
| `world` | pitch metres: x along the length from the left goal line, y up, z across from the top touchline | the 3D scene; approach B is fitted in it directly |
| `pitch` | `(x, z)`, the world point `(x, 0, z)` | ground positions |

The camera ties them together: a world point `P` is at `R (P - C)` in camera axes, and at `distort(K R (P - C))` in the image.

## One set of conversions

`frames.py` is the one place the algebra is written. Before this step the same conversions were written out in several modules; they now call it:

| Conversion | Function | Was repeated in |
|---|---|---|
| pitch ↔ world | `pitch_to_world`, `world_to_pitch` | the selection's ball, ground projection |
| camera ↔ world (points, directions, rotations) | `camera_to_world`, `camera_vectors_to_world`, `camera_rotation_to_world` | body placement (A), the temporal methods, rotation smoothing |
| image → world at a height (one or one per point) | `image_to_world_at_height`, `image_to_pitch` | `Camera.to_plane` and `GroundProjector.to_pitch` (two copies of the ray-plane step) |
| image → world over a known pitch point | `image_to_world_over` | `GroundProjector.world_above` |
| world → image | `world_to_image` | |
| heading on the pitch | `facing_deg`, `facing_vector` | |
| MHR → camera axes | `MHR_TO_CAMERA` | two copies of the flip (smoothing, the hybrid body) |

A whole object moves by a `Similarity`. Approach A's placement is now written as one: `camera_to_world(camera).then(scaling_about(C, s)).then(translation_of(shift))`. The rotation takes the camera's axes to the world's, the scale about the camera centre keeps every point on its ray (so the image does not change), and the shift is `anchored` mode's root alignment. The placed body keeps this transform (`PlacedBody.to_world`, stored as `placement.world_transform` in `bodies_appearance.json`). Approach C's stored parameters already gave its similarity (`world = pivot + scale R (body - body_pivot)`). Approach B is fitted in the world, so its transform is the identity.

The torch code of approaches B and C (the differentiable fits) keeps its own tensor versions of these steps.

## The steps, per object

Each `WorldObject` keeps every step of the conversion:

1. `image`: where it was seen.
2. `source_frame`: the frame its estimate is in.
3. `method` and `to_world`: how it was taken into the world.
4. `alignment`: its root against its estimated pitch position.
5. `corrections`: the scale, height and orientation checks.
6. `position_m`, `pitch_m`, `height_m`, `facing_deg`: its final world coordinates.

| Object | 1-2 | 3 | 4 (root) | 5 |
|---|---|---|---|---|
| person, no body | the ground-contact pixel, `image` | its ray meets the pitch (`ground_positions`, or the user's click) | the ground contact; `exact` | none |
| person with a body | the same pixel; `camera` (A), `body_model` (C), `world` (B) | the reconstruction's similarity | the feet: their horizontal centre at the body's lowest point. `kept`, offset reported; or `moved` onto the ground position | lift a body more than 5 cm under the pitch; report an implausible height (outside 1.45-2.15 m) or an unknown facing |
| ball | its centre, `image` | its ray meets the plane at its height (its radius on the ground, its path's height in the air, or the user's: see world-objects.md) | the centre, over its pitch point; `exact` | none |
| camera | | the calibration's pose; its axes as world directions; where its optical axis meets the pitch | | |

### Choices

- **`align`, default `image`.** Every reconstruction already weighed the ground position when it placed the body: C has a ground term, B has a ground term, and A's `anchored` mode stands on it. So by default the scene keeps the reconstruction's place, which agrees with the frame, and reports how far the feet are from the ground position (`alignment.offset_m`). `align=ground` moves each body sideways onto its ground position instead. It records the move as the mesh's `scene_offset_m`. On approach A this was measured as worse: anchored bodies were 2-25 px off the 2D landmarks, against 0.5-2 px for contact (see [body-appearance.md](body-appearance.md)).
- **The lift, 5 cm.** Approach B's lowest joints end up to 3.4 cm under the pitch on inc_5e86: 13 of its 14 people are below it. That is fit noise, about a pixel at broadcast distance. A 2 cm threshold "corrected" 8 of the 14, so the threshold is 5 cm. Nothing else is changed: an implausible height and a missing facing are reported, not fixed.

## On the saved incidents

These scenes were built from the saved inputs, read-only:

| Incident and bodies | People | Bodies | Feet-to-ground offset, median / max | Notes |
|---|---|---|---|---|
| inc_5e86, approach A | 14 | 14 | 0.27 / 0.71 m | older record: no stored transform (reconstruct again to have it) |
| inc_5e86, approach B | 14 | 14 | 0.22 / 3.21 m | det_012 is flagged as 3.2 m off its ground position |
| inc_5e86, approach C | 14 | 14 | 0.20 / 0.81 m | |
| inc_39bc, approach C | 10 | 10 | 0.10 / 0.57 m | older record without summaries: facing unknown |

The scene's camera puts the frame centre on the pitch where the camera model does, to 1e-3 px (unit test).

## API

| Endpoint | What it does |
|---|---|
| `GET /api/incidents/{id}/world[?approach=appearance\|geometric\|hybrid&align=image\|ground]` | The scene built now from the saved selection, calibration and (with `approach`) that reconstruction's bodies, if they are current. It also says whether the stored scene was made from the same inputs. |
| `POST` on the same path | Build it and store it (`world.json`) |
| `GET /api/incidents/{id}/world/stored` | The stored scene |

## Limits and next steps

- The scene is of the incident frame only. A scene over time (the tracks, the ball track, the camera track) will reuse the same functions frame by frame.
- Stick figures (people without a body) have no facing. The web still turns them towards the ball, for display only.
- The **3D viewer** tab still shows the mock scene. It can now be driven by `WorldScene`.
- Players and the ball are placed in detail (ground projections apart from bodies, feet against the ground contacts, the ball's height from its path) in [world-objects.md](world-objects.md).
