/**
 * Client for the world scene (the backend's `world`): every object of the
 * incident (people, their reconstructed bodies, the ball, the camera) in
 * the one world frame of the 3D scene, with how each got there.
 *
 * World metres: x along the length from the left goal line, y up, z across
 * from the top touchline; a pitch point (x, z) is world (x, 0, z). Each
 * object keeps the steps it went through: where it was seen (`image`), the
 * frame its estimate was in (`source_frame`), how it was taken into the
 * world (`method`, `to_world`), its root against its pitch position
 * (`alignment`), the corrections made, and its final `position_m`.
 */
import type { BodyApproach } from '../bodies/bodies-api';
import type { PitchSize, Point2, Vector3 } from '../selection/selection-api';
import { requestJson } from '../video/api';

export type CoordinateFrame = 'image' | 'undistorted' | 'camera' | 'body_model' | 'world' | 'pitch';
/** `image`: bodies stay where their reconstruction put them; `ground`: their feet are moved onto the ground positions. */
export type AlignMode = 'image' | 'ground';
export type Matrix3 = readonly [Vector3, Vector3, Vector3];

/** `world = scale · rotation · p + translation`. */
export interface WorldTransform {
  readonly scale: number;
  readonly rotation: Matrix3;
  readonly translation: Vector3;
}

export interface WorldCamera {
  readonly position_m: Vector3;
  readonly rotation_world_to_camera: Matrix3;
  readonly forward: Vector3;
  readonly up: Vector3;
  readonly right: Vector3;
  /** Where the optical axis meets the pitch (null: above the horizon). */
  readonly target_m: Vector3 | null;
  readonly focal_px: number;
  readonly image_width: number;
  readonly image_height: number;
  readonly lens_k: number;
  readonly fov_deg: readonly [number, number];
}

export interface RootAlignment {
  readonly root: 'feet' | 'ground_contact' | 'centre';
  readonly before_m: Vector3;
  readonly target_pitch_m: Point2 | null;
  readonly offset_m: number | null;
  readonly mode: 'exact' | 'kept' | 'moved';
  readonly applied_m: Vector3;
}

export interface Correction {
  readonly kind: 'scale' | 'height' | 'orientation';
  readonly applied: boolean;
  readonly detail: string;
}

export interface WorldBody {
  readonly approach: BodyApproach;
  /** The mesh in the approach's glTF file (already in world metres). */
  readonly mesh: string;
  readonly source_frame: CoordinateFrame;
  readonly to_world: WorldTransform | null;
  /** Added to the stored mesh by the scene's alignment and corrections. */
  readonly scene_offset_m: Vector3;
  readonly stature_m: number;
  readonly scale: number | null;
  readonly quality: number | null;
}

export interface WorldObject {
  readonly key: string;
  readonly kind: 'person' | 'ball';
  readonly class_name: string | null;
  readonly team: number | null;
  readonly image: Point2 | null;
  readonly source_frame: CoordinateFrame;
  readonly method: string;
  readonly to_world: WorldTransform | null;
  readonly alignment: RootAlignment;
  readonly corrections: readonly Correction[];
  /** The root's final world position: a person's feet on the pitch, the ball's centre. */
  readonly position_m: Vector3;
  readonly pitch_m: Point2;
  readonly height_m: number;
  /** 0° towards +x, 90° towards +z. */
  readonly facing_deg: number | null;
  readonly uncertainty_m: number | null;
  readonly body: WorldBody | null;
  readonly notes: readonly string[];
}

export interface WorldScene {
  readonly schema_version: 1;
  readonly dimensions: PitchSize;
  readonly projection: 'camera' | 'homography';
  readonly camera: WorldCamera | null;
  readonly align: AlignMode;
  readonly approach: BodyApproach | null;
  readonly objects: readonly WorldObject[];
  readonly warnings: readonly string[];
}

export interface WorldStatus {
  readonly state: 'ready' | 'unavailable';
  readonly reason: string | null;
  readonly scene: WorldScene | null;
  readonly stored_at: string | null;
  readonly stored_current: boolean | null;
}

export interface WorldOptions {
  /** The bodies to use (null: none). */
  readonly approach: BodyApproach | null;
  readonly align?: AlignMode;
}

function worldUrl(incidentId: string, { approach, align = 'image' }: WorldOptions): string {
  const query = new URLSearchParams({ align });
  if (approach !== null) query.set('approach', approach);
  return `/api/incidents/${encodeURIComponent(incidentId)}/world?${query}`;
}

/** The world scene as the incident's saved inputs give it now. */
export function getWorld(incidentId: string, options: WorldOptions, signal?: AbortSignal): Promise<WorldStatus> {
  return requestJson<WorldStatus>(worldUrl(incidentId, options), { signal });
}

/** The objects of a scene by key. */
export function objectsByKey(scene: WorldScene | null): Map<string, WorldObject> {
  return new Map((scene?.objects ?? []).map((o) => [o.key, o]));
}
