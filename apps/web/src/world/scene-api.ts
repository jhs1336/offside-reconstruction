/**
 * Client for an incident's final scene (the backend's `scene`): the world
 * scene with everything the 3D viewer needs to draw and inspect it on its
 * own (the selection's people and roles, the bodies' meshes, the frame it
 * shows), what each part came from, and what does not fit.
 */
import { apiUrl } from '../api-url';
import type { BodyApproach } from '../bodies/bodies-api';
import type { OffsideStatus } from '../offside/offside-api';
import type { OffsideSelection } from '../selection/selection-api';
import { requestJson } from '../video/api';
import type { SceneReprojection, WorldScene } from './world-api';

/** `auto`: the bodies the user measures offside on, else the first current of hybrid, appearance and geometric; `none`: no bodies. */
export type SceneApproach = 'auto' | 'none' | BodyApproach;

export type ComponentName =
  | 'frame'
  | 'calibration'
  | 'camera'
  | 'detections'
  | 'tracking'
  | 'bodies'
  | 'ball'
  | 'goals'
  | 'offside_reference';

/** `partial`: in the scene with less than it could have (an approximation, or something left out). */
export type ComponentState = 'ok' | 'partial' | 'missing';

export interface SceneComponent {
  readonly name: ComponentName;
  readonly label: string;
  readonly state: ComponentState;
  readonly detail: string;
}

export type CheckKind =
  | 'overlap'
  | 'off_pitch'
  | 'below_ground'
  | 'floating'
  | 'stature'
  | 'body_offset'
  | 'reprojection'
  | 'ball_height'
  | 'ball_unknown'
  | 'camera';

/** Something in the scene that does not fit with the rest: rules of thumb, not measured error rates. */
export interface SceneCheck {
  readonly kind: CheckKind;
  /** `warning`: very likely a mistake; `info`: worth a look. */
  readonly severity: 'warning' | 'info';
  /** The objects concerned (`camera` for the recording camera). */
  readonly keys: readonly string[];
  readonly value: number | null;
  readonly detail: string;
}

export interface SceneIncident {
  readonly id: string;
  readonly video_file_name: string;
  readonly frame_index: number;
  readonly time_s: number;
  readonly frame_width: number;
  readonly frame_height: number;
  readonly selection_method: string;
}

export interface SceneBodies {
  readonly approach: BodyApproach;
  readonly created_at: string;
  /** One GLB, a mesh per person named by the world object's `body.mesh`. */
  readonly mesh_url: string;
  readonly count: number;
  /** Only to look at until the bodies are made (absent in older scenes). */
  readonly preview?: boolean;
}

export interface FinalScene {
  readonly schema_version: 1;
  readonly incident: SceneIncident;
  readonly frame_url: string;
  readonly selection: OffsideSelection;
  readonly world: WorldScene;
  readonly reprojection: SceneReprojection | null;
  readonly bodies: SceneBodies | null;
  readonly components: readonly SceneComponent[];
  /** Warnings first. */
  readonly checks: readonly SceneCheck[];
  /** The offside estimate of what the scene shows; missing in scenes stored before it was kept. */
  readonly offside?: OffsideStatus | null;
}

export interface FinalSceneStatus {
  readonly state: 'ready' | 'unavailable';
  readonly reason: string | null;
  readonly requested: SceneApproach;
  readonly scene: FinalScene | null;
  readonly stored_at: string | null;
  /** Whether the stored scene was made from the same inputs. */
  readonly stored_current: boolean | null;
}

export interface FinalSceneRecord {
  readonly schema_version: 1;
  readonly incident_id: string;
  readonly created_at: string;
  readonly scene: FinalScene;
}

/** What one incident has towards a final scene (from its files). */
export interface SceneListEntry {
  readonly id: string;
  readonly file_name: string;
  readonly time_s: number;
  readonly frame_index: number;
  readonly calibration: boolean;
  readonly detections: boolean;
  readonly camera_track: boolean;
  readonly player_tracks: boolean;
  readonly ball_track: boolean;
  readonly bodies: readonly BodyApproach[];
  readonly stored_at: string | null;
}

export function finalSceneUrl(incidentId: string, approach: SceneApproach = 'auto'): string {
  return apiUrl(`/api/incidents/${encodeURIComponent(incidentId)}/scene?approach=${approach}`);
}

export function storedSceneUrl(incidentId: string): string {
  return apiUrl(`/api/incidents/${encodeURIComponent(incidentId)}/scene/stored`);
}

/** The scene as the incident's saved inputs give it now. */
export function getFinalScene(incidentId: string, approach: SceneApproach, signal?: AbortSignal): Promise<FinalSceneStatus> {
  return requestJson<FinalSceneStatus>(finalSceneUrl(incidentId, approach), { signal });
}

/** Build and store it (with a copy of its meshes). */
export function storeFinalScene(incidentId: string, approach: SceneApproach): Promise<FinalSceneRecord> {
  return requestJson<FinalSceneRecord>(finalSceneUrl(incidentId, approach), { method: 'POST' });
}

export function getStoredScene(incidentId: string, signal?: AbortSignal): Promise<FinalSceneRecord> {
  return requestJson<FinalSceneRecord>(storedSceneUrl(incidentId), { signal });
}

export function listScenes(signal?: AbortSignal): Promise<SceneListEntry[]> {
  return requestJson<SceneListEntry[]>('/api/scenes', { signal });
}

/** How far an incident has got, from its files: what the list shows. */
export function sceneReadiness(entry: SceneListEntry): { readonly level: ComponentState; readonly text: string } {
  if (!entry.detections || !entry.calibration) {
    return { level: 'missing', text: !entry.detections ? 'no detections' : 'no calibration' };
  }
  const parts = [
    entry.bodies.length > 0 ? `bodies ${entry.bodies.map((a) => a[0].toUpperCase()).join('')}` : 'no bodies',
    entry.player_tracks ? 'tracks' : 'no tracks',
  ];
  return { level: entry.bodies.length > 0 && entry.player_tracks ? 'ok' : 'partial', text: parts.join(' · ') };
}
