/**
 * Client for tracking the camera through an incident's shot (see the
 * backend's `camera_tracking`). A broadcast camera pans, tilts and zooms on
 * a fixed mount, so the track has one camera position for the shot and, for
 * every frame, its rotation, focal length (the zoom) and lens.
 *
 * Frames are named by video frame index and PTS. Only the continuous shot
 * around the incident is tracked; frames across a cut are reported in
 * `shots` but have no camera.
 */
import type { Matrix3, PitchDimensions, ProjectedLandmark, ProjectedMarking } from '../calibration/calibration-api';
import { requestJson } from './api';

export type FrameSource = 'keyframe' | 'tracked' | 'extrapolated' | 'interpolated';
export type MotionKind = 'pan' | 'tilt' | 'zoom_in' | 'zoom_out';

export interface ShotBoundary {
  readonly kind: 'cut' | 'transition';
  readonly last_frame: number;
  readonly first_frame: number;
  readonly histogram_distance: number;
}

export interface Shot {
  readonly first_frame: number;
  readonly last_frame: number;
  readonly contains_incident: boolean;
  readonly analysed: boolean;
}

export interface FrameMotion {
  readonly tracked: boolean;
  readonly inliers: number;
  readonly features: number;
  readonly shift_px: readonly [number, number];
  readonly scale: number;
  readonly rotation_deg: number;
  readonly moving: boolean;
  readonly kinds: readonly MotionKind[];
}

export interface FrameUncertainty {
  readonly focal_relative: number;
  readonly rotation_deg: readonly [number, number, number];
  /** Where the visible pitch lands (90th percentile over it, source px). */
  readonly image_px: number;
}

export interface TrackedFrame {
  readonly index: number;
  readonly pts: number;
  readonly time_s: number;
  readonly source: FrameSource;
  readonly focal_px: number;
  readonly fov_deg: readonly [number, number];
  readonly rotation_world_to_camera: Matrix3;
  readonly lens_k: number;
  readonly pan_deg: number;
  readonly tilt_deg: number;
  readonly roll_deg: number;
  readonly pan_rate_deg_s: number;
  readonly tilt_rate_deg_s: number;
  /** Relative change of the focal length per second (0.1 = 10%/s). */
  readonly zoom_rate_s: number;
  readonly motion: FrameMotion | null;
  readonly uncertainty: FrameUncertainty | null;
}

export type KeyframeStatus = 'used' | 'rejected' | 'unreliable' | 'failed';

export interface TrackKeyframe {
  readonly index: number;
  readonly pts: number;
  readonly source: 'saved' | 'automatic';
  readonly status: KeyframeStatus;
  readonly reason: string;
  readonly confidence: string | null;
  readonly camera_rating: string | null;
  readonly disagreement_px: number | null;
  readonly note: string | null;
}

export interface MovementSummary {
  readonly label: 'static' | 'moving';
  readonly moving_share: number;
  readonly pan_range_deg: number;
  readonly tilt_range_deg: number;
  readonly zoom_ratio: number;
  readonly fov_range_deg: readonly [number, number];
  readonly max_pan_rate_deg_s: number;
  readonly max_zoom_rate_s: number;
  readonly kinds: Readonly<Record<string, number>>;
}

export interface CameraTrack {
  readonly status: 'ok' | 'failed';
  readonly image_width: number;
  readonly image_height: number;
  readonly frame_rate: number | null;
  readonly window: readonly [number, number];
  readonly incident_frame: number | null;
  readonly shots: readonly Shot[];
  readonly boundaries: readonly ShotBoundary[];
  readonly shot: Shot | null;
  readonly dimensions: PitchDimensions | null;
  readonly position_m: readonly [number, number, number] | null;
  readonly position_sigma_m: readonly [number, number, number] | null;
  readonly movement: MovementSummary | null;
  readonly keyframes: readonly TrackKeyframe[];
  readonly frames: readonly TrackedFrame[];
  readonly repeated_frames: readonly number[];
  readonly warnings: readonly string[];
  readonly timings_ms: Readonly<Record<string, number>>;
}

export interface CameraTrackRequest {
  readonly video_id: string;
  readonly before_s?: number;
  readonly after_s?: number;
  readonly keyframe_interval_s?: number;
  /** Anchor on the saved calibration (the default), or rest on the frames around it alone. */
  readonly use_saved?: boolean;
}

export interface CameraTrackRecord {
  readonly schema_version: 1;
  readonly incident_id: string;
  readonly created_at: string;
  readonly video_id: string;
  readonly request: Required<CameraTrackRequest>;
  readonly calibration_updated_at: string | null;
  readonly track: CameraTrack;
}

export interface CameraTrackProgress {
  readonly stage: string;
  readonly done: number;
  readonly total: number;
}

export interface CameraTrackStatus {
  readonly state: 'none' | 'running' | 'done' | 'failed';
  readonly progress: CameraTrackProgress | null;
  readonly error: string | null;
  readonly record: CameraTrackRecord | null;
  /** The incident's calibration was saved again after the track was made. */
  readonly stale: boolean;
}

export interface TrackedFrameView {
  readonly frame: TrackedFrame;
  readonly markings: readonly ProjectedMarking[];
  readonly landmarks: readonly ProjectedLandmark[];
  readonly goal_frames: readonly ProjectedMarking[];
}

const trackUrl = (incidentId: string) => `/api/incidents/${encodeURIComponent(incidentId)}/camera-track`;

export function getCameraTrack(incidentId: string, signal?: AbortSignal): Promise<CameraTrackStatus> {
  return requestJson<CameraTrackStatus>(trackUrl(incidentId), { signal });
}

export function startCameraTrack(incidentId: string, body: CameraTrackRequest): Promise<CameraTrackStatus> {
  return requestJson<CameraTrackStatus>(trackUrl(incidentId), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

export function getTrackedFrame(incidentId: string, pts: number, signal?: AbortSignal): Promise<TrackedFrameView> {
  return requestJson<TrackedFrameView>(`${trackUrl(incidentId)}/frames/${pts}`, { signal });
}

const STAGES: Readonly<Record<string, string>> = {
  queued: 'Waiting to start',
  graphics: 'Finding the on-screen graphics',
  flow: 'Following the picture from frame to frame',
  keyframes: 'Calibrating keyframes',
  solve: 'Fitting the camera through the shot',
};

/** A sentence for a progress stage. */
export function stageText(stage: string): string {
  return STAGES[stage] ?? stage;
}

/**
 * The stages in the order they run, each with its rough share of the whole
 * job's time. The scan reads every frame (about 40 ms each); keyframe
 * calibration runs the pitch model on a few dozen frames; the solve is one
 * call of a few seconds.
 */
const STAGE_WEIGHTS: readonly (readonly [string, number])[] = [
  ['queued', 0],
  ['graphics', 0.05],
  ['flow', 0.4],
  ['keyframes', 0.45],
  ['solve', 0.1],
];

/** How far through the whole job a progress report is, from 0 to 1. */
export function overallProgress(p: CameraTrackProgress): number {
  let before = 0;
  for (const [stage, weight] of STAGE_WEIGHTS) {
    if (stage === p.stage) {
      const within = p.total > 0 ? Math.min(Math.max(p.done / p.total, 0), 1) : 0;
      return before + weight * within;
    }
    before += weight;
  }
  return 0;
}

const SOURCES: Readonly<Record<FrameSource, string>> = {
  keyframe: 'Keyframe: calibrated directly',
  tracked: 'Tracked from keyframes on both sides',
  extrapolated: 'Tracked from keyframes on one side only',
  interpolated: 'Interpolated: the features were lost here',
};

export function sourceText(source: FrameSource): string {
  return SOURCES[source];
}

/** The tracked frame with this PTS, if the shot holds it. */
export function trackedFrameAt(track: CameraTrack, pts: number): TrackedFrame | null {
  return track.frames.find((f) => f.pts === pts) ?? null;
}

/** "pan, zoom in" for a frame's motion, or "still". */
export function motionText(motion: FrameMotion | null): string {
  if (motion === null || !motion.tracked) return 'not followed from the frame before';
  if (motion.kinds.length === 0) return 'still';
  return motion.kinds.map((k) => k.replace('_', ' ')).join(', ');
}
