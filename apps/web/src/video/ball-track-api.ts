/**
 * Client for following the ball through the frames around an incident
 * (see the backend's `ball` and `ball_tracking`). Each frame has the ball
 * detector's candidates and, where the tracker has the ball, one point that
 * says how it was obtained: `detected` (the ball was found in that frame),
 * `flow` (followed by optical flow from the frame before), `interpolated`
 * (bridged between two detections) or `predicted` (extrapolated after the
 * last detection). Only a detected point is the ball seen in that frame.
 */
import { requestJson } from './api';

export interface BallTrackRequest {
  readonly video_id: string;
  readonly before_s?: number;
  readonly after_s?: number;
}

export interface BallDetection {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  readonly confidence: number;
  readonly frame_index: number;
  readonly pts: number | null;
  readonly time_s: number | null;
}

export type BallSource = 'detected' | 'flow' | 'interpolated' | 'predicted';

export interface BallTrackPoint {
  readonly frame_index: number;
  readonly pts: number | null;
  readonly time_s: number | null;
  readonly x: number;
  readonly y: number;
  readonly source: BallSource;
  /** Standard deviation of the position, pixels. */
  readonly uncertainty_px: number;
  /** 0-1, for display; lower for every point that was not detected. */
  readonly reliability: number;
  readonly velocity: readonly [number, number];
  readonly size: number | null;
  readonly detection: BallDetection | null;
  readonly frames_since_detection: number;
  readonly segment: number;
}

export interface BallFrameDetections {
  readonly frame_index: number;
  readonly pts: number | null;
  readonly time_s: number | null;
  readonly image_size: readonly [number, number];
  readonly detections: readonly BallDetection[];
  readonly elapsed_s: number | null;
}

export interface BallTrackSegment {
  readonly segment: number;
  readonly first_frame_index: number;
  readonly last_frame_index: number;
  readonly detected: number;
  readonly flow: number;
  readonly interpolated: number;
  readonly predicted: number;
}

export interface BallTrack {
  readonly schema_version: 1;
  readonly created_at: string;
  readonly detector: {
    readonly name: string;
    readonly weights: string | null;
    readonly trained_on: string | null;
    readonly device: string | null;
    readonly keep_threshold: number;
    readonly threshold: number | null;
    readonly settings: Record<string, unknown>;
  };
  readonly tracker: Record<string, unknown>;
  readonly first_frame_index: number;
  readonly last_frame_index: number;
  readonly fps: number;
  readonly points: readonly BallTrackPoint[];
  readonly segments: readonly BallTrackSegment[];
  readonly frames: readonly BallFrameDetections[];
  readonly warnings: readonly string[];
  readonly elapsed_s: number | null;
}

export interface BallTrackRecord {
  readonly schema_version: 1;
  readonly incident_id: string;
  readonly created_at: string;
  readonly video_id: string;
  readonly request: Required<BallTrackRequest>;
  readonly incident_frame_index: number;
  readonly cuts: readonly number[] | null;
  readonly people_masked: boolean;
  readonly result: BallTrack;
}

export interface BallTrackStatus {
  readonly state: 'none' | 'running' | 'done' | 'failed';
  readonly progress: { readonly done: number; readonly total: number } | null;
  readonly error: string | null;
  /** Left out while a job runs. */
  readonly record: BallTrackRecord | null;
}

const ballUrl = (incidentId: string) => `/api/incidents/${encodeURIComponent(incidentId)}/ball-track`;

export function getBallTrack(incidentId: string, signal?: AbortSignal): Promise<BallTrackStatus> {
  return requestJson<BallTrackStatus>(ballUrl(incidentId), { signal });
}

export function startBallTrack(incidentId: string, body: BallTrackRequest): Promise<BallTrackStatus> {
  return requestJson<BallTrackStatus>(ballUrl(incidentId), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

export const SOURCE_LABEL: Record<BallSource, string> = {
  detected: 'detected',
  flow: 'followed by optical flow',
  interpolated: 'interpolated between detections',
  predicted: 'predicted (not seen)',
};

/** Drawing colours: only a detected ball is solid amber. */
export const SOURCE_COLOUR: Record<BallSource, string> = {
  detected: '#fbbf24',
  flow: '#38bdf8',
  interpolated: '#c4b5fd',
  predicted: '#f472b6',
};

/** Points and candidates by frame index. */
export function ballByFrame(result: BallTrack): {
  readonly points: Map<number, BallTrackPoint>;
  readonly candidates: Map<number, BallFrameDetections>;
} {
  return {
    points: new Map(result.points.map((p) => [p.frame_index, p])),
    candidates: new Map(result.frames.map((f) => [f.frame_index, f])),
  };
}

/** The track's points from `before` frames before `frameIndex` up to it, on the same segment. */
export function trailOf(points: Map<number, BallTrackPoint>, frameIndex: number, before = 12): BallTrackPoint[] {
  const here = points.get(frameIndex);
  if (here === undefined) return [];
  const out: BallTrackPoint[] = [];
  for (let f = frameIndex - before; f <= frameIndex; f += 1) {
    const p = points.get(f);
    if (p !== undefined && p.segment === here.segment) out.push(p);
  }
  return out;
}
