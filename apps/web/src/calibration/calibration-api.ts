/**
 * Client for manual pitch calibration. Points carry only a landmark ID and
 * the clicked source pixel; the backend supplies each landmark's pitch
 * position, so a stored correspondence cannot have a mismatched coordinate.
 *
 * Pitch frame: metres, x along the length from the left goal line, z across
 * the width from the top touchline (world point (x, 0, z)).
 * Homographies are row-major 3x3: [x, z, 1] ~ H_image_to_pitch [u, v, 1].
 */
import { requestJson } from '../video/api';

export type Point2 = readonly [number, number];
export type Matrix3 = readonly (readonly number[])[];

export interface PitchDimensions {
  readonly length: number;
  readonly width: number;
  readonly penalty_area_depth: number;
  readonly penalty_area_width: number;
  readonly goal_area_depth: number;
  readonly goal_area_width: number;
  readonly goal_width: number;
  readonly penalty_spot_distance: number;
  readonly centre_circle_radius: number;
}

export interface Landmark {
  readonly id: string;
  readonly name: string;
  readonly group: string;
  readonly x: number;
  readonly z: number;
  /** IDs of the markings that meet at this point. */
  readonly lines: readonly string[];
  /**
   * True when no two markings meet here, so the point is judged by eye and
   * hard to place exactly. Prefer other landmarks when they are visible.
   */
  readonly approximate: boolean;
}

export interface Marking {
  readonly id: string;
  readonly name: string;
  readonly points: readonly Point2[];
}

export interface PitchTemplate {
  readonly dimensions: PitchDimensions;
  readonly landmarks: readonly Landmark[];
  readonly markings: readonly Marking[];
}

export interface CalibrationPointInput {
  readonly landmark_id: string;
  /** Original-video pixels, origin at the top-left corner. */
  readonly u: number;
  readonly v: number;
}

export interface CalibrationPoint extends CalibrationPointInput {
  readonly x: number;
  readonly z: number;
}

export interface PointResidual {
  readonly landmark_id: string;
  readonly image_error_px: number;
  readonly pitch_error_m: number;
  readonly inlier: boolean;
  readonly leave_one_out_px: number | null;
}

export interface CalibrationQuality {
  readonly rating: 'good' | 'fair' | 'poor' | 'unchecked';
  readonly point_count: number;
  readonly inlier_count: number;
  readonly rms_image_px: number;
  readonly max_image_px: number;
  readonly rms_pitch_m: number;
  readonly max_pitch_m: number;
  readonly coverage: number;
  readonly outlier_threshold_px: number;
}

export interface CalibrationFit {
  readonly status: 'ok' | 'insufficient_points' | 'degenerate';
  readonly method: 'exact' | 'least_squares' | 'ransac' | null;
  readonly homography_image_to_pitch: Matrix3 | null;
  readonly homography_pitch_to_image: Matrix3 | null;
  readonly residuals: readonly PointResidual[];
  readonly quality: CalibrationQuality | null;
  readonly warnings: readonly string[];
  readonly projected_markings: readonly {
    readonly marking_id: string;
    readonly polylines: readonly (readonly Point2[])[];
  }[];
  readonly projected_landmarks: readonly {
    readonly landmark_id: string;
    readonly u: number;
    readonly v: number;
  }[];
}

export interface CalibrationRecord {
  readonly schema_version: 1;
  readonly incident_id: string;
  readonly method: 'manual_correspondences';
  readonly updated_at: string;
  readonly frame: {
    readonly video_id: string;
    readonly pts: number;
    readonly time_exact: string;
    readonly frame_index: number;
    readonly width: number;
    readonly height: number;
  };
  readonly dimensions: PitchDimensions;
  readonly points: readonly CalibrationPoint[];
  readonly fit: CalibrationFit;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});
const calibrationUrl = (incidentId: string) =>
  `/api/incidents/${encodeURIComponent(incidentId)}/calibration`;

export function getPitchTemplate(signal?: AbortSignal): Promise<PitchTemplate> {
  return requestJson<PitchTemplate>('/api/calibration/template', { signal });
}

export function solveCalibration(
  width: number,
  height: number,
  points: readonly CalibrationPointInput[],
  signal?: AbortSignal,
): Promise<CalibrationFit> {
  return requestJson<CalibrationFit>('/api/calibration/solve', {
    ...json('POST', { width, height, points }),
    signal,
  });
}

export function getCalibration(incidentId: string, signal?: AbortSignal): Promise<CalibrationRecord> {
  return requestJson<CalibrationRecord>(calibrationUrl(incidentId), { signal });
}

export function saveCalibration(
  incidentId: string,
  points: readonly CalibrationPointInput[],
): Promise<CalibrationRecord> {
  return requestJson<CalibrationRecord>(calibrationUrl(incidentId), json('PUT', { points }));
}
