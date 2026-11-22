/**
 * Client for pitch calibration, manual and automatic. Points carry only a
 * landmark ID and the clicked source pixel; the backend supplies each
 * landmark's pitch position, so a stored point cannot have a mismatched
 * coordinate.
 *
 * Pitch frame: metres, x along the length from the left goal line, z across
 * the width from the top touchline (world point (x, 0, z)).
 * Homographies are row-major 3x3: [x, z, 1] ~ H_image_to_pitch [u, v, 1].
 * An automatic calibration also has a lens coefficient `lens_k`: pitch maps
 * to the image as distort(H_pitch_to_image [x, z, 1]) (see the backend's
 * hybrid_calibration.lens); manual calibrations have lens_k = 0.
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

/** A pitch marking drawn through a calibration, in source pixels. */
export interface ProjectedMarking {
  readonly marking_id: string;
  readonly polylines: readonly (readonly Point2[])[];
}

export interface ProjectedLandmark {
  readonly landmark_id: string;
  readonly u: number;
  readonly v: number;
}

export interface CalibrationFit {
  readonly status: 'ok' | 'insufficient_points' | 'degenerate';
  readonly method: 'exact' | 'least_squares' | 'ransac' | null;
  readonly homography_image_to_pitch: Matrix3 | null;
  readonly homography_pitch_to_image: Matrix3 | null;
  readonly residuals: readonly PointResidual[];
  readonly quality: CalibrationQuality | null;
  readonly warnings: readonly string[];
  readonly projected_markings: readonly ProjectedMarking[];
  readonly projected_landmarks: readonly ProjectedLandmark[];
}

export type CalibrationMethod = 'manual_correspondences' | 'automatic';
export type Confidence = 'high' | 'medium' | 'low';

/** How the automatic calibration treats one landmark the user clicked. */
export interface CorrectionResidual {
  readonly landmark_id: string;
  readonly u: number;
  readonly v: number;
  /** Where the calibration puts the landmark; null when behind the camera. */
  readonly fitted_u: number | null;
  readonly fitted_v: number | null;
  readonly image_error_px: number | null;
  /** False when the fit misses the click by enough to warn about it. */
  readonly followed: boolean;
}

export interface AutomaticQuality {
  readonly support_points: number;
  readonly markings_seen: number;
  readonly residual_rms_px: number | null;
  readonly uncertainty_p90_px: number | null;
  readonly uncertainty_max_px: number | null;
  readonly keypoint_agreement: number;
  readonly line_agreement: number;
  readonly keypoints_contradicting: number;
  readonly axis_angle_error_deg: number | null;
}

/** The backend's hybrid automatic calibration of one frame. */
export interface AutomaticCalibration {
  readonly method: 'hybrid';
  readonly status: 'ok' | 'failed';
  /** null when no calibration was found. */
  readonly confidence: Confidence | null;
  readonly image_width: number;
  readonly image_height: number;
  readonly homography_pitch_to_image: Matrix3 | null;
  readonly homography_image_to_pitch: Matrix3 | null;
  readonly lens_k: number;
  readonly dimensions: PitchDimensions | null;
  /** True when the pitch size was measured from the frame. */
  readonly dimensions_measured: boolean;
  readonly camera: {
    readonly focal_px: number;
    /** Along the length, across the width (template z), and height, metres. */
    readonly position_m: readonly [number, number, number];
  } | null;
  readonly quality: AutomaticQuality | null;
  readonly markings: readonly {
    readonly class_id: string;
    readonly points: number;
    readonly rms_px: number | null;
    readonly source: 'classical' | 'network';
  }[];
  /** Drawn with the lens, so they follow the painted lines. */
  readonly projected_markings: readonly ProjectedMarking[];
  readonly projected_landmarks: readonly ProjectedLandmark[];
  readonly corrections: readonly CorrectionResidual[];
  readonly hypothesis: string | null;
  readonly model: string;
  /** Written for the user. */
  readonly warnings: readonly string[];
  readonly timings_ms: Readonly<Record<string, number>>;
}

export interface AutomaticCalibrationStatus {
  readonly available: boolean;
  readonly model: string;
  /** Why it is unavailable, written for the user. */
  readonly message: string | null;
}

export interface CalibrationRecord {
  readonly schema_version: 2;
  readonly incident_id: string;
  readonly method: CalibrationMethod;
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
  /** Manual: the correspondences. Automatic: the user's corrections. */
  readonly points: readonly CalibrationPoint[];
  readonly homography_pitch_to_image: Matrix3;
  readonly homography_image_to_pitch: Matrix3;
  readonly lens_k: number;
  /** Manual only. */
  readonly fit: CalibrationFit | null;
  /** Automatic only. */
  readonly automatic: AutomaticCalibration | null;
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
  method: CalibrationMethod = 'manual_correspondences',
): Promise<CalibrationRecord> {
  return requestJson<CalibrationRecord>(calibrationUrl(incidentId), json('PUT', { method, points }));
}

export function getAutomaticStatus(signal?: AbortSignal): Promise<AutomaticCalibrationStatus> {
  return requestJson<AutomaticCalibrationStatus>('/api/calibration/automatic', { signal });
}

/** Start loading the automatic calibration's model so the first frame is quicker. */
export function warmUpAutomatic(signal?: AbortSignal): Promise<AutomaticCalibrationStatus> {
  return requestJson<AutomaticCalibrationStatus>('/api/calibration/automatic/warm-up', {
    method: 'POST',
    signal,
  });
}

/**
 * Calibrate the incident's frame automatically, refitted through the user's
 * corrections. Nothing is saved.
 */
export function solveAutomatic(
  incidentId: string,
  points: readonly CalibrationPointInput[],
  signal?: AbortSignal,
): Promise<AutomaticCalibration> {
  return requestJson<AutomaticCalibration>(`${calibrationUrl(incidentId)}/automatic`, {
    ...json('POST', { points }),
    signal,
  });
}
