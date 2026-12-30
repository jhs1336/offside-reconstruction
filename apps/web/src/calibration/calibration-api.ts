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
 *
 * Both kinds also carry the camera (`CameraModel`): p ~ K [R | t] P for any
 * world point P = (x, y, z), y up, with the same lens. Goal-frame landmarks
 * stand above the ground (y > 0) and are used by the camera only.
 *
 * Every calibration also carries its validation (`CalibrationValidation`):
 * its errors against the frame's detected lines and landmarks and the
 * clicks, and whether it may be accepted without a person checking it.
 */
import { apiUrl } from '../api-url';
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
  /** Height above the ground, metres: set for goal-frame landmarks only. */
  readonly y?: number;
}

/** A landmark on a goal frame, above the ground. */
export interface GoalLandmark {
  readonly id: string;
  readonly name: string;
  readonly group: string;
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

export interface Marking {
  readonly id: string;
  readonly name: string;
  readonly points: readonly Point2[];
}

/**
 * A straight painted line a user can draw over (manual calibration): the
 * infinite line through `a` and `b`, pitch metres. Only where it runs
 * matters, not where a drawing of it starts or stops.
 */
export interface PitchLine {
  readonly id: string;
  readonly name: string;
  readonly group: string;
  readonly a: Point2;
  readonly b: Point2;
  /** The template marking it belongs to. */
  readonly marking_id: string;
}

export interface PitchTemplate {
  readonly dimensions: PitchDimensions;
  readonly landmarks: readonly Landmark[];
  readonly markings: readonly Marking[];
  /** Goal-frame landmarks, used by the camera only. */
  readonly goal_landmarks?: readonly GoalLandmark[];
  /** Straight lines that can be drawn over: manual correspondences, or corrections to an automatic calibration. */
  readonly lines?: readonly PitchLine[];
}

/** A line drawn over the visible stretch of a painted line, source pixels. */
export interface CalibrationLineInput {
  readonly line_id: string;
  readonly u1: number;
  readonly v1: number;
  readonly u2: number;
  readonly v2: number;
}

export interface CalibrationLine extends CalibrationLineInput {
  readonly x1: number;
  readonly z1: number;
  readonly x2: number;
  readonly z2: number;
  /** A football field's line, which moves with the field's offset. */
  readonly football?: boolean;
}

/** How far the fit moved the football field from its start (the two fields centred), and whether that was measured. */
export interface FootballPlacement {
  readonly shift_x_m: number;
  readonly shift_z_m: number;
  readonly x_sd_m: number | null;
  readonly z_sd_m: number | null;
  readonly x_measured: boolean;
  readonly z_measured: boolean;
}

export interface LineResidual {
  readonly line_id: string;
  /** The drawn line's worse end: its distance from the fitted line, px. */
  readonly image_error_px: number;
  readonly rms_image_px: number;
  readonly inlier: boolean;
  readonly leave_one_out_px: number | null;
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
  /** Height above the ground; 0 for ground landmarks. */
  readonly y?: number;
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
  /** Drawn lines, and those kept. */
  readonly line_count?: number;
  readonly line_inlier_count?: number;
  /**
   * Fits with drawn lines: how far (px) the pitch could move where the
   * points and lines are, for clicks about 1 px off. Large means loose.
   */
  readonly spread_px?: number | null;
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

/**
 * The pitch size a manual fit settled on. Each of the length and width is
 * measured when the points and lines pin it down; otherwise it stays at the
 * size given and is not known. `*_fixed`: entered for the video and held.
 */
export interface PitchSizeFit {
  readonly length_m: number;
  readonly width_m: number;
  readonly length_sd_m: number | null;
  readonly width_sd_m: number | null;
  readonly length_measured: boolean;
  readonly width_measured: boolean;
  readonly length_fixed: boolean;
  readonly width_fixed: boolean;
}

export interface CalibrationFit {
  readonly status: 'ok' | 'insufficient_points' | 'degenerate';
  readonly method: 'exact' | 'least_squares' | 'ransac' | null;
  readonly homography_image_to_pitch: Matrix3 | null;
  readonly homography_pitch_to_image: Matrix3 | null;
  readonly residuals: readonly PointResidual[];
  /** One per drawn line. */
  readonly line_residuals?: readonly LineResidual[];
  readonly quality: CalibrationQuality | null;
  readonly warnings: readonly string[];
  readonly projected_markings: readonly ProjectedMarking[];
  readonly projected_landmarks: readonly ProjectedLandmark[];
  /** The pitch size the fit used, and which parts of it were measured. */
  readonly dimensions?: PitchDimensions | null;
  readonly size?: PitchSizeFit | null;
  /** With football lines: where the football field ended up. */
  readonly football?: FootballPlacement | null;
}

/** A manual fit and the camera behind it (null until it can be fitted). */
export interface ManualCalibration extends CalibrationFit {
  readonly camera?: CameraModel | null;
  /** Null before any point is placed. */
  readonly validation?: CalibrationValidation | null;
}
/** Summary of a set of image distances, px. */
export interface ResidualStats {
  readonly count: number;
  readonly rms_px: number | null;
  readonly median_px: number | null;
  readonly p90_px: number | null;
  readonly max_px: number | null;
}

/** A landmark found in the image (by the network, or clicked) and where the calibration puts it. */
export interface LandmarkResidual {
  readonly landmark_id: string;
  readonly source: 'network' | 'click';
  readonly u: number;
  readonly v: number;
  readonly predicted_u: number | null;
  readonly predicted_v: number | null;
  readonly error_px: number | null;
  /** World position, metres (y up). */
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly confidence: number;
}

export interface ResidualVector {
  readonly u: number;
  readonly v: number;
  readonly to_u: number;
  readonly to_v: number;
  readonly error_px: number;
}

/** A line of constant pitch x or z drawn through the calibration. */
export interface GridLine {
  readonly axis: 'x' | 'z';
  readonly value_m: number;
  readonly polylines: readonly (readonly Point2[])[];
}

export interface GridLabel {
  readonly x: number;
  readonly z: number;
  readonly u: number;
  readonly v: number;
}

export interface ValidationCheck {
  readonly id: string;
  readonly label: string;
  readonly value: number | null;
  readonly threshold: number;
  /** max: must not exceed the threshold; min: must reach it. */
  readonly kind: 'max' | 'min';
  readonly passed: boolean;
}

/** How often this decision was wrong on held-out frames (see the experiment write-up). */
export interface Reliability {
  readonly frames: number;
  readonly wrong: number;
  readonly wrong_rate: number;
  readonly wrong_rate_low: number;
  readonly wrong_rate_high: number;
  readonly tolerance_px: number;
  readonly split: string;
}

export type ValidationDecision = 'accepted' | 'needs_review' | 'failed';

/**
 * A calibration checked against what the detectors found in its frame:
 * reprojection errors, whether it may be accepted without a person
 * checking it, and what to draw. Pixels are source pixels.
 */
export interface CalibrationValidation {
  readonly method: 'automatic' | 'manual';
  readonly evidence: 'network_and_classical' | 'classical' | 'clicks_only';
  readonly image_width: number;
  readonly image_height: number;
  readonly acceptance: {
    readonly decision: ValidationDecision;
    /** rule: the experiment-tuned rule decided; user: a person placed points, so it only advises. */
    readonly basis: 'rule' | 'user';
    readonly checks: readonly ValidationCheck[];
    readonly reasons: readonly string[];
    readonly reliability: Reliability | null;
  };
  readonly landmarks: readonly LandmarkResidual[];
  readonly landmark_stats: ResidualStats;
  readonly click_stats: ResidualStats;
  readonly lines: readonly { readonly class_id: string; readonly stats: ResidualStats }[];
  readonly line_stats: ResidualStats;
  readonly any_line_stats: ResidualStats;
  readonly explained_share: number | null;
  readonly explained_px: number;
  readonly predicted_coverage: number | null;
  readonly uncertainty_p90_px: number | null;
  readonly overlay: {
    readonly detected_segments: readonly (readonly number[])[];
    readonly line_residuals: readonly ResidualVector[];
    readonly unexplained_points: readonly Point2[];
    readonly world_grid: readonly GridLine[];
    readonly grid_labels: readonly GridLabel[];
  };
  readonly warnings: readonly string[];
}


export type CalibrationMethod = 'manual_correspondences' | 'automatic';
export type Confidence = 'high' | 'medium' | 'low';
export type CameraRating = 'good' | 'usable' | 'poor';
export type Vector3 = readonly [number, number, number];

/** How the camera treats one landmark the user clicked. */
export interface CameraClick {
  readonly landmark_id: string;
  readonly u: number;
  readonly v: number;
  readonly fitted_u: number | null;
  readonly fitted_v: number | null;
  readonly image_error_px: number | null;
}

/**
 * The camera behind a calibration: world (x, y, z) metres, x along the
 * pitch, y up, z across from the top touchline, to image pixels as
 * distort(K [R | t] P). Uncertainties are one sigma.
 */
export interface CameraModel {
  readonly status: 'ok' | 'failed';
  readonly image_width: number;
  readonly image_height: number;
  readonly intrinsics: {
    readonly focal_px: number;
    readonly principal_point: Point2;
    readonly skew: number;
    readonly pixel_aspect: number;
    readonly matrix: Matrix3;
    /** Horizontal and vertical. */
    readonly fov_deg: Point2;
  } | null;
  readonly lens: {
    readonly model: 'division';
    readonly k: number;
    readonly centre: Point2;
    readonly radius_px: number;
  } | null;
  readonly pose: {
    readonly rotation_world_to_camera: Matrix3;
    readonly translation: Vector3;
    /** Camera centre: along the pitch, height, across the pitch. */
    readonly position_m: Vector3;
    readonly pan_deg: number;
    readonly tilt_deg: number;
    readonly roll_deg: number;
  } | null;
  readonly projection_matrix: readonly (readonly number[])[] | null;
  readonly uncertainty: {
    /** Of the focal length, as a fraction of it. */
    readonly focal_relative: number;
    readonly fov_deg: number;
    readonly position_m: Vector3;
    readonly pan_deg: number;
    readonly tilt_deg: number;
    readonly roll_deg: number;
    /** 90th percentile over the visible pitch, px. */
    readonly ground_px: number | null;
    /** Where the top of a 1.8 m vertical lands relative to its foot, px. */
    readonly height_px: number | null;
    readonly parameters: readonly string[];
    readonly covariance: readonly (readonly number[])[];
  } | null;
  readonly quality: {
    readonly rating: CameraRating;
    readonly ground_rms_px: number | null;
    readonly goal_rms_px: number | null;
    readonly goal_structures: readonly string[];
    readonly homography_agreement_px: number | null;
    readonly clicks: readonly CameraClick[];
  } | null;
  /** measured: the frame fixed it; prior: a typical broadcast value; given: supplied. */
  readonly focal_source: 'measured' | 'prior' | 'given' | null;
  readonly focal_start: 'given' | 'homography' | 'vertical' | 'prior' | null;
  readonly focal_candidates: Readonly<Record<string, number>>;
  readonly position_source: 'frame' | 'other_frames' | null;
  readonly evidence: readonly string[];
  readonly assumptions: readonly string[];
  /** Written for the user. */
  readonly warnings: readonly string[];
  /** Posts and crossbars drawn through the camera; empty when stored. */
  readonly projected_goal_frames: readonly ProjectedMarking[];
}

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

/** How the automatic calibration treats one straight line the user drew over to correct it. */
export interface LineCorrectionResidual {
  readonly line_id: string;
  readonly u1: number;
  readonly v1: number;
  readonly u2: number;
  readonly v2: number;
  /** How far the fitted line passes from the farther drawn end (px); null when behind the camera. */
  readonly image_error_px: number | null;
  /** False when the fit misses the line by enough to warn about it. */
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
  readonly camera: CameraModel | null;
  /** network: the network's names drove the fit; geometry: the lines' geometry alone. */
  readonly names_from?: 'network' | 'geometry';
  /** Which end is which: as detected, or turned end for end. */
  readonly ends?: 'as_detected' | 'swapped_by_user' | 'swapped_to_match_other_frames';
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
  /** Lines the user drew to correct the fit (absent from older backends). */
  readonly line_corrections?: readonly LineCorrectionResidual[];
  readonly hypothesis: string | null;
  readonly model: string;
  /** Written for the user. */
  readonly warnings: readonly string[];
  readonly timings_ms: Readonly<Record<string, number>>;
  readonly validation?: CalibrationValidation | null;
}

export interface AutomaticCalibrationStatus {
  readonly available: boolean;
  readonly model: string;
  /** Why it is unavailable, written for the user. */
  readonly message: string | null;
}

export interface CalibrationRecord {
  readonly schema_version: 4;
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
  /** The drawn lines: manual correspondences, or automatic corrections. */
  readonly lines?: readonly CalibrationLine[];
  readonly homography_pitch_to_image: Matrix3;
  readonly homography_image_to_pitch: Matrix3;
  readonly lens_k: number;
  /** Manual only. */
  readonly fit: CalibrationFit | null;
  /** Automatic only. */
  readonly automatic: AutomaticCalibration | null;
  /** Either method; null when none could be recovered or the record is older. */
  readonly camera?: CameraModel | null;
  /** At save time, without the overlay (the debug image has it); null for older records. */
  readonly validation?: CalibrationValidation | null;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});
const calibrationUrl = (incidentId: string) =>
  `/api/incidents/${encodeURIComponent(incidentId)}/calibration`;

/** The template; with a football `standard`, the football field's lines too (group "American football field"). */
export function getPitchTemplate(signal?: AbortSignal, football?: string | null): Promise<PitchTemplate> {
  const query = football ? `?football=${encodeURIComponent(football)}` : '';
  return requestJson<PitchTemplate>(`/api/calibration/template${query}`, { signal });
}

export function solveCalibration(
  width: number,
  height: number,
  points: readonly CalibrationPointInput[],
  signal?: AbortSignal,
): Promise<ManualCalibration> {
  return requestJson<ManualCalibration>('/api/calibration/solve', {
    ...json('POST', { width, height, points }),
    signal,
  });
}

/**
 * Fit a manual calibration of a stored incident's frame, validated against
 * the lines detected in the frame. Nothing is saved.
 */
export function solveIncidentCalibration(
  incidentId: string,
  points: readonly CalibrationPointInput[],
  signal?: AbortSignal,
  lines: readonly CalibrationLineInput[] = [],
): Promise<ManualCalibration> {
  return requestJson<ManualCalibration>(`${calibrationUrl(incidentId)}/solve`, {
    ...json('POST', lines.length > 0 ? { points, lines } : { points }),
    signal,
  });
}

/** The saved calibration's debug image (PNG); `version` defeats the browser cache. */
export function calibrationDebugUrl(incidentId: string, version = ''): string {
  return apiUrl(`${calibrationUrl(incidentId)}/debug.png${version ? `?v=${encodeURIComponent(version)}` : ''}`);
}

export function getCalibration(incidentId: string, signal?: AbortSignal): Promise<CalibrationRecord> {
  return requestJson<CalibrationRecord>(calibrationUrl(incidentId), { signal });
}

export function saveCalibration(
  incidentId: string,
  points: readonly CalibrationPointInput[],
  method: CalibrationMethod = 'manual_correspondences',
  swapEnds = false,
  lines: readonly CalibrationLineInput[] = [],
): Promise<CalibrationRecord> {
  const body = {
    method,
    points,
    ...(lines.length > 0 ? { lines } : {}),
    ...(method === 'automatic' && swapEnds ? { swap_ends: true } : {}),
  };
  return requestJson<CalibrationRecord>(calibrationUrl(incidentId), json('PUT', body));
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
 * corrections (clicked landmarks and drawn lines), turned end for end when
 * `swapEnds`. Nothing is saved.
 */
export function solveAutomatic(
  incidentId: string,
  points: readonly CalibrationPointInput[],
  signal?: AbortSignal,
  swapEnds = false,
  lines: readonly CalibrationLineInput[] = [],
): Promise<AutomaticCalibration> {
  const body = {
    points,
    ...(lines.length > 0 ? { lines } : {}),
    ...(swapEnds ? { swap_ends: true } : {}),
  };
  return requestJson<AutomaticCalibration>(`${calibrationUrl(incidentId)}/automatic`, {
    ...json('POST', body),
    signal,
  });
}
