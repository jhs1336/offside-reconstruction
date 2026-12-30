/**
 * Client for player/ball detection of stored incident frames.
 *
 * Every box and mask is in the incident frame's original pixels, origin at
 * the top-left corner (`source_pixels_top_left`), the same frame as the
 * annotations and calibration clicks. Masks are COCO run-length encoding:
 * runs alternate 0, 1, 0, … over the pixels column by column.
 */
import { apiUrl } from '../api-url';
import { requestJson } from '../video/api';

export type DetectionClass = 'player' | 'goalkeeper' | 'referee' | 'other_person' | 'person' | 'ball';

export interface BoundingBox {
  readonly x_min: number;
  readonly y_min: number;
  readonly x_max: number;
  readonly y_max: number;
}

export interface SegmentationMask {
  readonly encoding: 'coco_rle';
  /** [height, width] */
  readonly size: readonly [number, number];
  readonly counts: readonly number[];
  readonly area: number;
}

export interface Detection {
  readonly id: string;
  readonly class_name: DetectionClass;
  readonly confidence: number;
  readonly model_label: string;
  /** The model's score for every class it knows, for this same object. */
  readonly class_scores?: Readonly<Partial<Record<DetectionClass, number>>> | null;
  /** Set when a per-frame role limit moved the detection from this class. */
  readonly role_limited_from?: DetectionClass | null;
  /** Other network queries for the same object merged into this one. */
  readonly merged_duplicates?: number;
  /** Taken for whoever they stand behind at first, and brought back: as the frames around show both, or by the user. */
  readonly put_back?: 'tracks' | 'user' | null;
  /** The network's own class, when the kit check changed it. */
  readonly network_class?: DetectionClass | null;
  /** The kit-check rule that changed the class. */
  readonly role_rule?: RoleRule | null;
  /** The frame's main kit group (0 or 1) this person's kit belongs to. */
  readonly kit_group?: number | null;
  readonly box: BoundingBox;
  readonly mask: SegmentationMask | null;
  readonly mask_source: 'same_model' | 'matched_segmentation' | null;
  readonly mask_match_iou: number | null;
  /** `corrected` when the user set the role by hand. */
  readonly source: 'automatic' | 'corrected';
  /** For a corrected detection, the role the system had given it. */
  readonly automatic_class?: DetectionClass | null;
}

export type RoleRule = 'team_kit' | 'odd_kit' | 'keeper_position';

/** The roles a person can be given by hand. */
export type PersonRole = 'player' | 'goalkeeper' | 'referee' | 'other_person';

export interface ModelInfo {
  readonly role: 'detection' | 'segmentation';
  readonly architecture: string;
  readonly weights: string;
  readonly weights_sha256: string | null;
  readonly trained_on: string;
  readonly input_size: readonly [number, number];
  readonly labels: readonly string[];
}

export interface DetectorInfo {
  readonly name: string;
  readonly package: string;
  readonly package_version: string | null;
  readonly device: string;
  readonly models: readonly ModelInfo[];
  readonly keep_threshold: number;
  /** Same-kind boxes overlapping by this IoU were merged into one detection. */
  readonly duplicate_iou?: number | null;
  /** Per-class display thresholds measured by experiment, if any. */
  readonly thresholds: Readonly<Partial<Record<DetectionClass, number>>> | null;
  readonly classes: readonly DetectionClass[];
}

/** What the kit check did: roles checked against the kits in the frame. */
export interface KitCheckInfo {
  readonly people: number;
  readonly context: number;
  /** Main kit groups (teams) found: 0, 1 or 2. */
  readonly kit_groups: number;
  readonly changed: number;
  readonly rules: readonly string[];
  /** Whether pitch positions from the frame's calibration were used. */
  readonly positions?: boolean;
}

export interface FrameDetections {
  readonly schema_version: 1 | 2;
  readonly created_at: string;
  readonly image: {
    readonly width: number;
    readonly height: number;
    readonly pixel_sha256: string;
    readonly coordinate_frame: 'source_pixels_top_left';
  };
  readonly detector: DetectorInfo;
  readonly detections: readonly Detection[];
  /** People only a closer look at the frame showed: not among the detections until they are given a role. */
  readonly closer?: readonly Detection[];
  /** Boxes merged into another person's: the same person found twice, or someone behind them. Not among the detections either. */
  readonly merged?: readonly Detection[];
  /** Set when the network's roles were checked against the kits in the frame. */
  readonly kit_check?: KitCheckInfo | null;
  readonly warnings: readonly string[];
  readonly elapsed_s: number;
}

export interface DetectionRecord {
  readonly schema_version: 1;
  readonly incident_id: string;
  readonly created_at: string;
  readonly frame: {
    readonly pts: number;
    readonly time_exact: string;
    readonly frame_index: number;
    readonly pixel_sha256: string;
  };
  /** When the calibration used for pitch positions was saved, if one was used. */
  readonly calibration_updated_at?: string | null;
  /** When the user last corrected a role. */
  readonly corrected_at?: string | null;
  readonly result: FrameDetections;
}

export interface DetectionStatus {
  readonly available: boolean;
  readonly model: 'roles' | 'pretrained' | null;
  readonly roles: boolean;
  readonly loaded: boolean;
  readonly message: string | null;
}

const incidentDetectionUrl = (id: string) => `/api/incidents/${encodeURIComponent(id)}/detection`;

export function getDetectionStatus(signal?: AbortSignal): Promise<DetectionStatus> {
  return requestJson<DetectionStatus>('/api/detection', { signal });
}

export function warmUpDetection(): Promise<DetectionStatus> {
  return requestJson<DetectionStatus>('/api/detection/warm-up', { method: 'POST' });
}

/** Go on without the detector: nobody is found, and everyone is added by hand. What was found before stays. */
export const placeByHand = (incidentId: string) => requestJson<DetectionRecord>(`${incidentDetectionUrl(incidentId)}/by-hand`, { method: 'POST' });

/** Run the detector on the incident's stored frame; the result is saved. */
export function runDetection(incidentId: string, signal?: AbortSignal): Promise<DetectionRecord> {
  return requestJson<DetectionRecord>(incidentDetectionUrl(incidentId), { method: 'POST', signal });
}

export function getDetections(incidentId: string, signal?: AbortSignal): Promise<DetectionRecord> {
  return requestJson<DetectionRecord>(incidentDetectionUrl(incidentId), { signal });
}

const roleUrl = (incidentId: string, detectionId: string) =>
  `${incidentDetectionUrl(incidentId)}/detections/${encodeURIComponent(detectionId)}/role`;

/** Set a detected person's role by hand; returns the saved detections. */
export function setRole(incidentId: string, detectionId: string, role: PersonRole): Promise<DetectionRecord> {
  return requestJson<DetectionRecord>(roleUrl(incidentId, detectionId), {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ class_name: role }),
  });
}

/** Undo a hand correction: back to the automatic role. */
export function resetRole(incidentId: string, detectionId: string): Promise<DetectionRecord> {
  return requestJson<DetectionRecord>(roleUrl(incidentId, detectionId), { method: 'DELETE' });
}

export function detectionDebugUrl(incidentId: string, createdAt: string): string {
  return apiUrl(`${incidentDetectionUrl(incidentId)}/debug.png?t=${encodeURIComponent(createdAt)}`);
}
