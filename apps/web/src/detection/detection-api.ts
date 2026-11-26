/**
 * Client for player/ball detection of stored incident frames.
 *
 * Every box and mask is in the incident frame's original pixels, origin at
 * the top-left corner (`source_pixels_top_left`), the same frame as the
 * annotations and calibration clicks. Masks are COCO run-length encoding:
 * runs alternate 0, 1, 0, … over the pixels column by column.
 */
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
  readonly box: BoundingBox;
  readonly mask: SegmentationMask | null;
  readonly mask_source: 'same_model' | 'matched_segmentation' | null;
  readonly mask_match_iou: number | null;
  readonly source: 'automatic';
}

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
  /** Per-class display thresholds measured by experiment, if any. */
  readonly thresholds: Readonly<Partial<Record<DetectionClass, number>>> | null;
  readonly classes: readonly DetectionClass[];
}

export interface FrameDetections {
  readonly schema_version: 1;
  readonly created_at: string;
  readonly image: {
    readonly width: number;
    readonly height: number;
    readonly pixel_sha256: string;
    readonly coordinate_frame: 'source_pixels_top_left';
  };
  readonly detector: DetectorInfo;
  readonly detections: readonly Detection[];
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

/** Run the detector on the incident's stored frame; the result is saved. */
export function runDetection(incidentId: string, signal?: AbortSignal): Promise<DetectionRecord> {
  return requestJson<DetectionRecord>(incidentDetectionUrl(incidentId), { method: 'POST', signal });
}

export function getDetections(incidentId: string, signal?: AbortSignal): Promise<DetectionRecord> {
  return requestJson<DetectionRecord>(incidentDetectionUrl(incidentId), { signal });
}

export function detectionDebugUrl(incidentId: string, createdAt: string): string {
  return `${incidentDetectionUrl(incidentId)}/debug.png?t=${encodeURIComponent(createdAt)}`;
}
