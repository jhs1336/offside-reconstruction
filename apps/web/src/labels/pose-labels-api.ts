/**
 * Client for the pose labels (the backend's `pose_labels`): body landmarks
 * of about 100 incident players, labelled by hand as the truth 2D pose
 * models are scored on. Points are source pixels of the incident frame.
 */
import { requestJson } from '../video/api';

export type PoseLabelStatus = 'todo' | 'done' | 'skipped';

export interface PoseLabelTask {
  readonly id: string;
  readonly incident_id: string;
  readonly detection_id: string;
  readonly class_name: string;
  /** `x0, y0, x1, y1` in source pixels. */
  readonly box: readonly [number, number, number, number];
  readonly overlap: number;
  readonly crowded: boolean;
}

export interface PointLabel {
  readonly name: string;
  readonly u: number;
  readonly v: number;
  /** False: hidden, its place judged from the rest of the body. */
  readonly visible: boolean;
}

export interface PersonPoseLabels {
  readonly schema_version: 1;
  readonly task_id: string;
  readonly status: PoseLabelStatus;
  readonly points: readonly PointLabel[];
  readonly note: string;
  readonly updated_at: string | null;
}

export interface PoseLabelTaskSummary {
  readonly task: PoseLabelTask;
  readonly status: PoseLabelStatus;
  readonly points: number;
  readonly visible: number;
}

export interface PoseLabelOverview {
  readonly landmarks: readonly string[];
  readonly created_at: string;
  readonly tasks: readonly PoseLabelTaskSummary[];
}

export interface PoseLabelPerson {
  readonly task: PoseLabelTask;
  readonly labels: PersonPoseLabels;
}

const BASE = '/api/labels/pose';

export function getPoseLabelOverview(signal?: AbortSignal): Promise<PoseLabelOverview> {
  return requestJson<PoseLabelOverview>(BASE, { signal });
}

export function getPoseLabelPerson(taskId: string, signal?: AbortSignal): Promise<PoseLabelPerson> {
  return requestJson<PoseLabelPerson>(`${BASE}/${encodeURIComponent(taskId)}`, { signal });
}

export function savePoseLabels(
  taskId: string,
  body: { status: PoseLabelStatus; points: readonly PointLabel[]; note: string },
): Promise<PoseLabelPerson> {
  return requestJson<PoseLabelPerson>(`${BASE}/${encodeURIComponent(taskId)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ schema_version: 1, task_id: taskId, ...body }),
  });
}

/** What to click for each landmark, shown beside the frame. */
export const LANDMARK_HINTS: Readonly<Record<string, string>> = {
  head_top: 'Top of the skull (not the hair).',
  nose: 'Tip of the nose; hidden when facing away.',
  neck: 'Base of the throat, midway between the shoulders.',
  left_shoulder: "Centre of the player's left shoulder joint.",
  right_shoulder: "Centre of the player's right shoulder joint.",
  left_elbow: 'Centre of the left elbow.',
  right_elbow: 'Centre of the right elbow.',
  left_wrist: 'Centre of the left wrist.',
  right_wrist: 'Centre of the right wrist.',
  left_hip: 'Left hip joint: top of the thigh, inside the shorts.',
  right_hip: 'Right hip joint: top of the thigh, inside the shorts.',
  left_knee: 'Centre of the left knee.',
  right_knee: 'Centre of the right knee.',
  left_ankle: 'Centre of the left ankle (the ankle bone).',
  right_ankle: 'Centre of the right ankle (the ankle bone).',
  left_heel: 'Back of the left heel, at the bottom of the boot.',
  right_heel: 'Back of the right heel, at the bottom of the boot.',
  left_big_toe: 'Tip of the left boot.',
  right_big_toe: 'Tip of the right boot.',
};

/** Lines drawn between labelled landmarks. */
export const LABEL_BONES: readonly (readonly [string, string])[] = [
  ['head_top', 'neck'],
  ['neck', 'left_shoulder'],
  ['neck', 'right_shoulder'],
  ['left_shoulder', 'left_elbow'],
  ['left_elbow', 'left_wrist'],
  ['right_shoulder', 'right_elbow'],
  ['right_elbow', 'right_wrist'],
  ['left_shoulder', 'left_hip'],
  ['right_shoulder', 'right_hip'],
  ['left_hip', 'right_hip'],
  ['left_hip', 'left_knee'],
  ['left_knee', 'left_ankle'],
  ['right_hip', 'right_knee'],
  ['right_knee', 'right_ankle'],
  ['left_ankle', 'left_heel'],
  ['left_ankle', 'left_big_toe'],
  ['left_heel', 'left_big_toe'],
  ['right_ankle', 'right_heel'],
  ['right_ankle', 'right_big_toe'],
  ['right_heel', 'right_big_toe'],
];

export const pretty = (name: string) => name.replace(/_/g, ' ');

/** `points` with `name` placed at `u, v` (replacing any earlier one), in `order`. */
export function placePoint(
  points: readonly PointLabel[],
  order: readonly string[],
  point: PointLabel,
): PointLabel[] {
  const rest = points.filter((p) => p.name !== point.name);
  return [...rest, point].sort((a, b) => order.indexOf(a.name) - order.indexOf(b.name));
}

export function removePoint(points: readonly PointLabel[], name: string): PointLabel[] {
  return points.filter((p) => p.name !== name);
}

/** The first landmark after `current` (wrapping) that is neither placed nor in `left`; null when none is. */
export function nextToLabel(
  order: readonly string[],
  points: readonly PointLabel[],
  current: string,
  left: ReadonlySet<string> = new Set(),
): string | null {
  const placed = new Set(points.map((p) => p.name));
  const start = order.indexOf(current);
  for (let k = 1; k <= order.length; k++) {
    const name = order[(start + k) % order.length];
    if (!placed.has(name) && !left.has(name)) return name;
  }
  return null;
}

/** The region shown around a box: padded by `pad` of its height each side, at least `aspect` wide. */
export function viewRegion(
  box: readonly [number, number, number, number],
  pad = 0.3,
  aspect = 0.8,
): { x: number; y: number; w: number; h: number } {
  const [x0, y0, x1, y1] = box;
  const bh = y1 - y0;
  const h = bh * (1 + 2 * pad);
  const w = Math.max(x1 - x0 + 2 * pad * bh, h * aspect);
  return { x: (x0 + x1) / 2 - w / 2, y: (y0 + y1) / 2 - h / 2, w, h };
}
