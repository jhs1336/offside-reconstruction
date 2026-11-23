import type {
  CalibrationMethod,
  CalibrationPointInput,
  CameraModel,
  CorrectionResidual,
  Landmark,
  Matrix3,
  PitchDimensions,
  PitchTemplate,
  Point2,
} from './calibration-api';

/**
 * How the editor calibrates: `automatic` finds the pitch lines itself and
 * treats clicked points as corrections; `manual` fits a homography to the
 * clicked points alone.
 */
export type EditorMode = 'automatic' | 'manual';

export interface SavedCalibration {
  readonly mode: EditorMode;
  readonly points: readonly CalibrationPointInput[];
  /** Automatic only: the user turned the pitch end for end. */
  readonly swapEnds?: boolean;
}

export function editorModeOf(method: CalibrationMethod): EditorMode {
  return method === 'automatic' ? 'automatic' : 'manual';
}

/**
 * True when the editor holds something not saved. A fresh automatic
 * calibration counts as unsaved even before any correction.
 */
export function hasUnsavedChanges(
  mode: EditorMode,
  points: readonly CalibrationPointInput[],
  saved: SavedCalibration | null,
  swapEnds = false,
): boolean {
  if (saved === null) return mode === 'automatic' || points.length > 0;
  return (
    mode !== saved.mode ||
    !samePoints(points, saved.points) ||
    (mode === 'automatic' && swapEnds !== (saved.swapEnds ?? false))
  );
}

/**
 * Every landmark a user can click: the ground template's, then the goal
 * frames' (above the ground, `y` set), which only the camera uses.
 */
export function pickableLandmarks(template: PitchTemplate): Landmark[] {
  const goal = (template.goal_landmarks ?? []).map(
    (g): Landmark => ({ id: g.id, name: g.name, group: g.group, x: g.x, z: g.z, y: g.y, lines: [], approximate: false }),
  );
  return [...template.landmarks, ...goal];
}

/** True for a landmark above the ground (a goal frame's). */
export function isAboveGround(landmark: Landmark | null | undefined): boolean {
  return (landmark?.y ?? 0) > 0;
}

/** Where the camera puts each clicked landmark (for goal-frame clicks). */
export function cameraPredictions(camera: CameraModel | null | undefined): Map<string, Point2> {
  const out = new Map<string, Point2>();
  for (const c of camera?.quality?.clicks ?? []) {
    if (c.fitted_u !== null && c.fitted_v !== null) out.set(c.landmark_id, [c.fitted_u, c.fitted_v]);
  }
  return out;
}

/** Where a manual homography puts each placed landmark. */
export function manualPredictions(
  h: Matrix3 | null,
  landmarks: readonly Landmark[],
  points: readonly CalibrationPointInput[],
): Map<string, Point2> {
  const out = new Map<string, Point2>();
  if (h === null) return out;
  const byId = new Map(landmarks.map((l) => [l.id, l]));
  for (const p of points) {
    const l = byId.get(p.landmark_id);
    // The ground homography cannot place a point above the ground.
    const mapped = l && !isAboveGround(l) ? applyHomography(h, l.x, l.z) : null;
    if (mapped !== null) out.set(p.landmark_id, mapped);
  }
  return out;
}

/** Where the automatic calibration puts each corrected landmark (with the lens). */
export function automaticPredictions(corrections: readonly CorrectionResidual[]): Map<string, Point2> {
  const out = new Map<string, Point2>();
  for (const c of corrections) {
    if (c.fitted_u !== null && c.fitted_v !== null) out.set(c.landmark_id, [c.fitted_u, c.fitted_v]);
  }
  return out;
}

/**
 * Map (a, b) through a row-major 3x3 homography. Null when the point maps
 * to the horizon (projective depth 0) or behind it.
 */
export function applyHomography(h: Matrix3, a: number, b: number): Point2 | null {
  const w = h[2][0] * a + h[2][1] * b + h[2][2];
  if (!(w > 1e-12)) return null;
  return [(h[0][0] * a + h[0][1] * b + h[0][2]) / w, (h[1][0] * a + h[1][1] * b + h[1][2]) / w];
}

/**
 * Where the pitch outline sits in `assets/pitch.png` (1280x812), measured
 * from the centres of its painted lines. The drawing is to scale, so pitch
 * metres map to diagram pixels linearly: x to the right, z down.
 */
export const DIAGRAM = {
  width: 1280,
  height: 812,
  left: 40.5,
  top: 20.5,
  right: 1238.5,
  bottom: 790.5,
} as const;

export function pitchToDiagram(
  x: number,
  z: number,
  d: Pick<PitchDimensions, 'length' | 'width'>,
): Point2 {
  return [
    DIAGRAM.left + (x / d.length) * (DIAGRAM.right - DIAGRAM.left),
    DIAGRAM.top + (z / d.width) * (DIAGRAM.bottom - DIAGRAM.top),
  ];
}

/** SVG path data for a polyline. */
export function pathData(points: readonly Point2[]): string {
  return points
    .map(([a, b], i) => `${i === 0 ? 'M' : 'L'}${a.toFixed(2)} ${b.toFixed(2)}`)
    .join(' ');
}

/** Add a point, or move it if its landmark is already placed. */
export function upsertPoint(
  points: readonly CalibrationPointInput[],
  point: CalibrationPointInput,
): CalibrationPointInput[] {
  const i = points.findIndex((p) => p.landmark_id === point.landmark_id);
  if (i < 0) return [...points, point];
  return points.map((p, j) => (j === i ? point : p));
}

export function removePoint(
  points: readonly CalibrationPointInput[],
  landmarkId: string,
): CalibrationPointInput[] {
  return points.filter((p) => p.landmark_id !== landmarkId);
}

/**
 * After placing `currentId`, the next unplaced landmark in the same group
 * (wrapping round), so the corners of a penalty area can be clicked in turn.
 * Null when the whole group is placed.
 */
export function nextLandmark(
  landmarks: readonly Landmark[],
  placed: ReadonlySet<string>,
  currentId: string,
): string | null {
  const current = landmarks.find((l) => l.id === currentId);
  if (current === undefined) return null;
  const group = landmarks.filter((l) => l.group === current.group);
  const start = group.findIndex((l) => l.id === currentId);
  for (let k = 1; k < group.length; k += 1) {
    const candidate = group[(start + k) % group.length];
    if (!placed.has(candidate.id)) return candidate.id;
  }
  return null;
}

/**
 * The landmark to select after a click places `placedId`. Moving a point
 * that was already placed keeps it selected so it can be nudged again;
 * placing a new one moves on to the next unplaced landmark in its group.
 */
export function landmarkAfterPlacing(
  landmarks: readonly Landmark[],
  before: readonly CalibrationPointInput[],
  after: readonly CalibrationPointInput[],
  placedId: string,
): string {
  if (before.some((p) => p.landmark_id === placedId)) return placedId;
  const done = new Set(after.map((p) => p.landmark_id));
  return nextLandmark(landmarks, done, placedId) ?? placedId;
}

/** Landmarks in their template order, grouped for a <select>. */
export function groupLandmarks(landmarks: readonly Landmark[]): [string, Landmark[]][] {
  const groups = new Map<string, Landmark[]>();
  for (const l of landmarks) {
    const list = groups.get(l.group);
    if (list) list.push(l);
    else groups.set(l.group, [l]);
  }
  return [...groups.entries()];
}

export function samePoints(
  a: readonly CalibrationPointInput[],
  b: readonly CalibrationPointInput[],
): boolean {
  return (
    a.length === b.length &&
    a.every((p, i) => p.landmark_id === b[i].landmark_id && p.u === b[i].u && p.v === b[i].v)
  );
}
