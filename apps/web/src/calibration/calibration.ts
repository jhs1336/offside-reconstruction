import type {
  CalibrationLineInput,
  CalibrationMethod,
  CalibrationPointInput,
  CameraModel,
  CorrectionResidual,
  Landmark,
  Matrix3,
  PitchDimensions,
  PitchLine,
  PitchTemplate,
  Point2,
} from './calibration-api';

/**
 * How the editor calibrates: `automatic` finds the pitch lines itself and
 * treats clicked points as corrections; `manual` fits a homography to the
 * clicked points and drawn lines alone.
 */
export type EditorMode = 'automatic' | 'manual';

/** What a click on the frame does in a manual calibration. */
export type ManualTool = 'points' | 'lines';

export interface SavedCalibration {
  readonly mode: EditorMode;
  readonly points: readonly CalibrationPointInput[];
  /** Manual only: the drawn lines. */
  readonly lines?: readonly CalibrationLineInput[];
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
  lines: readonly CalibrationLineInput[] = [],
): boolean {
  if (saved === null) return mode === 'automatic' || points.length > 0 || lines.length > 0;
  return (
    mode !== saved.mode ||
    !samePoints(points, saved.points) ||
    (mode === 'manual' && !sameLines(lines, saved.lines ?? [])) ||
    (mode === 'automatic' && swapEnds !== (saved.swapEnds ?? false))
  );
}

/** Add a drawn line, or replace the drawing of a line already drawn. */
export function upsertLine(
  lines: readonly CalibrationLineInput[],
  line: CalibrationLineInput,
): CalibrationLineInput[] {
  const i = lines.findIndex((l) => l.line_id === line.line_id);
  if (i < 0) return [...lines, line];
  return lines.map((l, j) => (j === i ? line : l));
}

export function removeLine(lines: readonly CalibrationLineInput[], lineId: string): CalibrationLineInput[] {
  return lines.filter((l) => l.line_id !== lineId);
}

export function sameLines(a: readonly CalibrationLineInput[], b: readonly CalibrationLineInput[]): boolean {
  return (
    a.length === b.length &&
    a.every(
      (l, i) =>
        l.line_id === b[i].line_id && l.u1 === b[i].u1 && l.v1 === b[i].v1 && l.u2 === b[i].u2 && l.v2 === b[i].v2,
    )
  );
}

/** Lines drawn shorter than this (source px) are ignored: draw along more of the line. */
export const MIN_LINE_PX = 8;

/** The next line not yet drawn, after `currentId` in template order; null when all are drawn. */
export function nextLine(
  lines: readonly PitchLine[],
  drawn: ReadonlySet<string>,
  currentId: string,
): string | null {
  const start = lines.findIndex((l) => l.id === currentId);
  for (let k = 1; k <= lines.length; k += 1) {
    const candidate = lines[(start + k) % lines.length];
    if (!drawn.has(candidate.id)) return candidate.id;
  }
  return null;
}

/** Lines in their template order, grouped for a <select>. */
export function groupLines(lines: readonly PitchLine[]): [string, PitchLine[]][] {
  const groups = new Map<string, PitchLine[]>();
  for (const l of lines) {
    const list = groups.get(l.group);
    if (list) list.push(l);
    else groups.set(l.group, [l]);
  }
  return [...groups.entries()];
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

/**
 * Remove the lens distortion from an image point: the one-coefficient
 * division model about the frame centre, normalised by half the diagonal
 * (the backend's hybrid_calibration.lens.undistort).
 */
export function undistortPoint(u: number, v: number, k: number, width: number, height: number): Point2 {
  if (k === 0) return [u, v];
  const cx = width / 2;
  const cy = height / 2;
  const s = Math.hypot(width, height) / 2;
  const dx = (u - cx) / s;
  const dy = (v - cy) / s;
  const f = 1 + k * (dx * dx + dy * dy);
  return [cx + (s * dx) / f, cy + (s * dy) / f];
}

/**
 * Pitch metres (x along, z across) under an image pixel: undistort, then
 * the inverse homography. Null above the horizon (the point maps behind
 * the camera).
 */
export function imageToPitch(
  pitchToImage: Matrix3,
  imageToPitchH: Matrix3,
  lensK: number,
  width: number,
  height: number,
  u: number,
  v: number,
): Point2 | null {
  const [a, b] = undistortPoint(u, v, lensK, width, height);
  const h = imageToPitchH;
  const w = h[2][0] * a + h[2][1] * b + h[2][2];
  if (Math.abs(w) < 1e-12) return null;
  const x = (h[0][0] * a + h[0][1] * b + h[0][2]) / w;
  const z = (h[1][0] * a + h[1][1] * b + h[1][2]) / w;
  const depth = pitchToImage[2][0] * x + pitchToImage[2][1] * z + pitchToImage[2][2];
  return depth > 0 && Number.isFinite(x) && Number.isFinite(z) ? [x, z] : null;
}

/** What the frame overlay can draw; each can be shown or hidden. */
export type OverlayLayer = 'predicted' | 'detected' | 'landmarks' | 'grid' | 'residuals';

export const OVERLAY_LAYERS: readonly { readonly id: OverlayLayer; readonly label: string; readonly hint: string }[] = [
  { id: 'predicted', label: 'Predicted lines', hint: 'The pitch markings drawn through the calibration.' },
  {
    id: 'detected',
    label: 'Detected lines',
    hint: 'Paint the line detector found (green); magenta dots are paint far from every predicted line.',
  },
  {
    id: 'landmarks',
    label: 'Landmarks',
    hint: 'Rings: where the calibration puts known pitch landmarks. Violet crosses: landmarks the network found.',
  },
  { id: 'grid', label: 'World grid', hint: 'Pitch coordinates every 5 m, labelled every 10 m (x along, z across).' },
  {
    id: 'residuals',
    label: 'Residuals',
    hint: 'From each detected point or click to where the calibration puts it, green (close) to red (far).',
  },
];

export const DEFAULT_LAYERS: ReadonlySet<OverlayLayer> = new Set<OverlayLayer>(['predicted', 'landmarks', 'residuals']);

/** A residual's colour class by its length, at 960 px wide. */
export function residualTone(errorPx: number, width: number): 'ok' | 'warn' | 'bad' {
  const at960 = (errorPx * 960) / width;
  if (at960 <= 2) return 'ok';
  if (at960 <= 5) return 'warn';
  return 'bad';
}
