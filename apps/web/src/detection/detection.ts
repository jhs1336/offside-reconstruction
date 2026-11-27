/**
 * Pure helpers for showing detections: which are shown at a threshold,
 * class names and colours, and masks as SVG paths in source pixels.
 */
import type {
  BoundingBox,
  Detection,
  DetectionClass,
  DetectorInfo,
  PersonRole,
  RoleRule,
  SegmentationMask,
} from './detection-api';

export const CLASS_ORDER: readonly DetectionClass[] = [
  'player',
  'goalkeeper',
  'referee',
  'other_person',
  'person',
  'ball',
];

export const CLASS_LABEL: Record<DetectionClass, string> = {
  player: 'Player',
  goalkeeper: 'Goalkeeper',
  referee: 'Referee',
  other_person: 'Other person',
  person: 'Person (role unknown)',
  ball: 'Ball',
};

/** The same colours as the backend's debug image. */
export const CLASS_COLOUR: Record<DetectionClass, string> = {
  player: '#3cc83c',
  goalkeeper: '#ffc800',
  referee: '#f02828',
  other_person: '#c878c8',
  person: '#00c8ff',
  ball: '#ffffff',
};

/**
 * Score a detection of `cls` needs to be shown: the measured threshold for
 * its class when `measured` is set and there is one, else `minimum`.
 */
export function thresholdFor(
  cls: DetectionClass,
  detector: DetectorInfo,
  measured: boolean,
  minimum: number,
): number {
  const value = measured ? detector.thresholds?.[cls] : undefined;
  return value ?? minimum;
}

/** Whether a detection is shown: at or above its threshold, or corrected by the user. */
export function isShown(
  detection: Detection,
  detector: DetectorInfo,
  measured: boolean,
  minimum: number,
): boolean {
  if (detection.source === 'corrected') return true;
  return detection.confidence >= thresholdFor(detection.class_name, detector, measured, minimum);
}

/** The roles offered when the user clicks a person. */
export const ROLE_OPTIONS: readonly { readonly role: PersonRole; readonly label: string }[] = [
  { role: 'player', label: 'Player' },
  { role: 'goalkeeper', label: 'Goalkeeper' },
  { role: 'referee', label: 'Referee' },
  { role: 'other_person', label: 'Other person' },
];

const area = (b: BoundingBox) => (b.x_max - b.x_min) * (b.y_max - b.y_min);

/**
 * The person under a click (source pixels): among the people (not the
 * ball) whose box contains the point, give or take `slack` pixels, a shown
 * one before a faint one, then the smallest box (the one in front).
 */
export function personAt(
  detections: readonly Detection[],
  point: { x: number; y: number },
  shownIds: ReadonlySet<string>,
  slack = 2,
): Detection | null {
  const hits = detections.filter(
    (d) =>
      d.class_name !== 'ball' &&
      point.x >= d.box.x_min - slack &&
      point.x <= d.box.x_max + slack &&
      point.y >= d.box.y_min - slack &&
      point.y <= d.box.y_max + slack,
  );
  hits.sort((a, b) => Number(shownIds.has(b.id)) - Number(shownIds.has(a.id)) || area(a.box) - area(b.box));
  return hits[0] ?? null;
}

/** The next most likely class of the same kind (person or ball), if the model scored it at all. */
export function runnerUp(detection: Detection): { cls: DetectionClass; score: number } | null {
  const isBall = (c: DetectionClass) => c === 'ball';
  let best: { cls: DetectionClass; score: number } | null = null;
  for (const [cls, score] of Object.entries(detection.class_scores ?? {}) as [DetectionClass, number][]) {
    if (cls === detection.class_name || isBall(cls) !== isBall(detection.class_name)) continue;
    if (best === null || score > best.score) best = { cls, score };
  }
  return best;
}

/** A kit group as a letter (A or B), or a dash for a kit in neither. */
export function kitGroupLabel(group: number | null | undefined): string {
  return group === null || group === undefined ? '–' : String.fromCharCode(65 + group);
}

export const RULE_LABEL: Record<RoleRule, string> = {
  team_kit: 'shares a team kit',
  odd_kit: 'kit matches neither team',
  keeper_position: 'goalkeeper kit far from both penalty areas',
};

export function countByClass(detections: readonly Detection[]): Map<DetectionClass, number> {
  const counts = new Map<DetectionClass, number>();
  for (const d of detections) counts.set(d.class_name, (counts.get(d.class_name) ?? 0) + 1);
  return counts;
}

/**
 * A COCO RLE mask as an SVG path of one-pixel-wide vertical strips, in
 * source pixels: each run of mask pixels down a column is a rectangle
 * (split where a run wraps into the next column).
 */
export function maskPath(mask: SegmentationMask): string {
  const [height] = mask.size;
  if (height <= 0) return '';
  const parts: string[] = [];
  let index = 0;
  mask.counts.forEach((run, i) => {
    if (i % 2 === 1) {
      let start = index;
      let left = run;
      while (left > 0) {
        const x = Math.floor(start / height);
        const y = start % height;
        const length = Math.min(left, height - y);
        parts.push(`M${x} ${y}h1v${length}h-1z`);
        start += length;
        left -= length;
      }
    }
    index += run;
  });
  return parts.join('');
}
