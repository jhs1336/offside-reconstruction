import type { AnnotationPointInput, Annotations, AnnotationsInput } from './incidents-api';
import type { ViewTransform } from './zoom';

/** Same limits as the backend (backend/api/incident_models.py). */
export const MAX_POINTS = 200;
export const MAX_NOTE = 10_000;
export const MAX_LABEL = 80;

export interface DraftPoint extends AnnotationPointInput {
  /** Local key for React lists. Not stored. */
  readonly key: string;
}

/** Annotations being edited, before they are saved. */
export interface AnnotationDraft {
  readonly note: string;
  readonly points: readonly DraftPoint[];
}

export const EMPTY_DRAFT: AnnotationDraft = { note: '', points: [] };

let nextKey = 0;
export function newPointKey(): string {
  nextKey += 1;
  return `point-${nextKey}`;
}

export function draftFrom(annotations: Annotations): AnnotationDraft {
  return {
    note: annotations.note,
    points: annotations.points.map((p) => ({ key: p.id, label: p.label, x: p.x, y: p.y })),
  };
}

export function draftToInput(draft: AnnotationDraft): AnnotationsInput {
  return {
    note: draft.note,
    points: draft.points.map(({ label, x, y }) => ({ label: label.trim(), x, y })),
  };
}

/** Round to 0.1 source pixel. A mouse click is not more precise than that. */
export function roundPixel(value: number): number {
  return Math.round(value * 10) / 10;
}

/**
 * Map a point in the viewport (CSS pixels from its top-left corner) to
 * original-video pixel coordinates, undoing zoom and pan. The viewport has
 * the video's aspect ratio. Returns null for points outside the image.
 */
export function viewportToSource(
  px: number,
  py: number,
  view: ViewTransform,
  viewportWidth: number,
  viewportHeight: number,
  sourceWidth: number,
  sourceHeight: number,
): { x: number; y: number } | null {
  if (viewportWidth <= 0 || viewportHeight <= 0 || view.scale <= 0) return null;
  const x = (((px - view.x) / view.scale) / viewportWidth) * sourceWidth;
  const y = (((py - view.y) / view.scale) / viewportHeight) * sourceHeight;
  if (x < 0 || y < 0 || x > sourceWidth || y > sourceHeight) return null;
  return { x, y };
}
