/**
 * Client for the contact labels (the backend's `contact_labels`): when a
 * player touches the ball in SoccerNet GSR clips, labelled by hand as the
 * ground truth of pass detection. Frames are positions in the clip
 * (0-based); boxes and points are source pixels.
 */
import { requestJson } from '../video/api';

export type ContactKind = 'foot' | 'head' | 'body' | 'hand' | 'unknown';
export const CONTACT_KINDS: readonly ContactKind[] = ['foot', 'head', 'body', 'hand', 'unknown'];

export interface ContactLabel {
  readonly frame: number;
  readonly kind: ContactKind;
  /** Whether a frame shows the touch (false: between frames, or hidden). */
  readonly visible_contact: boolean;
  /** False when unsure it was a touch, or of its frame. */
  readonly sure: boolean;
  /** GSR track ID of the player who touched the ball. */
  readonly gt_track_id: number | null;
  readonly note?: string | null;
}

/** Inclusive `[first, last]` frame range. */
export type FrameRange = readonly [number, number];

export interface ClipContactLabels {
  readonly schema_version: 1;
  readonly dataset: 'soccernet-gsr';
  readonly split: string;
  readonly clip: string;
  readonly frames_labelled: number;
  readonly complete: boolean;
  readonly labels: readonly ContactLabel[];
  /** Frames of the suggestions dismissed as no touch. */
  readonly dismissed: readonly number[];
  /** Frame ranges the labeller has looked at. */
  readonly seen: readonly FrameRange[];
  readonly updated_at: string | null;
}

/** A touch the detector found: a hint, never a label until marked. */
export interface ContactSuggestion {
  readonly frame: number;
  readonly confidence: number;
  readonly shown: boolean;
  readonly kind: 'pass' | 'touch';
  readonly part: string | null;
  readonly onset: boolean;
}

export interface LabelClipSummary {
  readonly split: string;
  readonly clip: string;
  readonly match: string | null;
  readonly frames_labelled: number;
  readonly labels: number;
  readonly complete: boolean;
  readonly seen_frames: number;
}

export type Point2 = readonly [number, number];
export type Box = readonly [number, number, number, number];

export interface LabelClip {
  readonly split: string;
  readonly clip: string;
  readonly match: string | null;
  readonly fps: number;
  readonly width: number;
  readonly height: number;
  readonly frames_labelled: number;
  /** The annotated ball's centre in each frame to label. */
  readonly ball: readonly (Point2 | null)[];
  readonly labels: ClipContactLabels;
  readonly suggestions: readonly ContactSuggestion[];
  readonly suggestions_source: Record<string, unknown> | null;
  /** A suggestion this close to a label is taken to be that label's. */
  readonly suggestion_radius: number;
}

export interface LabelPerson {
  readonly track_id: number | null;
  readonly class_name: string;
  readonly team: string | null;
  readonly box: Box;
}

export interface LabelFrame {
  readonly frame: number;
  readonly people: readonly LabelPerson[];
  readonly ball: Box | null;
}

const BASE = '/api/labels/contacts';
const clipUrl = (split: string, clip: string) => `${BASE}/${encodeURIComponent(split)}/${encodeURIComponent(clip)}`;

export function listLabelClips(signal?: AbortSignal): Promise<LabelClipSummary[]> {
  return requestJson<LabelClipSummary[]>(`${BASE}/clips`, { signal });
}

export function getLabelClip(split: string, clip: string, signal?: AbortSignal): Promise<LabelClip> {
  return requestJson<LabelClip>(clipUrl(split, clip), { signal });
}

export function getLabelFrame(split: string, clip: string, frame: number, signal?: AbortSignal): Promise<LabelFrame> {
  return requestJson<LabelFrame>(`${clipUrl(split, clip)}/frames/${frame}`, { signal });
}

export function labelFrameImageUrl(split: string, clip: string, frame: number): string {
  return `${clipUrl(split, clip)}/frames/${frame}/image`;
}

export function saveLabels(
  split: string,
  clip: string,
  body: {
    complete: boolean;
    labels: readonly ContactLabel[];
    dismissed: readonly number[];
    seen: readonly FrameRange[];
  },
): Promise<ClipContactLabels> {
  return requestJson<ClipContactLabels>(clipUrl(split, clip), {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

/** Keys that mark a contact of each kind at the current frame. */
export const KIND_KEYS: Readonly<Record<string, ContactKind>> = {
  f: 'foot',
  h: 'head',
  b: 'body',
  g: 'hand',
  u: 'unknown',
};

/** The labels with one at `frame` set to `kind` (kept flags when it already existed), in frame order. */
export function markContact(labels: readonly ContactLabel[], frame: number, kind: ContactKind): ContactLabel[] {
  const existing = labels.find((l) => l.frame === frame);
  const next: ContactLabel = existing
    ? { ...existing, kind }
    : { frame, kind, visible_contact: true, sure: true, gt_track_id: null };
  return [...labels.filter((l) => l.frame !== frame), next].sort((a, b) => a.frame - b.frame);
}

export function removeContact(labels: readonly ContactLabel[], frame: number): ContactLabel[] {
  return labels.filter((l) => l.frame !== frame);
}

export function updateContact(
  labels: readonly ContactLabel[],
  frame: number,
  change: Partial<Omit<ContactLabel, 'frame'>>,
): ContactLabel[] {
  return labels.map((l) => (l.frame === frame ? { ...l, ...change } : l));
}

/** The nearest of `frames` after (`+1`) or before (`-1`) `frame`, or null. */
export function adjacentFrame(frames: readonly number[], frame: number, direction: 1 | -1): number | null {
  const ahead = frames.filter((f) => (direction > 0 ? f > frame : f < frame));
  if (!ahead.length) return null;
  return direction > 0 ? Math.min(...ahead) : Math.max(...ahead);
}

/** The nearest labelled frame after (`+1`) or before (`-1`) `frame`, or null. */
export function adjacentLabel(labels: readonly ContactLabel[], frame: number, direction: 1 | -1): number | null {
  return adjacentFrame(
    labels.map((l) => l.frame),
    frame,
    direction,
  );
}

/** The suggestions still to deal with: not dismissed, and no label within `radius` frames. */
export function pendingSuggestions(
  suggestions: readonly ContactSuggestion[],
  labels: readonly ContactLabel[],
  dismissed: readonly number[],
  radius: number,
): ContactSuggestion[] {
  const gone = new Set(dismissed);
  return suggestions.filter(
    (s) => !gone.has(s.frame) && !labels.some((l) => Math.abs(l.frame - s.frame) <= radius),
  );
}

/** The pending suggestion nearest `frame`, within `radius` frames, or null. */
export function nearestSuggestion(
  pending: readonly ContactSuggestion[],
  frame: number,
  radius: number,
): ContactSuggestion | null {
  let best: ContactSuggestion | null = null;
  for (const s of pending) {
    const d = Math.abs(s.frame - frame);
    if (d <= radius && (best === null || d < Math.abs(best.frame - frame))) best = s;
  }
  return best;
}

/** `ranges` with `frame` added, merged and in order. */
export function addSeen(ranges: readonly FrameRange[], frame: number): FrameRange[] {
  const all = [...ranges, [frame, frame] as FrameRange].sort((a, b) => a[0] - b[0]);
  const out: [number, number][] = [];
  for (const [a, b] of all) {
    const last = out[out.length - 1];
    if (last && a <= last[1] + 1) last[1] = Math.max(last[1], b);
    else out.push([a, b]);
  }
  return out;
}

export function isSeen(ranges: readonly FrameRange[], frame: number): boolean {
  return ranges.some(([a, b]) => frame >= a && frame <= b);
}

/** How many of the first `count` frames are in `ranges`. */
export function seenCount(ranges: readonly FrameRange[], count: number): number {
  return ranges.reduce((n, [a, b]) => n + Math.max(0, Math.min(b, count - 1) - Math.max(a, 0) + 1), 0);
}
