/**
 * The two ways to choose an incident's analysis frame. Manual selection: the
 * user pauses the video on the exact frame. Automatic detection: a pass scan
 * suggests touches of the ball, and the user confirms the recommended
 * contact frame of one (or a frame beside it). An incident records which.
 */
import { recommendedFrame, refinedFrame, type TouchRecord } from '../passes/pass-scan-api';
import type { IncidentRecord } from './incidents-api';
import type { FrameChoice } from './timeline';

export type SelectionMode = 'manual' | 'automatic';

/** A pass scan's touch: where an automatically chosen frame came from. */
export interface Suggestion {
  readonly scanId: string;
  readonly touch: TouchRecord;
}

/** The confirmed analysis frame, and the suggestion it was chosen from (null: chosen manually). */
export interface ConfirmedFrame {
  readonly choice: FrameChoice;
  readonly from: Suggestion | null;
}

const percent = (p: number) => `${Math.round(p * 100)}%`;
const signed = (d: number) => (d > 0 ? `+${d}` : String(d));

/** How a confirmed, not yet stored, frame was chosen. */
export function describeConfirmed({ choice, from }: ConfirmedFrame): string {
  if (from === null) return 'Manual selection';
  const { touch } = from;
  const offset = choice.position - recommendedFrame(touch);
  const ranked = refinedFrame(touch, choice.position)?.probability;
  return (
    `Automatic detection: ${touch.kind} suggested at frame ${touch.frame_index + 1} (${percent(touch.confidence)} likely); ` +
    `${offset === 0 ? 'the recommended frame' : `${signed(offset)} from the recommended frame`}` +
    `${ranked !== undefined ? `, ranked ${percent(ranked)}` : ''}`
  );
}

/** How a stored incident's frame was chosen. */
export function describeIncidentMethod(incident: Pick<IncidentRecord, 'selection_method' | 'candidate'>): string {
  const c = incident.candidate;
  if (incident.selection_method !== 'automatic_candidate_confirmed' || !c) return 'Manual selection';
  return (
    `Automatic detection: confirmed from a suggested ${c.kind} at frame ${c.suggested_frame_index + 1} (${percent(c.confidence)} likely); ` +
    `${c.offset_frames === 0 ? 'the recommended frame' : `${signed(c.offset_frames)} from the recommended frame`}` +
    `${c.chosen_probability != null ? `, ranked ${percent(c.chosen_probability)}` : ''}`
  );
}
