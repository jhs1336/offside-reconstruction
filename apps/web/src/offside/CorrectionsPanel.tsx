import { useState } from 'react';
import { BALL_KEY } from '../selection/selection';
import type { SelectionStatus } from '../selection/selection-api';
import type { Tool } from '../selection/SelectionPanel';
import type { SelectionState } from '../selection/use-selection';
import { shownAttacker } from './margins';
import {
  ELIGIBLE_PARTS,
  setBoundary,
  setMeasuredBodies,
  setMeasuredPart,
  setSecondLast,
  type EligiblePart,
  type MeasuredBodies,
  type OffsideStatus,
} from './offside-api';

const BODIES_LABEL: Record<MeasuredBodies, string> = {
  hybrid: 'Hybrid bodies',
  appearance: 'Appearance bodies',
  geometric: 'Geometric bodies',
  none: 'No bodies: where they stand',
};

/** Corrections the boundary's nudge buttons make (cm, towards the goal line). */
const NUDGES_CM = [-10, -1, 1, 10] as const;

/** A person and the body part of theirs to mark on the frame. */
export interface PartToMark {
  readonly key: string;
  readonly part: EligiblePart;
}

/** Remount (key it by the boundary's place) to show a new distance in the input. */
function BoundaryInput({ distance, busy, onSet }: { readonly distance: number; readonly busy: boolean; readonly onSet: (m: number) => void }) {
  const [text, setText] = useState(distance.toFixed(2));
  const value = Number(text);
  const valid = text.trim() !== '' && Number.isFinite(value) && value >= 0;
  return (
    <form
      className="selection__height"
      onSubmit={(e) => {
        e.preventDefault();
        if (valid) onSet(value);
      }}
    >
      <label>
        From the goal line (m){' '}
        <input
          type="number"
          min={0}
          step={0.01}
          value={text}
          aria-label="Boundary, metres from the goal line"
          onChange={(e) => setText(e.target.value)}
        />
      </label>
      <button type="submit" disabled={busy || !valid || text === distance.toFixed(2)}>
        Set
      </button>
      {NUDGES_CM.map((cm) => (
        <button
          key={cm}
          type="button"
          disabled={busy}
          title={`${Math.abs(cm)} cm ${cm > 0 ? 'nearer' : 'further from'} the goal line`}
          onClick={() => onSet(Math.max(distance - cm / 100, 0))}
        >
          {cm > 0 ? '+' : '−'}
          {Math.abs(cm)} cm
        </button>
      ))}
    </form>
  );
}

/**
 * Correcting the calculation by hand, folded away: the ball, the second-last
 * opponent, what people are measured on and at, and the boundary itself.
 * The system's own estimate stays beside the corrected one (`MarginPanel`).
 */
export function CorrectionsPanel({
  incidentId,
  status,
  selectedKey,
  state,
  tool,
  onTool,
  onSelect,
  onMark,
  onBodies,
  open,
  onOpen,
}: {
  readonly incidentId: string;
  readonly status: OffsideStatus | null;
  readonly selectedKey: string | null;
  readonly state: SelectionState;
  readonly tool: Tool;
  readonly onTool: (tool: Tool) => void;
  readonly onSelect: (key: string) => void;
  /** Mark this part with the next click on the frame. */
  readonly onMark: (target: PartToMark) => void;
  /** The measured reconstruction changed: show it too. */
  readonly onBodies: (bodies: MeasuredBodies) => void;
  readonly open: boolean;
  readonly onOpen: (open: boolean) => void;
}) {
  const inputs = status?.inputs ?? null;
  const result = status?.result ?? null;
  if (status === null || inputs === null || inputs.attack === null || result === null) return null;
  const { attack } = inputs;
  const { choices } = status;
  const line = result.line;
  const send = (request: () => Promise<SelectionStatus>) => state.change(request);
  const measured = new Map(
    [...inputs.opponents.map((o) => ({ key: o.key, point: o.goal_side, geometry: o.geometry })),
      ...result.attackers.map((a) => ({ key: a.key, point: a.leading.point, geometry: a.geometry }))].map((m) => [m.key, m]),
  );
  // The selected person, when they are measured; else the attacker shown.
  const target = measured.get(selectedKey ?? '') ?? measured.get(shownAttacker(result, selectedKey)?.key ?? '') ?? null;
  const part = target === null ? null : (choices.parts.find((p) => p.key === target.key) ?? null);
  const markable = part?.part ?? ELIGIBLE_PARTS.find((p) => p === target?.point.part) ?? 'left foot';
  const xAt = (distance: number) => attack.goal_line_x_m - attack.sign * distance;
  return (
    <details className="selection__section offside__correct" open={open} onToggle={(e) => onOpen(e.currentTarget.open)}>
      <summary>Correct the calculation by hand</summary>
      <p className="selection__note">
        Only for what you can see is wrong: placing things by eye is usually less accurate than the calculation. The
        system’s own estimate is kept beside yours, and a correction does not make the result more certain.
      </p>

      <div className="offside__correction" role="group" aria-label="Correct the ball">
        <span className="selection__choice-label">Ball</span>
        <button type="button" disabled={state.busy} onClick={() => (inputs.ball === null ? onTool('ball') : onSelect(BALL_KEY))}>
          {inputs.ball === null ? 'Put it on the frame' : 'Its place and height…'}
        </button>
      </div>

      <label className="offside__correction">
        <span className="selection__choice-label">Second-last opponent</span>
        <select
          value={choices.second_last ?? ''}
          disabled={state.busy || inputs.opponents.length === 0}
          onChange={(e) => void send(() => setSecondLast(incidentId, e.target.value === '' ? null : e.target.value))}
        >
          <option value="">Automatic</option>
          {inputs.opponents.map((o) => (
            <option key={o.key} value={o.key}>
              {o.key}
              {o.goalkeeper ? ' (goalkeeper)' : ''}, {o.goal_distance_m.toFixed(2)} m
            </option>
          ))}
        </select>
      </label>

      <label className="offside__correction">
        <span className="selection__choice-label">Everyone measured on</span>
        <select
          value={choices.bodies ?? ''}
          disabled={state.busy}
          onChange={(e) => {
            const bodies = e.target.value === '' ? null : (e.target.value as MeasuredBodies);
            void send(() => setMeasuredBodies(incidentId, bodies)).then((ok) => ok && bodies !== null && onBodies(bodies));
          }}
        >
          <option value="">Automatic</option>
          {[...status.available_bodies, 'none' as const].map((b) => (
            <option key={b} value={b}>
              {BODIES_LABEL[b]}
            </option>
          ))}
        </select>
      </label>

      {target !== null ? (
        <div className="offside__correction" role="group" aria-label={`Body part of ${target.key}`}>
          <label>
            <span className="selection__choice-label">{target.key} measured at</span>{' '}
            <select
              value={part?.part ?? ''}
              disabled={state.busy}
              onChange={(e) => {
                const next = e.target.value as EligiblePart | '';
                if (next === '') void send(() => setMeasuredPart(incidentId, target.key, null));
                // Without a body there is no such part to take: it has to be marked.
                else if (target.geometry === 'ground') onMark({ key: target.key, part: next });
                else void send(() => setMeasuredPart(incidentId, target.key, { part: next }));
              }}
            >
              <option value="">Automatic{part === null ? ` (${target.point.part})` : ''}</option>
              {ELIGIBLE_PARTS.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            aria-pressed={tool === 'mark'}
            disabled={state.busy}
            title="Its point nearest the goal line. The part keeps its distance from the camera."
            onClick={() => (tool === 'mark' ? onTool('select') : onMark({ key: target.key, part: markable }))}
          >
            {tool === 'mark' ? 'Click it on the frame… (Esc)' : `Mark the ${markable} on the frame`}
          </button>
        </div>
      ) : null}

      <div role="group" aria-label="Correct the boundary" className="offside__boundary">
        <span className="selection__choice-label">Boundary</span>
        {line !== null ? (
          <BoundaryInput
            key={line.goal_distance_m}
            distance={line.goal_distance_m}
            busy={state.busy}
            onSet={(m) => void send(() => setBoundary(incidentId, { x_m: Number(xAt(m).toFixed(4)) }))}
          />
        ) : null}
        <div className="selection__actions">
          <button
            type="button"
            aria-pressed={tool === 'boundary'}
            disabled={state.busy}
            onClick={() => onTool(tool === 'boundary' ? 'select' : 'boundary')}
          >
            {tool === 'boundary' ? 'Click the pitch on the frame… (Esc)' : 'Click a spot it goes through'}
          </button>
          {choices.boundary_x_m !== null ? (
            <button type="button" disabled={state.busy} onClick={() => void send(() => setBoundary(incidentId, null))}>
              Back to the calculated boundary
            </button>
          ) : null}
        </div>
      </div>
    </details>
  );
}
