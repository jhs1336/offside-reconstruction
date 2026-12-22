import { BALL_KEY, personColour, teamName } from '../selection/selection';
import { resetOpponentsOutOfView, setOpponentsOutOfView, type ScenePerson } from '../selection/selection-api';
import type { SelectionState } from '../selection/use-selection';
import type { OffsideInputs, OpponentPosition } from './offside-api';
import type { OffsideState } from './use-offside';

const APPROACH_TEXT = { hybrid: 'hybrid', appearance: 'appearance', geometric: 'geometric' } as const;

const fromGoal = (m: number) => `${m.toFixed(2)} m from the goal line`;

function measuredAt(o: OpponentPosition): string {
  if (o.geometry === 'ground') return 'where they stand (no body)';
  return `${o.goal_side.part}, ${o.goal_side.world_m[1].toFixed(2)} m up`;
}

function ballText(inputs: OffsideInputs): string | null {
  const gap = inputs.ball?.ahead_of_second_last_m;
  if (gap === null || gap === undefined) return null;
  return gap > 0
    ? `${gap.toFixed(2)} m nearer the goal line than the second-last opponent.`
    : `${Math.abs(gap).toFixed(2)} m further from the goal line than the second-last opponent.`;
}

/**
 * What the offside boundary is worked out from: the opponents in order from
 * the goal, the second-last of them, and the ball. Shows the backend's
 * calculation; works nothing out itself.
 */
export function OffsidePanel({
  incidentId,
  offside,
  people,
  selectedKey,
  onSelect,
  state,
}: {
  readonly incidentId: string;
  readonly offside: OffsideState;
  readonly people: ReadonlyMap<string, ScenePerson>;
  readonly selectedKey: string | null;
  readonly onSelect: (key: string) => void;
  readonly state: SelectionState;
}) {
  const { inputs, stale, error } = offside;
  const second = inputs?.second_last ?? null;
  const hidden = inputs?.hidden ?? null;
  const ball = inputs?.ball ?? null;
  return (
    <section className="selection__section" aria-label="Second-last opponent and ball" aria-busy={stale}>
      <h3>Second-last opponent and ball</h3>
      {error ? (
        <p className="frame-tool__error" role="alert">
          {error}
        </p>
      ) : null}
      {inputs === null ? (
        <p className="selection__note">{stale ? 'Measuring…' : ''}</p>
      ) : (
        <>
          {inputs.attack !== null ? (
            <p className="selection__note">
              {teamName(inputs.attack.team)} attacks the {inputs.attack.direction} goal.{' '}
              {inputs.approach !== null
                ? `Opponents are measured at the body part nearest that goal line, arms left out (${APPROACH_TEXT[inputs.approach]} bodies).`
                : 'No current 3D bodies: opponents are measured where they stand.'}
            </p>
          ) : null}
          {second !== null ? (
            <p className="offside__second" data-status={second.status}>
              {second.key !== null && second.goal_distance_m !== null ? (
                <>
                  <strong>{second.key}</strong>, {fromGoal(second.goal_distance_m)}
                  {second.sigma_m !== null ? ` (±${second.sigma_m.toFixed(2)})` : ''}
                  {second.status === 'assumed' ? ', assuming a goalkeeper out of view' : ''}
                </>
              ) : (
                'No second-last opponent.'
              )}
            </p>
          ) : null}
          {second !== null ? <p className="selection__note">{second.reason}</p> : null}
          {inputs.opponents.length > 0 ? (
            <ol className="selection__list" aria-label="Opponents from the goal line">
              {inputs.opponents.map((o) => {
                const person = people.get(o.key);
                return (
                  <li key={o.key}>
                    <button
                      type="button"
                      className="selection__item"
                      aria-pressed={selectedKey === o.key}
                      onClick={() => onSelect(o.key)}
                      title={[`Counts: ${o.reason}.`, ...o.notes].join('\n')}
                    >
                      <span className="selection__team-dot" style={{ background: person ? personColour(person) : undefined }} />
                      <span>
                        {o.key}
                        {o.goalkeeper ? ' (goalkeeper)' : ''}
                        {o.key === second?.key ? <span className="offside__tag">2nd last</span> : null}
                      </span>
                      <span className="selection__item-meta">
                        {o.goal_distance_m.toFixed(2)} m · {measuredAt(o)}
                        {o.goal_side.confidence === 'low' ? ' · uncertain' : ''}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ol>
          ) : null}
          {hidden !== null ? (
            <>
              <div className="selection__choice" role="group" aria-label="Opponents out of view behind them">
                <span className="selection__choice-label">Out of view, nearer the goal</span>
                {[0, 1, 2].map((n) => (
                  <button
                    key={n}
                    type="button"
                    disabled={state.busy}
                    aria-pressed={hidden.count === n}
                    onClick={() => void state.change(() => setOpponentsOutOfView(incidentId, n))}
                  >
                    {n === 2 ? '2 or more' : n}
                  </button>
                ))}
              </div>
              <p className="selection__note">
                {hidden.source === 'corrected' ? (
                  <>
                    Set by you (system: {hidden.automatic_count}, {hidden.reason}).{' '}
                    <button
                      type="button"
                      className="selection__link"
                      disabled={state.busy}
                      onClick={() => void state.change(() => resetOpponentsOutOfView(incidentId))}
                    >
                      Back to automatic
                    </button>
                  </>
                ) : (
                  `Assumed: ${hidden.reason}.`
                )}
              </p>
            </>
          ) : null}
          {ball !== null ? (
            <>
              <button
                type="button"
                className="selection__item"
                aria-pressed={selectedKey === BALL_KEY}
                onClick={() => onSelect(BALL_KEY)}
              >
                <span className="selection__role-swatch selection__role-swatch--ball" />
                <span>Ball when played</span>
                <span className="selection__item-meta">
                  {ball.goal_distance_m.toFixed(2)} m · {ball.height_m.toFixed(2)} m up
                  {ball.state === 'airborne' ? ' · in the air' : ''}
                </span>
              </button>
              <p className="selection__note">{[ballText(inputs), ...ball.notes].filter(Boolean).join(' ')}</p>
            </>
          ) : null}
          {inputs.warnings.map((w) => (
            <p key={w} className="detection__warning" role="note">
              {w}
            </p>
          ))}
          <p className="selection__note">Not an offside decision: the line and the attackers’ margins are not worked out yet.</p>
        </>
      )}
    </section>
  );
}
