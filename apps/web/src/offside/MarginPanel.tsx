import { personColour } from '../selection/selection';
import type { ScenePerson } from '../selection/selection-api';
import type { AttackerMargin } from './offside-api';
import { chanceText, CLASSIFICATION_LABEL, plusMinusCm, shownAttacker, signedCm, SOURCE_LABEL } from './margins';
import type { OffsideState } from './use-offside';

const BASIS_TEXT = { measured: 'measured', partly: 'partly assumed', assumed: 'assumed' } as const;

function Shown({ attacker: a }: { readonly attacker: AttackerMargin }) {
  const { uncertainty: u } = a;
  return (
    <div className="offside__shown" data-classification={a.classification} role="group" aria-label={`Margin of ${a.key}`}>
      <p className="offside__verdict">
        <strong>{a.key}</strong>
        <span className="offside__badge">{CLASSIFICATION_LABEL[a.classification]}</span>
      </p>
      <dl className="offside__figures">
        <dt>Estimated offside position</dt>
        <dd>{signedCm(a.margin_m)}</dd>
        <dt>Estimated uncertainty</dt>
        <dd>{plusMinusCm(u.range_m)}</dd>
        {a.chance_beyond !== null ? (
          <>
            <dt>Chance of being beyond the line</dt>
            <dd>{chanceText(a.chance_beyond)}</dd>
          </>
        ) : null}
      </dl>
      <p className="selection__note">{a.explanation}</p>
      <p className="selection__note">
        {a.geometry === 'ground'
          ? 'Measured where they stand: they have no 3D body.'
          : `Most forward: ${a.leading.point.part}, ${a.leading.point.world_m[1].toFixed(2)} m up.`}
        {a.arm_beyond_m !== null ? ` An arm reaches ${signedCm(a.arm_beyond_m).slice(1)} further, and does not count.` : ''}
      </p>
      {a.parts.length > 1 ? (
        <details>
          <summary>Each body part</summary>
          <table className="offside__table">
            <tbody>
              {a.parts.map((p) => (
                <tr key={p.point.part}>
                  <th scope="row">
                    {p.point.part}
                    {p.point.confidence === 'low' ? ' (uncertain)' : ''}
                  </th>
                  <td>{signedCm(p.margin_m)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      ) : null}
      <details>
        <summary>Where the uncertainty comes from</summary>
        <table className="offside__table">
          <tbody>
            {u.components.map((c) => (
              <tr key={c.source} title={c.detail}>
                <th scope="row">{SOURCE_LABEL[c.source]}</th>
                <td>±{(c.sigma_m * 100).toFixed(1)} cm</td>
                <td>{BASIS_TEXT[c.basis]}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="selection__note">
          One standard deviation each. Together ±{(u.sigma_m * 100).toFixed(1)} cm; the range above is 1.96 times that,
          which holds the true margin 95% of the time if these are right.
          {u.rate_m_s !== null ? ` The margin changes by ${Math.abs(u.rate_m_s * 4).toFixed(1)} cm in 0.04 s.` : ''}
        </p>
      </details>
      {a.notes.map((n) => (
        <p key={n} className="selection__note">
          {n}
        </p>
      ))}
    </div>
  );
}

/**
 * The offside boundary and every attacker's margin to it, with its
 * uncertainty. Shows the backend's calculation; works nothing out itself.
 */
export function MarginPanel({
  offside,
  people,
  selectedKey,
  onSelect,
}: {
  readonly offside: OffsideState;
  readonly people: ReadonlyMap<string, ScenePerson>;
  readonly selectedKey: string | null;
  readonly onSelect: (key: string) => void;
}) {
  const { result, stale } = offside;
  if (result === null) return null;
  const shown = shownAttacker(result, selectedKey);
  return (
    <section className="selection__section" aria-label="Offside margins" aria-busy={stale}>
      <h3>Offside margins</h3>
      {result.line !== null ? (
        <p className="selection__note">
          Boundary {result.line.goal_distance_m.toFixed(2)} m from the goal line. {result.line.reason}
        </p>
      ) : null}
      {result.cautions
        .filter((c) => c !== result.line?.reason)
        .map((c) => (
          <p key={c} className="detection__warning" role="note">
            {c}
          </p>
        ))}
      {shown !== null ? <Shown attacker={shown} /> : null}
      {result.line !== null && shown === null ? <p className="selection__note">No attacker to measure.</p> : null}
      {result.attackers.length > 0 ? (
        <ol className="selection__list" aria-label="Attackers, most forward first">
          {result.attackers.map((a) => {
            const person = people.get(a.key);
            return (
              <li key={a.key}>
                <button
                  type="button"
                  className="selection__item"
                  aria-pressed={selectedKey === a.key}
                  onClick={() => onSelect(a.key)}
                  title={`Counts: ${a.reason}.`}
                >
                  <span className="selection__team-dot" style={{ background: person ? personColour(person) : undefined }} />
                  <span>{a.key}</span>
                  <span className="selection__item-meta">
                    {signedCm(a.margin_m)} {plusMinusCm(a.uncertainty.range_m)} · {CLASSIFICATION_LABEL[a.classification]}
                  </span>
                </button>
              </li>
            );
          })}
        </ol>
      ) : null}
      {result.off_pitch.length > 0 ? (
        <p className="selection__note">Off the pitch, left out: {result.off_pitch.join(', ')}.</p>
      ) : null}
      <p className="selection__note">
        A geometric estimate at the chosen frame, not a decision that an offence happened. If the frame is not the first
        touch of the pass, the margin is that of another moment.
      </p>
    </section>
  );
}
