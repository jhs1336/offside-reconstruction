import { CONFIDENCE_COLOUR, countByMethod, formatPitch, METHOD_LABEL, METHOD_PHRASE, type GroundPosition } from './ground-api';

interface GroundSummaryProps {
  readonly positions: readonly { readonly key: string; readonly label: string; readonly position: GroundPosition }[];
}

/** How the positions were found, and each person's pitch position. */
export function GroundSummary({ positions }: GroundSummaryProps) {
  const counts = countByMethod(positions.map((p) => p.position));
  return (
    <div className="ground-summary">
      <p className="frame-panel__note" aria-label="Ground position methods">
        {[...counts.entries()].map(([m, n]) => `${n} ${METHOD_PHRASE[m]}`).join(', ') || 'Nobody on the pitch.'}
      </p>
      <ul className="ground-summary__list" aria-label="Ground positions">
        {positions.map(({ key, label, position: p }) => (
          <li key={key} title={p.notes.join(' ') || undefined}>
            <span className="ground-summary__dot" style={{ background: CONFIDENCE_COLOUR[p.confidence] }} />
            <strong>{label}</strong> {formatPitch(p)}{' '}
            <span className="frame-panel__note">
              ({METHOD_LABEL[p.method]}
              {p.method === 'feet' && p.feet_count === 1 ? ', one foot' : ''}
              {p.airborne ? `, airborne${p.airborne_height_m !== null ? ` ${p.airborne_height_m.toFixed(2)} m up` : ''}` : ''}
              {p.feet.some((f) => f.planted === false) && !p.airborne ? ', a foot lifted' : ''})
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}
