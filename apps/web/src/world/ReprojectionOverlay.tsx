import type { PersonReprojection, PointReprojection, SceneReprojection } from './world-api';
import {
  CRITICAL,
  isDrawn,
  lineStyle,
  partName,
  STATUS_COLOUR,
  STATUS_LABEL,
  VERDICT_COLOUR,
  VERDICT_LABEL,
  VERDICT_MARK,
} from './reprojection';
import '../pose/pose.css';

const PREDICTED = '#ffffff';
const RING = '#0b1020';

function tip(person: PersonReprojection, p: PointReprojection): string {
  const where = p.predicted_px ? `drawn at (${p.predicted_px[0].toFixed(0)}, ${p.predicted_px[1].toFixed(0)})` : '';
  const seen = p.observed_px ? `, seen at (${p.observed_px[0].toFixed(0)}, ${p.observed_px[1].toFixed(0)})` : '';
  const err =
    p.error_px !== null && p.error_fraction !== null
      ? `: ${p.error_px.toFixed(1)} px, ${(p.error_fraction * 100).toFixed(0)}% of the player's size`
      : '';
  const conf = p.observed_confidence !== null ? `; landmark confidence ${p.observed_confidence.toFixed(2)}` : '';
  return `${person.key} ${partName(p.name)}: ${STATUS_LABEL[p.status]}${err} (${where}${seen}${conf})`;
}

function PersonMarks({
  person,
  unit,
  picked,
  interactive,
}: {
  readonly person: PersonReprojection;
  readonly unit: number;
  readonly picked: boolean;
  readonly interactive: boolean;
}) {
  const points = person.points.filter(isDrawn);
  const r = (picked ? 1.3 : 1.0) * unit;
  return (
    <g data-testid="reprojection-person" data-verdict={person.verdict}>
      {/* The error lines first, under the dots. */}
      {points.map((p) => {
        if (p.observed_px === null || p.predicted_px === null) return null;
        const style = lineStyle(p.status, unit);
        return (
          <line
            key={`l-${p.name}`}
            x1={p.observed_px[0]}
            y1={p.observed_px[1]}
            x2={p.predicted_px[0]}
            y2={p.predicted_px[1]}
            stroke={STATUS_COLOUR[p.status]}
            strokeWidth={style.width}
            strokeDasharray={style.dash}
            strokeLinecap="round"
          />
        );
      })}
      {points.map((p) => (
        <g key={p.name} data-status={p.status}>
          {p.observed_px !== null ? (
            <circle
              cx={p.observed_px[0]}
              cy={p.observed_px[1]}
              r={r}
              fill="none"
              stroke={p.status === 'weak' ? STATUS_COLOUR.weak : '#e2e8f0'}
              strokeWidth={0.7 * unit}
            />
          ) : null}
          {p.predicted_px !== null ? (
            <circle
              cx={p.predicted_px[0]}
              cy={p.predicted_px[1]}
              r={r * 0.75}
              fill={PREDICTED}
              stroke={RING}
              strokeWidth={0.5 * unit}
            />
          ) : null}
          {/* A bigger, invisible target for the tooltip. */}
          {interactive && p.predicted_px !== null ? (
            <circle cx={p.predicted_px[0]} cy={p.predicted_px[1]} r={4 * unit} fill="transparent" pointerEvents="all">
              <title>{tip(person, p)}</title>
            </circle>
          ) : null}
        </g>
      ))}
      {picked && person.box !== null ? (
        <>
          <rect
            x={person.box.observed[0]}
            y={person.box.observed[1]}
            width={person.box.observed[2] - person.box.observed[0]}
            height={person.box.observed[3] - person.box.observed[1]}
            fill="none"
            stroke="#e2e8f0"
            strokeOpacity={0.6}
            strokeWidth={0.6 * unit}
          />
          <rect
            x={person.box.predicted[0]}
            y={person.box.predicted[1]}
            width={person.box.predicted[2] - person.box.predicted[0]}
            height={person.box.predicted[3] - person.box.predicted[1]}
            fill="none"
            stroke={PREDICTED}
            strokeWidth={0.6 * unit}
            strokeDasharray={`${3 * unit} ${2 * unit}`}
          />
        </>
      ) : null}
      {picked ? <VerdictTag person={person} unit={unit} /> : null}
    </g>
  );
}

function VerdictTag({ person, unit }: { readonly person: PersonReprojection; readonly unit: number }) {
  const at = person.box?.observed ?? null;
  const first = person.points.find((p) => p.predicted_px !== null)?.predicted_px ?? null;
  const x = at ? at[0] : first ? first[0] : null;
  const y = at ? at[1] - 4 * unit : first ? first[1] - 10 * unit : null;
  if (x === null || y === null) return null;
  const text = `${VERDICT_MARK[person.verdict]} ${VERDICT_LABEL[person.verdict]}${
    person.median_px !== null ? ` · ${person.median_px.toFixed(1)} px` : ''
  }`;
  // A dark halo behind the letters instead of a measured box.
  return (
    <text
      x={x}
      y={y - 1 * unit}
      fontSize={8 * unit}
      fontWeight={600}
      fill={VERDICT_COLOUR[person.verdict]}
      stroke={RING}
      strokeWidth={2.5 * unit}
      strokeLinejoin="round"
      paintOrder="stroke"
    >
      {text}
    </text>
  );
}

/**
 * The world scene drawn back into the frame (frame pixels, lens included):
 * for each person, each joint as the 3D body puts it (filled dot) and as the
 * frame shows it (the 2D landmark, ring), joined by a line coloured and
 * styled by how far apart they are. The selected person is drawn on top with
 * their box against the body's extent; the others are faded. The ball: its
 * size at its 3D position (dashed) against its detection.
 */
export function ReprojectionOverlay({
  reprojection,
  width,
  height,
  selectedKey,
  className = 'pose-overlay',
  interactive = false,
}: {
  readonly reprojection: SceneReprojection;
  readonly width: number;
  readonly height: number;
  readonly selectedKey: string | null;
  readonly className?: string;
  /** Hover targets with each point's numbers (off where the overlay covers something clickable). */
  readonly interactive?: boolean;
}) {
  const unit = Math.max(width, height) / 1280;
  const people = [...reprojection.people].sort((a, b) => Number(a.key === selectedKey) - Number(b.key === selectedKey));
  const ball = reprojection.ball;
  return (
    <svg
      className={className}
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      role="img"
      aria-label="Reprojection: the 3D scene drawn back into the frame"
    >
      {people.map((p) => (
        <g key={p.key} opacity={selectedKey === null || selectedKey === p.key ? 1 : 0.45}>
          <PersonMarks person={p} unit={unit} picked={selectedKey === p.key} interactive={interactive} />
        </g>
      ))}
      {ball !== null ? (
        <g data-testid="reprojection-ball" data-verdict={ball.verdict}>
          {ball.observed_diameter_px !== null ? (
            <circle cx={ball.observed_px[0]} cy={ball.observed_px[1]} r={ball.observed_diameter_px / 2} fill="none" stroke="#e2e8f0" strokeWidth={0.7 * unit} />
          ) : null}
          {ball.predicted_px !== null && ball.predicted_diameter_px !== null ? (
            <circle
              cx={ball.predicted_px[0]}
              cy={ball.predicted_px[1]}
              r={ball.predicted_diameter_px / 2}
              fill="none"
              stroke={ball.verdict === 'inconsistent' ? CRITICAL : PREDICTED}
              strokeWidth={0.9 * unit}
              strokeDasharray={`${2 * unit} ${1.5 * unit}`}
            >
              <title>{`Ball: ${VERDICT_LABEL[ball.verdict].toLowerCase()}. ${ball.reasons.join(' ')}`}</title>
            </circle>
          ) : null}
        </g>
      ) : null}
    </svg>
  );
}

/** What the overlay's marks mean. */
export function ReprojectionLegend() {
  return (
    <ul className="reprojection__legend" aria-label="Reprojection legend">
      <li>
        <svg width="10" height="10" aria-hidden="true">
          <circle cx="5" cy="5" r="3.5" fill={PREDICTED} stroke={RING} />
        </svg>
        from the 3D scene
      </li>
      <li>
        <svg width="10" height="10" aria-hidden="true">
          <circle cx="5" cy="5" r="3.5" fill="none" stroke="#e2e8f0" />
        </svg>
        seen in the frame (2D landmark)
      </li>
      {(['agrees', 'off', 'far'] as const).map((s) => {
        const style = lineStyle(s, 1);
        return (
          <li key={s}>
            <svg width="18" height="10" aria-hidden="true">
              <line x1="1" y1="5" x2="17" y2="5" stroke={STATUS_COLOUR[s]} strokeWidth={style.width * 1.5} strokeDasharray={style.dash} />
            </svg>
            {s === 'agrees' ? 'agrees' : s === 'off' ? 'off' : 'far off'}
          </li>
        );
      })}
    </ul>
  );
}
