import type { ContactLabel, LabelPerson, Point2 } from './contact-labels-api';

const TEAM_STROKE: Readonly<Record<string, string>> = { left: '#ffb000', right: '#00c2ff' };
const OTHER_STROKE = '#9aa0a6';
const TRAIL_BEFORE = 15;
const TRAIL_AFTER = 15;

interface ContactLabelOverlayProps {
  readonly width: number;
  readonly height: number;
  readonly frame: number;
  /** The annotated ball's centre in every frame of the clip. */
  readonly ball: readonly (Point2 | null)[];
  readonly people: readonly LabelPerson[];
  readonly label: ContactLabel | null;
  readonly trail: boolean;
}

/** Runs of consecutive frames with a ball, as polyline points. */
function runs(ball: readonly (Point2 | null)[], from: number, to: number): string[] {
  const out: string[] = [];
  let run: string[] = [];
  for (let f = Math.max(0, from); f <= Math.min(ball.length - 1, to); f += 1) {
    const p = ball[f];
    if (p === null) {
      if (run.length > 1) out.push(run.join(' '));
      run = [];
    } else {
      run.push(`${p[0]},${p[1]}`);
    }
  }
  if (run.length > 1) out.push(run.join(' '));
  return out;
}

/**
 * GSR's annotations over a frame being labelled, in source pixels: the
 * people's boxes in their team's colour with their track IDs, the ball
 * (circled) and its path over the frames before (solid) and after
 * (dashed), and the contact marked at this frame, if any, with the player
 * who touched it.
 */
export function ContactLabelOverlay({ width, height, frame, ball, people, label, trail }: ContactLabelOverlayProps) {
  const unit = Math.max(width, height) / 1280;
  const here = ball[frame] ?? null;
  return (
    <svg className="contact-overlay" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" role="img" aria-label="Annotations">
      {people.map((p, i) => {
        const toucher = label !== null && p.track_id !== null && p.track_id === label.gt_track_id;
        const stroke = toucher ? '#ffffff' : (TEAM_STROKE[p.team ?? ''] ?? OTHER_STROKE);
        const [x0, y0, x1, y1] = p.box;
        return (
          <g key={`${p.track_id ?? 'x'}-${i}`} data-testid="label-person">
            <rect
              x={x0}
              y={y0}
              width={x1 - x0}
              height={y1 - y0}
              fill="none"
              stroke={stroke}
              strokeOpacity={toucher ? 1 : 0.5}
              strokeWidth={(toucher ? 2.5 : 1) * unit}
            />
            {p.track_id !== null ? (
              <text
                x={x0}
                y={y0 - 2 * unit}
                fontSize={9 * unit}
                fill={stroke}
                fillOpacity={toucher ? 1 : 0.7}
                stroke="#000"
                strokeWidth={2 * unit}
                paintOrder="stroke"
              >
                {`#${p.track_id}`}
              </text>
            ) : null}
          </g>
        );
      })}
      {trail
        ? runs(ball, frame - TRAIL_BEFORE, frame).map((points, i) => (
            <polyline key={`b${i}`} points={points} fill="none" stroke="#ffffff" strokeOpacity={0.8} strokeWidth={1.5 * unit} />
          ))
        : null}
      {trail
        ? runs(ball, frame, frame + TRAIL_AFTER).map((points, i) => (
            <polyline
              key={`a${i}`}
              points={points}
              fill="none"
              stroke="#ffe066"
              strokeOpacity={0.7}
              strokeWidth={1.2 * unit}
              strokeDasharray={`${4 * unit} ${3 * unit}`}
            />
          ))
        : null}
      {here !== null ? (
        <circle
          data-testid="label-ball"
          cx={here[0]}
          cy={here[1]}
          r={12 * unit}
          fill="none"
          stroke={label !== null ? '#ff3b6b' : '#ffffff'}
          strokeWidth={(label !== null ? 2.5 : 1.5) * unit}
        />
      ) : null}
      {label !== null ? (
        <text
          x={(here?.[0] ?? width / 2) + 16 * unit}
          y={(here?.[1] ?? 40 * unit) - 14 * unit}
          fontSize={12 * unit}
          fontWeight={700}
          fill="#ff3b6b"
          stroke="#000"
          strokeWidth={2.5 * unit}
          paintOrder="stroke"
        >
          {`CONTACT ${label.kind}${label.sure ? '' : '?'}`}
        </text>
      ) : null}
    </svg>
  );
}
