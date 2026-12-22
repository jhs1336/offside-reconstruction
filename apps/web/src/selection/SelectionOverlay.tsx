import type { OffsideSelection, Point2 } from './selection-api';
import { BALL_COLOUR, BALL_KEY, membersByKey, personColour, ROLE_COLOUR, ROLE_TAG } from './selection';

interface SelectionOverlayProps {
  readonly width: number;
  readonly height: number;
  readonly selection: OffsideSelection;
  readonly selectedKey: string | null;
  /** Body points the user marked, by person. */
  readonly marks?: readonly { readonly key: string; readonly image: Point2 }[];
}

/**
 * The selection over the incident frame, in source pixels: every person's
 * box in their team's colour (thin), the selected roles' boxes in the role
 * colour with a tag (ATT, DEF, PASS) and the person's key, where each
 * person stands (a dot; a diamond where you clicked it), the body points
 * you marked (a cross), and the ball.
 */
export function SelectionOverlay({ width, height, selection, selectedKey, marks = [] }: SelectionOverlayProps) {
  const unit = Math.max(width, height) / 1280;
  const font = 11 * unit;
  const members = membersByKey(selection);
  const ball = selection.ball;
  return (
    <svg
      className="selection-overlay"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      aria-label="Offside selection"
      role="img"
    >
      {selection.people.map((p) => {
        const role = members.get(p.key)?.role ?? null;
        const selected = p.key === selectedKey;
        const colour = personColour(p);
        const stroke = role !== null ? ROLE_COLOUR[role] : colour;
        const [u, v] = p.image;
        const clicked = p.method === 'clicked';
        const r = 3 * unit;
        const labelAt = p.box ? { x: p.box.x_min, y: p.box.y_min - 3 * unit } : { x: u + 6 * unit, y: v - 6 * unit };
        return (
          <g key={p.key} data-testid="selection-person" data-key={p.key} data-role={role ?? undefined}>
            {p.box ? (
              <rect
                x={p.box.x_min}
                y={p.box.y_min}
                width={p.box.x_max - p.box.x_min}
                height={p.box.y_max - p.box.y_min}
                fill="none"
                stroke={selected ? '#ffffff' : stroke}
                strokeOpacity={role !== null || selected ? 1 : 0.55}
                strokeWidth={(role !== null ? 2 : 1) * unit * (selected ? 1.6 : 1)}
              />
            ) : (
              <circle cx={u} cy={v} r={9 * unit} fill="none" stroke={selected ? '#ffffff' : stroke} strokeWidth={2 * unit} />
            )}
            {clicked ? (
              <path
                d={`M${u} ${v - r * 1.4}L${u + r * 1.4} ${v}L${u} ${v + r * 1.4}L${u - r * 1.4} ${v}Z`}
                fill={colour}
                stroke="#000"
                strokeWidth={0.6 * unit}
              />
            ) : (
              <circle cx={u} cy={v} r={r} fill={colour} stroke="#000" strokeWidth={0.6 * unit} />
            )}
            {role !== null || selected ? (
              <text
                x={labelAt.x}
                y={labelAt.y}
                fontSize={font}
                fill={stroke}
                stroke="#000"
                strokeWidth={2.5 * unit}
                paintOrder="stroke"
                fontWeight={700}
              >
                {role !== null ? `${ROLE_TAG[role]} ${p.key}` : p.key}
              </text>
            ) : null}
          </g>
        );
      })}
      {marks.map(({ key, image: [u, v] }) => (
        <path
          key={`mark-${key}`}
          data-testid="selection-mark"
          d={`M${u - 5 * unit} ${v}H${u + 5 * unit}M${u} ${v - 5 * unit}V${v + 5 * unit}`}
          stroke="#ffeb3b"
          strokeWidth={1.5 * unit}
        />
      ))}
      {ball ? (
        <g data-testid="selection-ball">
          <circle
            cx={ball.image[0]}
            cy={ball.image[1]}
            r={8 * unit}
            fill="none"
            stroke={selectedKey === BALL_KEY ? '#ffeb3b' : BALL_COLOUR}
            strokeWidth={2 * unit}
            strokeDasharray={ball.source === 'corrected' ? undefined : `${3 * unit} ${2 * unit}`}
          />
          <text
            x={ball.image[0] + 10 * unit}
            y={ball.image[1] - 6 * unit}
            fontSize={font}
            fill={BALL_COLOUR}
            stroke="#000"
            strokeWidth={2.5 * unit}
            paintOrder="stroke"
          >
            {ball.height_m >= 0.2 ? `Ball ↑${ball.height_m.toFixed(2)} m` : 'Ball'}
          </text>
        </g>
      ) : null}
    </svg>
  );
}
