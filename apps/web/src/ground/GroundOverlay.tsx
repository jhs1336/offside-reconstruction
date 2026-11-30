import { CONFIDENCE_COLOUR, type GroundPosition } from './ground-api';

interface GroundOverlayProps {
  readonly width: number;
  readonly height: number;
  /** The positions to draw, each with a label (e.g. the track ID). */
  readonly positions: readonly { readonly key: string; readonly position: GroundPosition; readonly label?: string }[];
  readonly selected?: string | null;
}

/**
 * Where each person meets the pitch: a ring at the ground position, coloured
 * by confidence (green: both feet seen; amber: one foot, the hips, the mask,
 * or filled along the track; red: the box or a long gap), with a dot on each foot seen. A
 * lifted foot is hollow; while airborne the ring is dashed and the feet's
 * height is written beside it.
 */
export function GroundOverlay({ width, height, positions, selected = null }: GroundOverlayProps) {
  const unit = Math.max(width, height) / 1280;
  return (
    <svg
      className="ground-overlay"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      aria-label="Ground positions"
      role="img"
    >
      {positions.map(({ key, position: p, label }) => {
        const colour = CONFIDENCE_COLOUR[p.confidence];
        const picked = selected === key;
        const r = (picked ? 6 : 4.5) * unit;
        return (
          <g key={key} data-testid="ground-position" data-method={p.method} data-airborne={p.airborne ? 'true' : undefined}>
            {p.feet.map((f) => (
              <circle
                key={f.side}
                cx={f.image[0]}
                cy={f.image[1]}
                r={1.8 * unit}
                fill={f.planted === false ? 'none' : colour}
                stroke={colour}
                strokeWidth={0.8 * unit}
                data-testid="ground-foot"
              />
            ))}
            <circle
              cx={p.image[0]}
              cy={p.image[1]}
              r={r}
              fill="none"
              stroke={picked ? '#ffffff' : colour}
              strokeWidth={1.6 * unit}
              strokeDasharray={p.airborne ? `${2 * unit} ${2 * unit}` : undefined}
            />
            <line
              x1={p.image[0] - r}
              x2={p.image[0] + r}
              y1={p.image[1]}
              y2={p.image[1]}
              stroke={colour}
              strokeWidth={0.8 * unit}
            />
            {label !== undefined || p.airborne ? (
              <text
                x={p.image[0] + r + 2 * unit}
                y={p.image[1] + 4 * unit}
                fontSize={10 * unit}
                fill={colour}
                stroke="#000"
                strokeWidth={2.5 * unit}
                paintOrder="stroke"
              >
                {[label, p.airborne && p.airborne_height_m !== null ? `↑${p.airborne_height_m.toFixed(2)} m` : null]
                  .filter(Boolean)
                  .join(' ')}
              </text>
            ) : null}
          </g>
        );
      })}
    </svg>
  );
}
