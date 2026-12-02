import { SOURCE_COLOUR, type BallDetection, type BallTrackPoint } from './ball-track-api';

interface BallTrackOverlayProps {
  /** The tracker's point in the frame on screen (null: it does not have the ball). */
  readonly point: BallTrackPoint | null;
  /** The track's recent points on the same segment, oldest first, ending with `point`. */
  readonly trail: readonly BallTrackPoint[];
  /** The detector's candidates in this frame, drawn when given. */
  readonly candidates?: readonly BallDetection[];
  readonly width: number;
  readonly height: number;
}

const LABEL: Record<BallTrackPoint['source'], (p: BallTrackPoint) => string> = {
  detected: (p) => `ball ${(p.detection?.confidence ?? p.reliability).toFixed(2)}`,
  flow: (p) => `ball? flow +${p.frames_since_detection}f`,
  interpolated: (p) => `ball? interpolated ±${p.frames_since_detection}f`,
  predicted: (p) => `ball? predicted +${p.frames_since_detection}f`,
};

/**
 * The ball in the frame on screen. A detected ball is a solid amber ring;
 * a position the tracker did not see in this frame (followed by flow,
 * interpolated or predicted) is a dashed ring in another colour, with a
 * dotted circle of two standard deviations around it, so it is never
 * mistaken for a detection. The recent path is drawn behind it (dashed
 * where not detected), and with `candidates` every candidate the detector
 * found, grey, with its score.
 */
export function BallTrackOverlay({ point, trail, candidates, width, height }: BallTrackOverlayProps) {
  const unit = Math.max(width, height) / 1280;
  return (
    <svg
      className="player-track-overlay"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      data-testid="ball-track-overlay"
    >
      {(candidates ?? []).map((c, i) => (
        <g key={`c-${i}`} data-testid="ball-candidate">
          <circle
            cx={c.x}
            cy={c.y}
            r={Math.max(c.width, c.height) / 2 + 3 * unit}
            fill="none"
            stroke="#cbd5e1"
            strokeWidth={1 * unit}
          />
          <text x={c.x + 8 * unit} y={c.y + 12 * unit} fill="#cbd5e1" fontSize={9 * unit} className="player-track-overlay__label">
            {c.confidence.toFixed(2)}
          </text>
        </g>
      ))}
      {trail.slice(1).map((p, i) => {
        const q = trail[i];
        return (
          <line
            key={`t-${p.frame_index}`}
            x1={q.x}
            y1={q.y}
            x2={p.x}
            y2={p.y}
            stroke={SOURCE_COLOUR[p.source]}
            strokeOpacity={0.35 + (0.5 * (i + 1)) / trail.length}
            strokeWidth={1.5 * unit}
            strokeDasharray={p.source === 'detected' ? undefined : `${3 * unit} ${3 * unit}`}
          />
        );
      })}
      {point !== null ? (
        <g data-testid="ball-point" data-source={point.source}>
          {point.source !== 'detected' ? (
            <circle
              data-testid="ball-uncertainty"
              cx={point.x}
              cy={point.y}
              r={Math.max(2 * point.uncertainty_px, 4 * unit)}
              fill="none"
              stroke={SOURCE_COLOUR[point.source]}
              strokeOpacity={0.7}
              strokeWidth={1 * unit}
              strokeDasharray={`${1 * unit} ${3 * unit}`}
            />
          ) : null}
          <circle
            cx={point.x}
            cy={point.y}
            r={Math.max((point.size ?? 10) / 2 + 4 * unit, 7 * unit)}
            fill="none"
            stroke={SOURCE_COLOUR[point.source]}
            strokeWidth={(point.source === 'detected' ? 2.5 : 1.75) * unit}
            strokeDasharray={point.source === 'detected' ? undefined : `${4 * unit} ${3 * unit}`}
          />
          <text
            x={point.x + 10 * unit}
            y={point.y - 10 * unit}
            fill={SOURCE_COLOUR[point.source]}
            fontSize={12 * unit}
            className="player-track-overlay__label"
          >
            {LABEL[point.source](point)}
          </text>
        </g>
      ) : null}
    </svg>
  );
}
