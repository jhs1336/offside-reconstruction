import { actionLabel, PART_LABEL, type TouchRecord } from './pass-scan-api';

interface TouchOverlayProps {
  readonly width: number;
  readonly height: number;
  readonly touch: TouchRecord;
  /** Frames from the touch's contact frame to the frame on screen. */
  readonly offset: number;
}

/**
 * A suggested touch over the frames around it, in source pixels: where the
 * ball's paths meet (a ring; none when the ball was not seen) and the
 * player who most likely touched it.
 */
export function TouchOverlay({ width, height, touch, offset }: TouchOverlayProps) {
  const unit = Math.max(width, height) / 1280;
  const point = touch.point;
  const box = touch.toucher_box;
  const atContact = offset === 0;
  const [x, y] = point ?? (box !== null ? [box[2], box[1]] : [24 * unit, 40 * unit]);
  const what = [
    touch.action ? actionLabel(touch.action) : null,
    touch.part !== null ? (PART_LABEL[touch.part] ?? touch.part) : null,
  ].filter((s) => s !== null);
  return (
    <svg className="touch-overlay" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" role="img" aria-label="Suggested touch">
      {box !== null ? (
        <rect
          x={box[0]}
          y={box[1]}
          width={box[2] - box[0]}
          height={box[3] - box[1]}
          fill="none"
          stroke="#ffe066"
          strokeOpacity={atContact ? 1 : 0.5}
          strokeWidth={2 * unit}
          strokeDasharray={atContact ? undefined : `${4 * unit} ${3 * unit}`}
        />
      ) : null}
      {point !== null ? (
        <circle
          data-testid="touch-point"
          cx={x}
          cy={y}
          r={14 * unit}
          fill="none"
          stroke="#ff3b6b"
          strokeOpacity={atContact ? 1 : 0.5}
          strokeWidth={2 * unit}
        />
      ) : null}
      <text
        x={x + 18 * unit}
        y={y - 16 * unit}
        fontSize={12 * unit}
        fontWeight={700}
        fill="#ffe066"
        stroke="#000"
        strokeWidth={2.5 * unit}
        paintOrder="stroke"
      >
        {`${atContact ? 'Suggested contact' : `${offset > 0 ? '+' : ''}${offset} from suggestion`}${what
          .map((s) => ` · ${s}`)
          .join('')}`}
      </text>
    </svg>
  );
}
