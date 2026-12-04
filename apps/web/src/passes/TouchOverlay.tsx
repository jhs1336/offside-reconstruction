import { actionLabel, PART_LABEL, refinedFrame, type TouchRecord } from './pass-scan-api';

interface TouchOverlayProps {
  readonly width: number;
  readonly height: number;
  readonly touch: TouchRecord;
  /** The frame on screen. */
  readonly frame: number;
}

/**
 * A suggested touch over the frames around it, in source pixels. With
 * stage 2 (a refined touch, within its window): the ball in every frame of
 * the window (filled where it was detected, a dashed ring where it was
 * seen faintly, hollow where only its path says where it was), this
 * frame's ball ringed, the toucher's box, and a line from their part
 * nearest the ball to the ball with the distance. Otherwise: where the
 * ball's paths meet (a ring) and the player who most likely touched it.
 */
export function TouchOverlay({ width, height, touch, frame }: TouchOverlayProps) {
  const unit = Math.max(width, height) / 1280;
  const offset = frame - touch.frame_index;
  const atContact = offset === 0;
  const here = refinedFrame(touch, frame);
  const r = touch.refinement;
  const what = [
    touch.action ? actionLabel(touch.action) : null,
    touch.part !== null ? (PART_LABEL[touch.part] ?? touch.part) : null,
  ].filter((s) => s !== null);
  const [name, from] = here !== null ? ['Most likely contact', 'from the most likely'] : ['Suggested contact', 'from suggestion'];
  const caption = `${atContact ? name : `${offset > 0 ? '+' : ''}${offset} ${from}`}${
    here !== null ? ` · ${Math.round(here.probability * 100)}%` : ''
  }${what.map((s) => ` · ${s}`).join('')}`;
  const text = (x: number, y: number) => (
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
      {caption}
    </text>
  );

  if (r && here !== null) {
    const ball = here.ball;
    const box = here.toucher_box;
    const [cx, cy] = ball ?? (box !== null ? [box[2], box[1]] : [24 * unit, 40 * unit]);
    return (
      <svg className="touch-overlay" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" role="img" aria-label="Suggested touch">
        {r.frames.map((f) =>
          f.ball === null ? null : (
            <circle
              key={f.frame_index}
              data-testid="window-ball"
              data-source={f.ball_source ?? undefined}
              cx={f.ball[0]}
              cy={f.ball[1]}
              r={(f.frame_index === frame ? 5 : 3) * unit}
              fill={f.ball_source === 'detected' ? '#ff3b6b' : 'none'}
              fillOpacity={f.frame_index === frame ? 1 : 0.6}
              stroke="#ff3b6b"
              strokeWidth={1.5 * unit}
              strokeDasharray={f.ball_source === 'weak' ? `${2 * unit} ${2 * unit}` : undefined}
            />
          ),
        )}
        {box !== null ? (
          <rect
            x={box[0]}
            y={box[1]}
            width={box[2] - box[0]}
            height={box[3] - box[1]}
            fill="none"
            stroke="#ffe066"
            strokeOpacity={atContact ? 1 : 0.6}
            strokeWidth={2 * unit}
          />
        ) : null}
        {ball !== null ? (
          <circle data-testid="touch-point" cx={ball[0]} cy={ball[1]} r={14 * unit} fill="none" stroke="#ff3b6b" strokeWidth={2 * unit} />
        ) : null}
        {ball !== null && here.part_point !== null ? (
          <>
            <line
              data-testid="contact-line"
              x1={here.part_point[0]}
              y1={here.part_point[1]}
              x2={ball[0]}
              y2={ball[1]}
              stroke="#7cf0ff"
              strokeWidth={1.5 * unit}
            />
            <circle cx={here.part_point[0]} cy={here.part_point[1]} r={4 * unit} fill="#7cf0ff" />
          </>
        ) : null}
        {text(cx, cy)}
      </svg>
    );
  }

  const point = touch.point;
  const box = touch.toucher_box;
  const [x, y] = point ?? (box !== null ? [box[2], box[1]] : [24 * unit, 40 * unit]);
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
      {text(x, y)}
    </svg>
  );
}
