import type { Detection } from './detection-api';
import { CLASS_COLOUR, maskPath } from './detection';

export interface DetectionLayers {
  readonly boxes: boolean;
  readonly masks: boolean;
  readonly labels: boolean;
}

interface DetectionOverlayProps {
  readonly width: number;
  readonly height: number;
  /** Detections at or above their threshold. */
  readonly shown: readonly Detection[];
  /** Detections below it, drawn dashed and faint (pass [] to hide them). */
  readonly faint: readonly Detection[];
  readonly layers: DetectionLayers;
  readonly selectedId: string | null;
  /** A detection's colour; by default its class's. */
  readonly colourOf?: (d: Detection) => string;
  /** Text after a detection's label, e.g. its team. */
  readonly suffixOf?: (d: Detection) => string;
  /** Detections drawn with a dashed box (e.g. a close call). */
  readonly dashed?: ReadonlySet<string>;
}

const byClass = (d: Detection) => CLASS_COLOUR[d.class_name];

/** Detections drawn in source pixels: masks, boxes and labels. */
export function DetectionOverlay({
  width,
  height,
  shown,
  faint,
  layers,
  selectedId,
  colourOf = byClass,
  suffixOf,
  dashed,
}: DetectionOverlayProps) {
  const unit = Math.max(width, height) / 1280;
  const stroke = 1.5 * unit;
  const font = 11 * unit;
  return (
    <svg
      className="detection-overlay"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      aria-label="Detections"
      role="img"
    >
      {layers.masks
        ? shown.map((d) =>
            d.mask ? (
              <path
                key={`mask-${d.id}`}
                d={maskPath(d.mask)}
                fill={colourOf(d)}
                fillOpacity={0.35}
                data-testid="detection-mask"
              />
            ) : null,
          )
        : null}
      {layers.boxes
        ? faint.map((d) => (
            <rect
              key={`faint-${d.id}`}
              x={d.box.x_min}
              y={d.box.y_min}
              width={d.box.x_max - d.box.x_min}
              height={d.box.y_max - d.box.y_min}
              fill="none"
              stroke={colourOf(d)}
              strokeOpacity={0.45}
              strokeDasharray={`${4 * unit} ${4 * unit}`}
              strokeWidth={stroke * 0.7}
              data-testid="detection-faint"
            />
          ))
        : null}
      {shown.map((d) => {
        const selected = d.id === selectedId;
        const w = d.box.x_max - d.box.x_min;
        const h = d.box.y_max - d.box.y_min;
        const above = d.box.y_min - 3 * unit > font;
        const colour = colourOf(d);
        return (
          <g key={d.id} data-testid="detection-box" data-class={d.class_name}>
            {layers.boxes || selected ? (
              <rect
                x={d.box.x_min}
                y={d.box.y_min}
                width={w}
                height={h}
                fill="none"
                stroke={selected ? '#ffffff' : colour}
                strokeWidth={selected ? stroke * 2 : stroke}
                strokeDasharray={dashed?.has(d.id) && !selected ? `${5 * unit} ${3 * unit}` : undefined}
              />
            ) : null}
            {layers.labels || selected ? (
              <text
                x={d.box.x_min}
                y={above ? d.box.y_min - 3 * unit : d.box.y_max + font}
                fontSize={font}
                fill={colour}
                stroke="#000"
                strokeWidth={2.5 * unit}
                paintOrder="stroke"
              >
                {`${d.class_name} ${d.confidence.toFixed(2)}${d.source === 'corrected' ? ' ✎' : ''}${suffixOf?.(d) ?? ''}`}
              </text>
            ) : null}
          </g>
        );
      })}
    </svg>
  );
}
