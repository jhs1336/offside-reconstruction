import type {
  CalibrationPointInput,
  CalibrationValidation,
  Landmark,
  Point2,
  ProjectedLandmark,
  ProjectedMarking,
} from './calibration-api';
import { pathData, residualTone, type OverlayLayer } from './calibration';

interface CalibrationOverlayProps {
  readonly width: number;
  readonly height: number;
  /** Every pitch marking drawn through the calibration. */
  readonly markings: readonly ProjectedMarking[];
  /** Landmarks the calibration puts inside the frame. */
  readonly projectedLandmarks: readonly ProjectedLandmark[];
  readonly landmarks: readonly Landmark[];
  readonly points: readonly CalibrationPointInput[];
  /** Where the calibration puts each placed landmark. */
  readonly predicted: ReadonlyMap<string, Point2>;
  /** Markings to draw brighter: the ones through the selected landmark. */
  readonly highlighted: ReadonlySet<string>;
  /** Goal posts and crossbars drawn through the camera. */
  readonly goalFrames?: readonly ProjectedMarking[];
  /** The calibration checked against the frame: detections, residuals, grid. */
  readonly validation?: CalibrationValidation | null;
  /** Which layers to draw. */
  readonly layers: ReadonlySet<OverlayLayer>;
}

/**
 * The calibration's visual check, in source pixels, as layers: the world
 * grid; the lines the detector found; the predicted lines (the template
 * through the calibration, and the goal frames through the camera); known
 * landmarks where the calibration puts them and those the network found;
 * and residuals from each detected point or click to where the calibration
 * puts it.
 */
export function CalibrationOverlay({
  width,
  height,
  markings,
  projectedLandmarks,
  landmarks,
  points,
  predicted,
  highlighted,
  goalFrames = [],
  validation = null,
  layers,
}: CalibrationOverlayProps) {
  const byId = new Map(landmarks.map((l) => [l.id, l]));
  const placed = new Set(points.map((p) => p.landmark_id));
  // Sizes in source pixels, so they scale with the frame like the image.
  const unit = Math.max(width, height) / 1280;
  const overlay = validation?.overlay;
  const network = (validation?.landmarks ?? []).filter((r) => r.source === 'network');
  const name = (id: string) => byId.get(id)?.name ?? id;

  return (
    <svg
      className="calibration-overlay"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      data-testid="calibration-overlay"
    >
      {layers.has('grid') && overlay ? (
        <g data-testid="overlay-grid">
          {overlay.world_grid.map((g) =>
            g.polylines.map((line, i) => (
              <path
                key={`${g.axis}${g.value_m}-${i}`}
                className="calibration-overlay__grid"
                strokeWidth={0.8 * unit}
                d={pathData(line)}
              />
            )),
          )}
          {overlay.grid_labels.map((l) => (
            <text
              key={`${l.x},${l.z}`}
              className="calibration-overlay__grid-label"
              x={l.u + 3 * unit}
              y={l.v - 3 * unit}
              fontSize={11 * unit}
            >
              {`${l.x},${l.z}`}
            </text>
          ))}
        </g>
      ) : null}
      {layers.has('detected') && overlay ? (
        <g data-testid="overlay-detected">
          {overlay.detected_segments.map(([u1, v1, u2, v2], i) => (
            <line
              key={i}
              className="calibration-overlay__detected"
              x1={u1}
              y1={v1}
              x2={u2}
              y2={v2}
              strokeWidth={1.5 * unit}
            />
          ))}
          {overlay.unexplained_points.map(([u, v], i) => (
            <circle key={i} className="calibration-overlay__unexplained" cx={u} cy={v} r={1.8 * unit} />
          ))}
        </g>
      ) : null}
      {layers.has('predicted')
        ? markings.map((m) =>
            m.polylines.map((line, i) => (
              <path
                key={`${m.marking_id}-${i}`}
                className={
                  highlighted.has(m.marking_id)
                    ? 'calibration-overlay__line calibration-overlay__line--active'
                    : 'calibration-overlay__line'
                }
                strokeWidth={1.5 * unit}
                d={pathData(line)}
              />
            )),
          )
        : null}
      {layers.has('predicted')
        ? goalFrames.map((m) =>
            m.polylines.map((line, i) => (
              <path
                key={`${m.marking_id}-${i}`}
                className="calibration-overlay__goal"
                strokeWidth={1.5 * unit}
                d={pathData(line)}
              >
                <title>Goal frame through the camera</title>
              </path>
            )),
          )
        : null}
      {layers.has('residuals') && overlay ? (
        <g data-testid="overlay-residuals">
          {overlay.line_residuals.map((r, i) => (
            <line
              key={i}
              className={`calibration-overlay__vector calibration-overlay__vector--${residualTone(r.error_px, width)}`}
              x1={r.u}
              y1={r.v}
              x2={r.to_u}
              y2={r.to_v}
              strokeWidth={1.2 * unit}
            />
          ))}
        </g>
      ) : null}
      {layers.has('landmarks')
        ? projectedLandmarks
            .filter((p) => !placed.has(p.landmark_id))
            .map((p) => (
              <circle
                key={p.landmark_id}
                className="calibration-overlay__predicted"
                cx={p.u}
                cy={p.v}
                r={4 * unit}
                strokeWidth={1.2 * unit}
              >
                <title>{name(p.landmark_id)}</title>
              </circle>
            ))
        : null}
      {layers.has('landmarks')
        ? network.map((r) => {
            const s = 4 * unit;
            return (
              <g key={`net-${r.landmark_id}`} className="calibration-overlay__found">
                <title>
                  {`${name(r.landmark_id)} found by the network` +
                    (r.error_px === null ? '' : `, ${r.error_px.toFixed(1)} px from the calibration`)}
                </title>
                <line x1={r.u - s} y1={r.v - s} x2={r.u + s} y2={r.v + s} strokeWidth={1.5 * unit} />
                <line x1={r.u - s} y1={r.v + s} x2={r.u + s} y2={r.v - s} strokeWidth={1.5 * unit} />
              </g>
            );
          })
        : null}
      {layers.has('residuals')
        ? network.map((r) =>
            r.predicted_u === null || r.predicted_v === null ? null : (
              <line
                key={`net-res-${r.landmark_id}`}
                className={`calibration-overlay__vector calibration-overlay__vector--${residualTone(r.error_px ?? 0, width)}`}
                x1={r.u}
                y1={r.v}
                x2={r.predicted_u}
                y2={r.predicted_v}
                strokeWidth={1.5 * unit}
              />
            ),
          )
        : null}
      {layers.has('residuals')
        ? points.map((p) => {
            const mapped = predicted.get(p.landmark_id);
            if (mapped === undefined) return null;
            return (
              <line
                key={p.landmark_id}
                className="calibration-overlay__residual"
                x1={p.u}
                y1={p.v}
                x2={mapped[0]}
                y2={mapped[1]}
                strokeWidth={1.5 * unit}
              />
            );
          })
        : null}
    </svg>
  );
}
