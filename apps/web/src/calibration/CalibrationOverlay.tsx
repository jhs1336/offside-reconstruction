import type {
  CalibrationPointInput,
  Landmark,
  Point2,
  ProjectedLandmark,
  ProjectedMarking,
} from './calibration-api';
import { pathData } from './calibration';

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
}

/**
 * The fitted pitch drawn back onto the frame, in source pixels: every
 * marking, a ring where each unplaced landmark should be, and a line from
 * each click to where the calibration puts its landmark.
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
}: CalibrationOverlayProps) {
  const byId = new Map(landmarks.map((l) => [l.id, l]));
  const placed = new Set(points.map((p) => p.landmark_id));
  // Sizes in source pixels, so they scale with the frame like the image.
  const unit = Math.max(width, height) / 1280;

  return (
    <svg
      className="calibration-overlay"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      data-testid="calibration-overlay"
    >
      {markings.map((m) =>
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
      )}
      {goalFrames.map((m) =>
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
      )}
      {projectedLandmarks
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
            <title>{byId.get(p.landmark_id)?.name ?? p.landmark_id}</title>
          </circle>
        ))}
      {points.map((p) => {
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
      })}
    </svg>
  );
}
