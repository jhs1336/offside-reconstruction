import type { CalibrationFit, CalibrationPointInput, Landmark } from './calibration-api';
import { applyHomography, pathData } from './calibration';

interface CalibrationOverlayProps {
  readonly width: number;
  readonly height: number;
  readonly fit: CalibrationFit;
  readonly landmarks: readonly Landmark[];
  readonly points: readonly CalibrationPointInput[];
  /** Markings to draw brighter: the ones through the selected landmark. */
  readonly highlighted: ReadonlySet<string>;
}

/**
 * The fitted pitch drawn back onto the frame, in source pixels: every
 * marking, a ring where each unplaced landmark should be, and a line from
 * each click to where the fit puts its landmark.
 */
export function CalibrationOverlay({
  width,
  height,
  fit,
  landmarks,
  points,
  highlighted,
}: CalibrationOverlayProps) {
  const h = fit.homography_pitch_to_image;
  if (fit.status !== 'ok' || h === null) return null;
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
      {fit.projected_markings.map((m) =>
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
      {fit.projected_landmarks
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
        const l = byId.get(p.landmark_id);
        const mapped = l ? applyHomography(h, l.x, l.z) : null;
        if (mapped === null) return null;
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
