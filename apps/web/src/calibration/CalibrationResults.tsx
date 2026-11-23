import type { CalibrationPointInput, Landmark, ManualCalibration } from './calibration-api';
import { CameraSummary } from './CameraSummary';

interface CalibrationResultsProps {
  readonly fit: ManualCalibration | null;
  /** Pitch width (m), for describing the camera's position. */
  readonly pitchWidth: number;
  readonly pending: boolean;
  readonly error: string | null;
  readonly landmarks: readonly Landmark[];
  readonly points: readonly CalibrationPointInput[];
  readonly activeId: string | null;
  readonly onSelect: (landmarkId: string) => void;
  readonly onRemove: (landmarkId: string) => void;
}

const RATING_TEXT = {
  good: 'Good',
  fair: 'Fair: check the points with the largest errors',
  poor: 'Poor: at least one point is probably wrong',
  unchecked: 'Unchecked: four points always fit exactly',
} as const;

const METHOD_TEXT = {
  exact: 'exact fit (4 points)',
  least_squares: 'least squares',
  ransac: 'RANSAC with outlier rejection',
} as const;

const px = (value: number | null | undefined) =>
  value === null || value === undefined ? '–' : value.toFixed(1);

/** Placed points with their errors, and the fit's quality summary. */
export function CalibrationResults({
  fit,
  pitchWidth,
  pending,
  error,
  landmarks,
  points,
  activeId,
  onSelect,
  onRemove,
}: CalibrationResultsProps) {
  const names = new Map(landmarks.map((l) => [l.id, l.name]));
  const residuals = new Map((fit?.residuals ?? []).map((r) => [r.landmark_id, r]));
  const camera = new Map((fit?.camera?.quality?.clicks ?? []).map((c) => [c.landmark_id, c]));
  const q = fit?.status === 'ok' ? fit.quality : null;

  return (
    <section className="frame-panel calibration__results" aria-label="Calibration result">
      <h2>Fit {pending ? <span className="frame-panel__note">· updating…</span> : null}</h2>
      {error ? (
        <p className="frame-tool__error" role="alert">
          {error}
        </p>
      ) : null}
      {q && fit?.method ? (
        <dl className="frame-panel__facts">
          <dt>Quality</dt>
          <dd className={`calibration-rating calibration-rating--${q.rating}`}>{RATING_TEXT[q.rating]}</dd>
          <dt>Method</dt>
          <dd>{METHOD_TEXT[fit.method]}</dd>
          <dt>Inliers</dt>
          <dd>
            {q.inlier_count} of {q.point_count}
          </dd>
          <dt>Image error</dt>
          <dd>
            RMS {px(q.rms_image_px)} px · max {px(q.max_image_px)} px
          </dd>
          <dt>Pitch error</dt>
          <dd>
            RMS {q.rms_pitch_m.toFixed(2)} m · max {q.max_pitch_m.toFixed(2)} m
          </dd>
          <dt>Coverage</dt>
          <dd>{Math.round(q.coverage * 100)}% of the frame</dd>
        </dl>
      ) : null}
      {fit && fit.warnings.length > 0 ? (
        <ul className="frame-panel__warnings">
          {fit.warnings.map((w) => (
            <li key={w}>{w}</li>
          ))}
        </ul>
      ) : null}
      {fit?.status === 'ok' ? <CameraSummary camera={fit.camera} pitchWidth={pitchWidth} /> : null}

      <h3>Points</h3>
      {points.length === 0 ? (
        <p className="frame-panel__note">No points yet.</p>
      ) : (
        <table className="calibration-points">
          <thead>
            <tr>
              <th>#</th>
              <th>Landmark</th>
              <th title="Distance from the click to where the fit puts the landmark">Error px</th>
              <th title="Error when the fit is made without this point">Without px</th>
              <th>
                <span className="visually-hidden">Remove</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {points.map((p, i) => {
              const r = residuals.get(p.landmark_id);
              // Goal-frame points are fitted by the camera, not the homography.
              const above = r === undefined ? camera.get(p.landmark_id) : undefined;
              const classes = [];
              if (p.landmark_id === activeId) classes.push('calibration-points__row--active');
              if (r && !r.inlier) classes.push('calibration-points__row--rejected');
              return (
                <tr key={p.landmark_id} className={classes.join(' ') || undefined}>
                  <td>{i + 1}</td>
                  <td>
                    <button
                      type="button"
                      className="calibration-points__name"
                      onClick={() => onSelect(p.landmark_id)}
                    >
                      {names.get(p.landmark_id) ?? p.landmark_id}
                    </button>
                    {r && !r.inlier ? <span className="calibration-points__flag"> outlier</span> : null}
                  </td>
                  <td>{px(r?.image_error_px ?? above?.image_error_px)}</td>
                  <td>{above ? 'camera' : px(r?.leave_one_out_px)}</td>
                  <td>
                    <button
                      type="button"
                      aria-label={`Remove ${names.get(p.landmark_id) ?? p.landmark_id}`}
                      onClick={() => onRemove(p.landmark_id)}
                    >
                      ×
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </section>
  );
}
