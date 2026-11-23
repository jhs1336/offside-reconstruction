import type { CameraModel, CameraRating } from './calibration-api';

interface CameraSummaryProps {
  readonly camera: CameraModel | null | undefined;
  /** Pitch width (m), to say how far behind the near touchline the camera is. */
  readonly pitchWidth: number;
}

const RATING: Record<CameraRating, { readonly title: string; readonly text: string }> = {
  good: {
    title: 'Good',
    text: 'Positions on and above the pitch, such as a player’s head, can be used as they are.',
  },
  usable: {
    title: 'Usable',
    text: 'Positions above the pitch are less certain; the figures below say by how much.',
  },
  poor: {
    title: 'Poor',
    text: 'Do not rely on positions above the pitch from this camera.',
  },
};

const EVIDENCE: Record<string, string> = {
  'ground markings': 'pitch markings',
  'goal frame': 'goal posts and crossbar',
  clicks: 'your points',
  'camera position from other frames': 'other frames of this video',
};

const FOCAL_SOURCE: Record<string, string> = {
  measured: 'measured from the frame',
  prior: 'a typical broadcast value: this view has too little perspective to measure it',
  given: 'as given',
};

const fixed = (value: number, digits = 1) => value.toFixed(digits);

/** The camera behind a calibration, its uncertainty, and what it rests on. */
export function CameraSummary({ camera, pitchWidth }: CameraSummaryProps) {
  if (camera === null || camera === undefined) return null;
  if (camera.status !== 'ok' || !camera.intrinsics || !camera.pose || !camera.uncertainty || !camera.quality) {
    return (
      <section className="calibration-camera" aria-label="Camera">
        <h3>Camera</h3>
        <p className="frame-panel__note">No camera could be recovered: {camera.warnings.join(' ')}</p>
      </section>
    );
  }
  const { intrinsics, pose, uncertainty: u, quality } = camera;
  const [x, height, z] = pose.position_m;
  const [sx, sy, sz] = u.position_m;
  const rating = RATING[quality.rating];
  const behind = z - pitchWidth;
  const used = camera.evidence.map((e) => EVIDENCE[e] ?? e).join(', ');

  return (
    <section className="calibration-camera" aria-label="Camera">
      <h3>Camera</h3>
      <div className={`calibration-camera__rating calibration-camera__rating--${quality.rating}`} role="status">
        <strong>{rating.title}</strong> <span>{rating.text}</span>
      </div>
      <dl className="frame-panel__facts">
        <dt>Focal length</dt>
        <dd>
          {Math.round(intrinsics.focal_px)} px ({fixed(intrinsics.fov_deg[0])}° across) ±{' '}
          {Math.round(u.focal_relative * 100)}%
          <span className="frame-panel__note"> · {FOCAL_SOURCE[camera.focal_source ?? ''] ?? ''}</span>
        </dd>
        <dt>Position</dt>
        <dd>
          {fixed(x)} m along the pitch (±{fixed(sx)}), {fixed(height)} m high (±{fixed(sy)}),{' '}
          {behind >= 0
            ? `${fixed(behind)} m behind the near touchline`
            : z < 0
              ? `${fixed(-z)} m behind the far touchline`
              : `between the touchlines, ${fixed(z)} m from the far one`}{' '}
          (±{fixed(sz)})
          {camera.position_source === 'other_frames' ? (
            <span className="frame-panel__note"> · mostly from other frames of this video</span>
          ) : null}
        </dd>
        <dt>Pointing</dt>
        <dd>
          pan {fixed(pose.pan_deg)}°, tilt {fixed(pose.tilt_deg)}° down, roll {fixed(pose.roll_deg)}°
        </dd>
        <dt>Above the pitch</dt>
        <dd>
          {u.height_px === null
            ? '–'
            : `a player’s head is placed to within ${fixed(u.height_px)} px of where it should be relative to their feet (90% of the pitch)`}
        </dd>
        {quality.goal_rms_px !== null ? (
          <>
            <dt>Goal frame</dt>
            <dd>lines up to within {fixed(quality.goal_rms_px)} px (RMS)</dd>
          </>
        ) : null}
        <dt>Fitted to</dt>
        <dd>{used || '–'}</dd>
      </dl>
      {camera.warnings.length > 0 ? (
        <ul className="frame-panel__warnings">
          {camera.warnings.map((w) => (
            <li key={w}>{w}</li>
          ))}
        </ul>
      ) : null}
      <details className="calibration-auto__details">
        <summary>What the camera assumes</summary>
        <ul>
          {camera.assumptions.map((a) => (
            <li key={a}>{a}</li>
          ))}
        </ul>
        <p className="frame-panel__note">
          One frame of a flat pitch cannot fix every camera parameter, so these are assumed rather than
          measured. Uncertainties are one standard deviation.
        </p>
      </details>
    </section>
  );
}
