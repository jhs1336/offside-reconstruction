import type { ReactNode } from 'react';
import {
  motionText,
  sourceText,
  overallProgress,
  stageText,
  type CameraTrack,
  type CameraTrackStatus,
  type TrackedFrame,
} from './camera-track-api';

interface CameraTrackPanelProps {
  readonly status: CameraTrackStatus | null;
  readonly error: string | null;
  /** False until the incident's video is open and probed. */
  readonly canTrack: boolean;
  readonly onTrack: () => void;
  readonly showPitch: boolean;
  readonly onShowPitch: (show: boolean) => void;
  /** The tracked frame on screen, or null when it is outside the shot. */
  readonly frame: TrackedFrame | null;
}

function fixed(value: number, digits = 1): string {
  return value.toFixed(digits);
}

function Summary({ track }: { readonly track: CameraTrack }) {
  const m = track.movement;
  const shot = track.shot;
  const used = track.keyframes.filter((k) => k.status === 'used').length;
  const rejected = track.keyframes.filter((k) => k.status === 'rejected').length;
  const p = track.position_m;
  const sp = track.position_sigma_m;
  return (
    <dl className="frame-panel__facts">
      {shot ? (
        <>
          <dt>Shot</dt>
          <dd>
            frames {shot.first_frame}–{shot.last_frame} ({track.frames.length} tracked)
          </dd>
        </>
      ) : null}
      {m ? (
        <>
          <dt>Camera</dt>
          <dd>
            {m.label === 'static'
              ? 'did not move'
              : `moved on ${Math.round(100 * m.moving_share)}% of frames`}
          </dd>
          <dt>Pan · tilt</dt>
          <dd>
            {fixed(m.pan_range_deg)}° · {fixed(m.tilt_range_deg)}° (up to {fixed(m.max_pan_rate_deg_s)}°/s)
          </dd>
          <dt>Zoom</dt>
          <dd>
            ×{m.zoom_ratio.toFixed(2)} · {fixed(m.fov_range_deg[0])}–{fixed(m.fov_range_deg[1])}° across
          </dd>
        </>
      ) : null}
      {p && sp ? (
        <>
          <dt>Position</dt>
          <dd title="Along the pitch, height, across the pitch (m), with one-sigma uncertainty">
            {fixed(p[0])}±{fixed(sp[0])}, {fixed(p[1])}±{fixed(sp[1])}, {fixed(p[2])}±{fixed(sp[2])} m
          </dd>
        </>
      ) : null}
      <dt>Keyframes</dt>
      <dd>
        {used} used{rejected ? `, ${rejected} left out` : ''} of {track.keyframes.length} calibrated
      </dd>
    </dl>
  );
}

function FrameFacts({ frame }: { readonly frame: TrackedFrame }) {
  const u = frame.uncertainty;
  return (
    <dl className="frame-panel__facts" aria-label="This frame's camera">
      <dt>This frame</dt>
      <dd>{sourceText(frame.source)}</dd>
      <dt>Focal length</dt>
      <dd>
        {Math.round(frame.focal_px)} px ({fixed(frame.fov_deg[0])}° across)
        {u ? ` ±${fixed(100 * u.focal_relative)}%` : ''}
      </dd>
      <dt>Pan · tilt</dt>
      <dd>
        {fixed(frame.pan_deg, 2)}° · {fixed(frame.tilt_deg, 2)}°
      </dd>
      <dt>Moving</dt>
      <dd>
        {motionText(frame.motion)} ({fixed(frame.pan_rate_deg_s)}°/s, zoom{' '}
        {frame.zoom_rate_s >= 0 ? '+' : ''}
        {fixed(100 * frame.zoom_rate_s)}%/s)
      </dd>
      {u ? (
        <>
          <dt>Uncertainty</dt>
          <dd>pitch lines ±{fixed(u.image_px)} px</dd>
        </>
      ) : null}
    </dl>
  );
}

/**
 * Track the camera through the incident's shot, and what the track says
 * about the shot and about the frame on screen.
 */
export function CameraTrackPanel({
  status,
  error,
  canTrack,
  onTrack,
  showPitch,
  onShowPitch,
  frame,
}: CameraTrackPanelProps) {
  const record = status?.record ?? null;
  const track = record?.track ?? null;
  const running = status?.state === 'running';
  let body: ReactNode;
  if (status === null) {
    body = <p className="frame-panel__note">Loading…</p>;
  } else if (running) {
    const p = status.progress;
    const overall = p ? Math.round(overallProgress(p) * 100) : 0;
    body = (
      <div role="status">
        <p className="frame-panel__note">Overall: {overall}%</p>
        <progress aria-label="Overall progress" max={100} value={overall} />
        <p className="frame-panel__note">{p ? stageText(p.stage) : 'Starting'}…</p>
        {p && p.total > 0 ? <progress aria-label="This step" max={p.total} value={p.done} /> : null}
      </div>
    );
  } else if (track === null) {
    body = (
      <p className="frame-panel__note">
        A broadcast camera pans and zooms, so one calibrated frame does not hold for the frames
        around it. Tracking calibrates frames through the incident&apos;s shot and follows the
        picture between them, giving every frame its own camera.
      </p>
    );
  } else if (track.status !== 'ok') {
    body = (
      <ul className="frame-panel__warnings">
        {track.warnings.map((w) => (
          <li key={w}>{w}</li>
        ))}
      </ul>
    );
  } else {
    body = (
      <>
        <Summary track={track} />
        <label className="camera-track__toggle">
          <input type="checkbox" checked={showPitch} onChange={(e) => onShowPitch(e.target.checked)} />
          Draw the pitch through each frame&apos;s camera
        </label>
        {frame ? (
          <FrameFacts frame={frame} />
        ) : (
          <p className="frame-panel__note">This frame is outside the tracked shot.</p>
        )}
        {track.warnings.length > 0 ? (
          <ul className="frame-panel__warnings">
            {track.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        ) : null}
      </>
    );
  }
  return (
    <section className="frame-panel camera-track" aria-label="Camera tracking">
      <h2>Camera through the shot</h2>
      {body}
      {status?.state === 'failed' && status.error ? (
        <p className="frame-tool__error" role="alert">
          {status.error}
        </p>
      ) : null}
      {status?.stale ? (
        <p className="frame-panel__note" role="note">
          The incident&apos;s calibration has been saved again since this track was made. Track
          again to use it.
        </p>
      ) : null}
      {error ? (
        <p className="frame-tool__error" role="alert">
          {error}
        </p>
      ) : null}
      {!running ? (
        <button type="button" disabled={!canTrack} onClick={onTrack}>
          {track === null ? 'Track the camera' : 'Track again'}
        </button>
      ) : null}
      {!canTrack && !running ? (
        <p className="frame-panel__note">The incident&apos;s video must be open to track the camera.</p>
      ) : null}
    </section>
  );
}
