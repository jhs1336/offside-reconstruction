import type { ReactNode } from 'react';
import { SOURCE_COLOUR, SOURCE_LABEL, type BallSource, type BallTrackPoint, type BallTrackStatus } from './ball-track-api';

interface BallTrackPanelProps {
  readonly status: BallTrackStatus | null;
  readonly error: string | null;
  /** False until the incident's video is open and probed. */
  readonly canTrack: boolean;
  readonly onTrack: () => void;
  readonly show: boolean;
  readonly onShow: (show: boolean) => void;
  readonly showCandidates: boolean;
  readonly onShowCandidates: (show: boolean) => void;
  /** The frame on screen's index (null outside the tracked window). */
  readonly frameIndex: number | null;
  /** The tracker's point in the frame on screen. */
  readonly point: BallTrackPoint | null;
  /** How many candidates the detector found in the frame on screen. */
  readonly candidates: number | null;
}

const SOURCES: readonly BallSource[] = ['detected', 'flow', 'interpolated', 'predicted'];

function Swatch({ source }: { readonly source: BallSource }) {
  return (
    <span
      className="ball-track__swatch"
      style={{ borderColor: SOURCE_COLOUR[source], borderStyle: source === 'detected' ? 'solid' : 'dashed' }}
      aria-hidden="true"
    />
  );
}

function PointFacts({ point }: { readonly point: BallTrackPoint }) {
  const seen = point.source === 'detected';
  return (
    <dl className="frame-panel__facts" aria-label="The ball in this frame">
      <dt>Ball</dt>
      <dd>
        <Swatch source={point.source} /> {SOURCE_LABEL[point.source]}
        {seen ? '' : point.source === 'interpolated'
          ? ` (${point.frames_since_detection} frame${point.frames_since_detection === 1 ? '' : 's'} from a detection)`
          : ` (${point.frames_since_detection} frame${point.frames_since_detection === 1 ? '' : 's'} since the last detection)`}
      </dd>
      <dt>Position</dt>
      <dd>
        ({point.x.toFixed(1)}, {point.y.toFixed(1)}) px ± {point.uncertainty_px.toFixed(1)} px
      </dd>
      {point.detection ? (
        <>
          <dt>Detection</dt>
          <dd>
            score {point.detection.confidence.toFixed(2)}, {point.detection.width.toFixed(0)}×
            {point.detection.height.toFixed(0)} px
          </dd>
        </>
      ) : null}
      <dt>Reliability</dt>
      <dd>{point.reliability.toFixed(2)}</dd>
    </dl>
  );
}

/**
 * Following the ball through the frames around the incident: start it, see
 * how much of the window the ball was detected in, and, for the frame on
 * screen, whether the ball there was seen or only interpolated or
 * predicted.
 */
export function BallTrackPanel({
  status,
  error,
  canTrack,
  onTrack,
  show,
  onShow,
  showCandidates,
  onShowCandidates,
  frameIndex,
  point,
  candidates,
}: BallTrackPanelProps) {
  const record = status?.record ?? null;
  const result = record?.result ?? null;
  const running = status?.state === 'running';
  let body: ReactNode;
  if (status === null) {
    body = <p className="frame-panel__note">Loading…</p>;
  } else if (running) {
    const p = status.progress;
    body = (
      <div role="status">
        <p className="frame-panel__note">Finding and following the ball: {p ? `${p.done} of ${p.total} frames` : 'starting'}…</p>
        {p && p.total > 0 ? <progress aria-label="Frames searched for the ball" max={p.total} value={p.done} /> : null}
      </div>
    );
  } else if (result === null) {
    body = (
      <p className="frame-panel__note">
        The ball detector finds ball candidates in each frame; the tracker chooses the ball’s path through them, and
        where the ball is not seen for a few frames it bridges the gap, marked as such.
      </p>
    );
  } else {
    const frames = result.last_frame_index - result.first_frame_index + 1;
    const counts = Object.fromEntries(SOURCES.map((s) => [s, result.points.filter((p) => p.source === s).length])) as Record<
      BallSource,
      number
    >;
    body = (
      <>
        <dl className="frame-panel__facts">
          <dt>Frames</dt>
          <dd>
            {frames} ({result.first_frame_index}–{result.last_frame_index})
          </dd>
          <dt>Ball</dt>
          <dd>
            detected in {counts.detected} of {frames} frames; {result.segments.length} segment
            {result.segments.length === 1 ? '' : 's'}
          </dd>
          <dt>Detector</dt>
          <dd>
            {result.detector.name}
            {result.detector.threshold !== null ? `, display threshold ${result.detector.threshold.toFixed(2)}` : ''}
          </dd>
        </dl>
        <ul className="player-track__list" aria-label="Where the ball's positions come from">
          {SOURCES.map((s) => (
            <li key={s}>
              <Swatch source={s} /> {SOURCE_LABEL[s]}: {counts[s]} frame{counts[s] === 1 ? '' : 's'}
            </li>
          ))}
        </ul>
        <p className="frame-panel__note">
          Only a detected position is the ball seen in that frame. The others are estimates: drawn dashed, with a dotted
          circle of two standard deviations, and less reliable the further they are from a detection.
        </p>
        <label className="camera-track__toggle">
          <input type="checkbox" checked={show} onChange={(e) => onShow(e.target.checked)} />
          Draw the ball and its recent path
        </label>
        <label className="camera-track__toggle">
          <input type="checkbox" checked={showCandidates} onChange={(e) => onShowCandidates(e.target.checked)} />
          Draw every candidate the detector found, with its score
        </label>
        {frameIndex === null ? (
          <p className="frame-panel__note">This frame is outside the tracked window.</p>
        ) : point === null ? (
          <p className="frame-panel__note">
            The tracker does not have the ball in this frame
            {candidates ? ` (${candidates} candidate${candidates === 1 ? '' : 's'}, none taken)` : ''}.
          </p>
        ) : (
          <PointFacts point={point} />
        )}
        {result.warnings.length > 0 ? (
          <ul className="frame-panel__warnings">
            {result.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        ) : null}
      </>
    );
  }
  return (
    <section className="frame-panel ball-track" aria-label="Ball tracking">
      <h2>The ball through the frames</h2>
      {body}
      {status?.state === 'failed' && status.error ? (
        <p className="frame-tool__error" role="alert">
          {status.error}
        </p>
      ) : null}
      {error ? (
        <p className="frame-tool__error" role="alert">
          {error}
        </p>
      ) : null}
      {!running ? (
        <div className="player-track__start">
          <button type="button" disabled={!canTrack} onClick={onTrack}>
            {result === null ? 'Track the ball (±4 s)' : 'Track the ball again'}
          </button>
        </div>
      ) : null}
      {!canTrack && !running ? (
        <p className="frame-panel__note">The incident&apos;s video must be open to track the ball.</p>
      ) : null}
    </section>
  );
}
