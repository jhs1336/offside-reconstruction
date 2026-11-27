import { useState, type ReactNode } from 'react';
import { CLASS_LABEL } from '../detection/detection';
import {
  TRACKER_LABEL,
  trackColour,
  type PlayerTrack,
  type PlayerTrackStatus,
  type TrackerName,
  type TrackObservation,
} from './player-tracks-api';

interface PlayerTrackPanelProps {
  readonly status: PlayerTrackStatus | null;
  readonly error: string | null;
  /** False until the incident's video is open and probed. */
  readonly canTrack: boolean;
  readonly onTrack: (tracker: TrackerName) => void;
  readonly showTracks: boolean;
  readonly onShowTracks: (show: boolean) => void;
  /** The tracked people in the frame on screen; null outside the tracked window. */
  readonly observations: readonly TrackObservation[] | null;
}

function TrackLine({ track }: { readonly track: PlayerTrack }) {
  return (
    <li>
      <span className="player-track__swatch" style={{ background: trackColour(track.track_id) }} />
      <strong>{track.track_id}</strong> {CLASS_LABEL[track.class_name].toLowerCase()} · frames{' '}
      {track.first_frame_index}–{track.last_frame_index}
      {track.missing_frames ? ` · unseen in ${track.missing_frames}` : ''}
    </li>
  );
}

/**
 * Detect and track every person through the frames around the incident,
 * and which tracks are in the frame on screen.
 */
export function PlayerTrackPanel({
  status,
  error,
  canTrack,
  onTrack,
  showTracks,
  onShowTracks,
  observations,
}: PlayerTrackPanelProps) {
  const [tracker, setTracker] = useState<TrackerName>('botsort');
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
        <p className="frame-panel__note">
          Detecting and tracking: {p ? `${p.done} of ${p.total} frames` : 'starting'}…
        </p>
        {p && p.total > 0 ? <progress aria-label="Frames tracked" max={p.total} value={p.done} /> : null}
      </div>
    );
  } else if (result === null) {
    body = (
      <p className="frame-panel__note">
        Detection finds the people in one frame. Tracking follows each of them through the frames
        around the incident and gives each person one ID for as long as they can be followed.
      </p>
    );
  } else {
    const byId = new Map(result.tracks.map((t) => [t.track_id, t]));
    const here = observations === null ? null : observations.map((o) => byId.get(o.track_id)).filter((t): t is PlayerTrack => t !== undefined);
    body = (
      <>
        <dl className="frame-panel__facts">
          <dt>Tracker</dt>
          <dd>{TRACKER_LABEL[result.tracker.name]}</dd>
          <dt>Frames</dt>
          <dd>
            {result.frames.length} ({result.frames[0]?.frame_index}–{result.frames.at(-1)?.frame_index})
          </dd>
          <dt>Tracks</dt>
          <dd>
            {result.tracks.length} people, {result.observations.length} observations
          </dd>
          {record?.cuts?.length ? (
            <>
              <dt>Cuts</dt>
              <dd>new IDs from frame {record.cuts.join(', ')}</dd>
            </>
          ) : null}
        </dl>
        <label className="camera-track__toggle">
          <input type="checkbox" checked={showTracks} onChange={(e) => onShowTracks(e.target.checked)} />
          Draw each tracked person with their ID
        </label>
        {here === null ? (
          <p className="frame-panel__note">This frame is outside the tracked window.</p>
        ) : (
          <>
            <p className="frame-panel__note">{here.length} tracked in this frame:</p>
            <ul className="player-track__list" aria-label="Tracks in this frame">
              {here.map((t) => (
                <TrackLine key={t.track_id} track={t} />
              ))}
            </ul>
          </>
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
    <section className="frame-panel player-track" aria-label="Player tracking">
      <h2>People through the frames</h2>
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
          <label>
            Tracker{' '}
            <select value={tracker} onChange={(e) => setTracker(e.target.value as TrackerName)}>
              {(Object.keys(TRACKER_LABEL) as TrackerName[]).map((name) => (
                <option key={name} value={name}>
                  {TRACKER_LABEL[name]}
                </option>
              ))}
            </select>
          </label>
          <button type="button" disabled={!canTrack} onClick={() => onTrack(tracker)}>
            {result === null ? 'Track the people (±4 s)' : 'Track again'}
          </button>
        </div>
      ) : null}
      {!canTrack && !running ? (
        <p className="frame-panel__note">The incident&apos;s video must be open to track the people.</p>
      ) : null}
    </section>
  );
}
