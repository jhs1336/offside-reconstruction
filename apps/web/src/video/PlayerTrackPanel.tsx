import { useState, type ReactNode } from 'react';
import { CLASS_LABEL } from '../detection/detection';
import { TeamSummary } from '../teams/TeamSummary';
import { formatPitch, METHOD_LABEL, type GroundPosition, type TrackGroundPositions } from '../ground/ground-api';
import {
  changesTeam,
  REASON_LABEL,
  TEAM_COLOUR,
  teamAtFrame,
  teamLetter,
  type TeamClassification,
  type TeamId,
  type TeamMember,
} from '../teams/teams-api';
import {
  TRACKER_LABEL,
  trackColour,
  type PlayerTrack,
  type PlayerTrackStatus,
  type TrackerName,
  type TrackObservation,
} from './player-tracks-api';
import { TrackCorrectionSection, type TracksCorrection } from './TrackCorrectionSection';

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
  /** The tracks' teams, once found. */
  readonly teams?: TracksTeams | null;
  /** The tracked people's ground positions. */
  readonly ground?: TracksGround | null;
  /** Correcting which track a person is on. */
  readonly correction?: TracksCorrection | null;
}

/** The tracked people's ground positions, and the frame on screen's. */
export interface TracksGround {
  readonly result: TrackGroundPositions | null;
  /** Why there are none (no camera track, no keypoints). */
  readonly reason: string | null;
  readonly busy: boolean;
  readonly error: string | null;
  readonly show: boolean;
  readonly onShow: (show: boolean) => void;
  /** This frame's positions by track ID. */
  readonly here: ReadonlyMap<number, GroundPosition> | null;
}

function GroundSection({ ground }: { readonly ground: TracksGround }) {
  const r = ground.result;
  return (
    <section aria-label="Ground positions of the tracks">
      <h3>Where they stand</h3>
      {ground.error ? (
        <p className="frame-tool__error" role="alert">
          {ground.error}
        </p>
      ) : null}
      {r === null ? (
        <p className="frame-panel__note">
          {ground.busy ? 'Putting the tracked people on the pitch…' : (ground.reason ?? 'No ground positions yet.')}
        </p>
      ) : (
        <>
          <label className="camera-track__toggle">
            <input type="checkbox" checked={ground.show} onChange={(e) => ground.onShow(e.target.checked)} />
            Draw where each person meets the pitch (ring: green both feet, amber one foot, hips, mask or filled
            along the track, red box; dashed: airborne)
          </label>
          <p className="frame-panel__note">
            {r.positions.length} positions over {r.calibrated_frames} of {r.frames} frames.{' '}
            {r.airborne.length === 0
              ? 'Nobody was seen in the air.'
              : `${r.airborne.length} jump${r.airborne.length === 1 ? '' : 's'}: while airborne a person's ground position follows the straight line from take-off to landing, and their feet are placed above it.`}
          </p>
          {r.airborne.length > 0 ? (
            <ul className="player-track__list" aria-label="Jumps">
              {r.airborne.map((a) => (
                <li key={`${a.track_id}-${a.take_off_frame}`}>
                  Track {a.track_id}: frames {a.take_off_frame}–{a.landing_frame} ({a.duration_s.toFixed(2)} s), feet up to{' '}
                  {a.peak_height_m.toFixed(2)} m
                </li>
              ))}
            </ul>
          ) : null}
          {ground.here !== null && ground.here.size > 0 ? (
            <ul className="player-track__list" aria-label="Ground positions in this frame">
              {[...ground.here].map(([id, p]) => (
                <li key={id}>
                  {id}: {formatPitch(p)} <span className="frame-panel__note">({METHOD_LABEL[p.method]}{p.airborne ? ', airborne' : ''})</span>
                </li>
              ))}
            </ul>
          ) : null}
          {r.warnings.map((w) => (
            <p key={w} className="frame-panel__note" role="note">
              {w}
            </p>
          ))}
        </>
      )}
    </section>
  );
}

/** The teams of the tracks, and how to correct them. */
export interface TracksTeams {
  readonly result: TeamClassification;
  readonly busy: boolean;
  readonly error: string | null;
  readonly colourByTeam: boolean;
  readonly onColourByTeam: (on: boolean) => void;
  readonly onSet: (trackId: number, team: TeamId | null) => void;
  readonly onReset: (trackId: number) => void;
}

function teamTitle(member: TeamMember): string | undefined {
  if (member.team === null && member.reason) return REASON_LABEL[member.reason];
  return member.margin !== null ? `margin ${member.margin.toFixed(2)}` : undefined;
}

function TeamPicker({ member, teams }: { readonly member: TeamMember; readonly teams: TracksTeams }) {
  const trackId = Number(member.key);
  const automatic = member.automatic_team === null ? 'none' : `Team ${teamLetter(member.automatic_team)}`;
  const value = member.source === 'corrected' ? (member.team === null ? 'none' : String(member.team)) : 'auto';
  return (
    <select
      className="team-select"
      aria-label={`Team of track ${trackId}`}
      value={value}
      disabled={teams.busy}
      onChange={(e) => {
        const v = e.target.value;
        if (v === 'auto') teams.onReset(trackId);
        else teams.onSet(trackId, v === 'none' ? null : (Number(v) as TeamId));
      }}
    >
      <option value="auto">Automatic ({automatic})</option>
      <option value="0">Team A</option>
      <option value="1">Team B</option>
      <option value="none">Neither</option>
    </select>
  );
}

function TrackLine({ track, member, teams, frameIndex }: {
  readonly track: PlayerTrack;
  readonly member?: TeamMember;
  readonly teams?: TracksTeams | null;
  /** The frame on screen. */
  readonly frameIndex: number | null;
}) {
  const team = member ? (frameIndex === null ? member.team : teamAtFrame(member, frameIndex)) : null;
  return (
    <li>
      <span
        className="player-track__swatch"
        style={{ background: teams?.colourByTeam && member ? (team === null ? '#9aa0a6' : TEAM_COLOUR[team]) : trackColour(track.track_id) }}
      />
      <strong>{track.track_id}</strong> {CLASS_LABEL[track.class_name].toLowerCase()}
      {member ? (
        <span title={teamTitle(member)}>
          {' '}
          · team {teamLetter(team)}
          {member.uncertain ? <span className="team-uncertain">?</span> : null}
          {member.source === 'corrected' ? ' ✎' : ''}
          {changesTeam(member) && member.source !== 'corrected' ? (
            <span
              className="team-uncertain"
              title="The colours change team part-way along this track: most likely the tracker switched between two players. Set its team, or check the frames where it changes."
            >
              {' '}
              (changes team)
            </span>
          ) : null}
        </span>
      ) : null}{' '}
      · frames {track.first_frame_index}–{track.last_frame_index}
      {track.missing_frames ? ` · unseen in ${track.missing_frames}` : ''}
      {member && teams ? <TeamPicker member={member} teams={teams} /> : null}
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
  teams = null,
  ground = null,
  correction = null,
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
    const memberOf = new Map((teams?.result.members ?? []).map((m) => [Number(m.key), m]));
    const here = observations === null ? null : observations.map((o) => byId.get(o.track_id)).filter((t): t is PlayerTrack => t !== undefined);
    body = (
      <>
        <dl className="frame-panel__facts">
          <dt>Tracker</dt>
          <dd>
            {TRACKER_LABEL[result.tracker.name]}
            {result.tracker.refine ? ', broken tracks joined by appearance' : ''}
          </dd>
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
        {teams ? (
          <>
            <label className="camera-track__toggle">
              <input
                type="checkbox"
                checked={teams.colourByTeam}
                onChange={(e) => teams.onColourByTeam(e.target.checked)}
              />
              Colour them by team (close calls dashed)
            </label>
            <TeamSummary result={teams.result} noun="track">
              <p className="frame-panel__note">
                Two kits are fitted on every tracked frame; each person’s team is averaged along their track over a
                second either side. Set a track’s team below; it applies to every frame of the track.
              </p>
            </TeamSummary>
            {teams.error ? (
              <p className="frame-tool__error" role="alert">
                {teams.error}
              </p>
            ) : null}
          </>
        ) : null}
        {ground ? <GroundSection ground={ground} /> : null}
        {correction && here !== null ? (
          <TrackCorrectionSection
            correction={correction}
            tracks={result.tracks}
            here={new Set(here.map((t) => t.track_id))}
          />
        ) : null}
        {here === null ? (
          <p className="frame-panel__note">This frame is outside the tracked window.</p>
        ) : (
          <>
            <p className="frame-panel__note">{here.length} tracked in this frame:</p>
            <ul className="player-track__list" aria-label="Tracks in this frame">
              {here.map((t) => (
                <TrackLine
                  key={t.track_id}
                  track={t}
                  member={memberOf.get(t.track_id)}
                  teams={teams}
                  frameIndex={observations?.[0]?.frame_index ?? null}
                />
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
