import { TEAM_COLOUR, NO_TEAM_COLOUR, teamAtFrame, teamLetter, type TeamMember } from '../teams/teams-api';
import { trackColour, type FrameDetection, type TrackObservation } from './player-tracks-api';

/** Untracked people's boxes: grey, dashed. */
const UNTRACKED_COLOUR = '#cbd5e1';

interface PlayerTrackOverlayProps {
  /** The tracked people in the frame on screen. */
  readonly observations: readonly TrackObservation[];
  /** The people on no track in that frame, drawn when given (while correcting). */
  readonly untracked?: readonly FrameDetection[];
  readonly width: number;
  readonly height: number;
  /** The track to pick out, e.g. the one chosen in the panel. */
  readonly selected?: number | null;
  /** The detection picked for correcting, drawn thick and white. */
  readonly picked?: string | null;
  /** Each track's team; when given, boxes are coloured by team, not by track. */
  readonly teamOf?: (trackId: number) => TeamMember | undefined;
}

/**
 * Each tracked person's box in the frame on screen, coloured by track and
 * labelled with the track ID, so one person keeps one colour and number
 * from frame to frame; or, with `teamOf`, coloured by team and labelled
 * with the team too (dashed: a close call). With `untracked`, the people
 * on no track are drawn too, grey and dashed.
 */
export function PlayerTrackOverlay({
  observations,
  untracked,
  width,
  height,
  selected = null,
  picked = null,
  teamOf,
}: PlayerTrackOverlayProps) {
  const unit = Math.max(width, height) / 1280;
  return (
    <svg
      className="player-track-overlay"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      data-testid="player-track-overlay"
    >
      {(untracked ?? []).map((u) => {
        const b = u.detection.box;
        const isPicked = picked === u.detection.id;
        return (
          <g key={`u-${u.detection.id}`} data-testid="untracked-box" data-detection={u.detection.id}>
            <rect
              x={b.x_min}
              y={b.y_min}
              width={b.x_max - b.x_min}
              height={b.y_max - b.y_min}
              fill="none"
              stroke={isPicked ? '#ffffff' : UNTRACKED_COLOUR}
              strokeWidth={(isPicked ? 3 : 1.5) * unit}
              strokeDasharray={isPicked ? undefined : `${3 * unit} ${3 * unit}`}
            />
            <text x={b.x_min} y={b.y_min - 3 * unit} fill={UNTRACKED_COLOUR} fontSize={12 * unit} className="player-track-overlay__label">
              no track
            </text>
          </g>
        );
      })}
      {observations.map((o) => {
        const b = o.detection.box;
        const member = teamOf?.(o.track_id);
        const team = member ? teamAtFrame(member, o.frame_index) : null;
        const colour = teamOf === undefined ? trackColour(o.track_id) : team === null ? NO_TEAM_COLOUR : TEAM_COLOUR[team];
        const isPicked = selected === o.track_id || picked === o.detection.id;
        const label = teamOf === undefined ? `${o.track_id}` : `${o.track_id} ${teamLetter(team)}${member?.uncertain ? '?' : ''}`;
        return (
          <g key={o.track_id} data-testid="player-track-box" data-track={o.track_id} data-team={team ?? undefined}>
            <rect
              x={b.x_min}
              y={b.y_min}
              width={b.x_max - b.x_min}
              height={b.y_max - b.y_min}
              fill="none"
              stroke={isPicked ? '#ffffff' : colour}
              strokeWidth={(isPicked ? 3 : 1.5) * unit}
              strokeDasharray={member?.uncertain && !isPicked ? `${5 * unit} ${3 * unit}` : undefined}
            />
            <text
              x={b.x_min}
              y={b.y_min - 3 * unit}
              fill={colour}
              fontSize={12 * unit}
              className="player-track-overlay__label"
            >
              {label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
