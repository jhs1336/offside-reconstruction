import { TEAM_COLOUR, NO_TEAM_COLOUR, teamAtFrame, teamLetter, type TeamMember } from '../teams/teams-api';
import { trackColour, type TrackObservation } from './player-tracks-api';

interface PlayerTrackOverlayProps {
  /** The tracked people in the frame on screen. */
  readonly observations: readonly TrackObservation[];
  readonly width: number;
  readonly height: number;
  /** The track to pick out, e.g. the one chosen in the panel. */
  readonly selected?: number | null;
  /** Each track's team; when given, boxes are coloured by team, not by track. */
  readonly teamOf?: (trackId: number) => TeamMember | undefined;
}

/**
 * Each tracked person's box in the frame on screen, coloured by track and
 * labelled with the track ID, so one person keeps one colour and number
 * from frame to frame; or, with `teamOf`, coloured by team and labelled
 * with the team too (dashed: a close call).
 */
export function PlayerTrackOverlay({ observations, width, height, selected = null, teamOf }: PlayerTrackOverlayProps) {
  const unit = Math.max(width, height) / 1280;
  return (
    <svg
      className="player-track-overlay"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      data-testid="player-track-overlay"
    >
      {observations.map((o) => {
        const b = o.detection.box;
        const member = teamOf?.(o.track_id);
        const team = member ? teamAtFrame(member, o.frame_index) : null;
        const colour = teamOf === undefined ? trackColour(o.track_id) : team === null ? NO_TEAM_COLOUR : TEAM_COLOUR[team];
        const picked = selected === o.track_id;
        const label = teamOf === undefined ? `${o.track_id}` : `${o.track_id} ${teamLetter(team)}${member?.uncertain ? '?' : ''}`;
        return (
          <g key={o.track_id} data-testid="player-track-box" data-track={o.track_id} data-team={team ?? undefined}>
            <rect
              x={b.x_min}
              y={b.y_min}
              width={b.x_max - b.x_min}
              height={b.y_max - b.y_min}
              fill="none"
              stroke={picked ? '#ffffff' : colour}
              strokeWidth={(picked ? 3 : 1.5) * unit}
              strokeDasharray={member?.uncertain && !picked ? `${5 * unit} ${3 * unit}` : undefined}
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
