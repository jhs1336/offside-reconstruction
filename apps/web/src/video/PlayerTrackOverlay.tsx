import { trackColour, type TrackObservation } from './player-tracks-api';

interface PlayerTrackOverlayProps {
  /** The tracked people in the frame on screen. */
  readonly observations: readonly TrackObservation[];
  readonly width: number;
  readonly height: number;
  /** The track to pick out, e.g. the one chosen in the panel. */
  readonly selected?: number | null;
}

/**
 * Each tracked person's box in the frame on screen, coloured by track and
 * labelled with the track ID, so one person keeps one colour and number
 * from frame to frame.
 */
export function PlayerTrackOverlay({ observations, width, height, selected = null }: PlayerTrackOverlayProps) {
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
        const colour = trackColour(o.track_id);
        const picked = selected === o.track_id;
        return (
          <g key={o.track_id} data-testid="player-track-box" data-track={o.track_id}>
            <rect
              x={b.x_min}
              y={b.y_min}
              width={b.x_max - b.x_min}
              height={b.y_max - b.y_min}
              fill="none"
              stroke={picked ? '#ffffff' : colour}
              strokeWidth={(picked ? 3 : 1.5) * unit}
            />
            <text
              x={b.x_min}
              y={b.y_min - 3 * unit}
              fill={colour}
              fontSize={12 * unit}
              className="player-track-overlay__label"
            >
              {o.track_id}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
