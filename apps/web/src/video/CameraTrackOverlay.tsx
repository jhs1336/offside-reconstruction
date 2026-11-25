import { useEffect, useState } from 'react';
import { pathData } from '../calibration/calibration';
import { getTrackedFrame, type TrackedFrameView } from './camera-track-api';

interface CameraTrackOverlayProps {
  readonly incidentId: string;
  /** Identifies the track, so a new track is fetched afresh. */
  readonly trackKey: string;
  readonly pts: number;
  readonly width: number;
  readonly height: number;
}

/** Frames already drawn, by incident, track and PTS (oldest dropped first). */
const views = new Map<string, TrackedFrameView>();
const MAX_VIEWS = 800;

function remember(key: string, view: TrackedFrameView): void {
  views.set(key, view);
  if (views.size > MAX_VIEWS) {
    const oldest = views.keys().next().value;
    if (oldest !== undefined) views.delete(oldest);
  }
}

/**
 * The pitch drawn through one tracked frame's camera (fetched per frame,
 * remembered), coloured by how the frame's camera was found.
 */
export function CameraTrackOverlay({ incidentId, trackKey, pts, width, height }: CameraTrackOverlayProps) {
  const key = `${incidentId}:${trackKey}:${pts}`;
  const [answer, setAnswer] = useState<{ key: string; view: TrackedFrameView } | null>(null);
  const known = views.get(key);

  useEffect(() => {
    if (views.has(key)) return;
    const controller = new AbortController();
    getTrackedFrame(incidentId, pts, controller.signal).then(
      (view) => {
        remember(key, view);
        setAnswer({ key, view });
      },
      () => undefined,
    );
    return () => controller.abort();
  }, [incidentId, pts, key]);

  const view = known ?? (answer?.key === key ? answer.view : null);
  if (view === null) return null;
  const unit = Math.max(width, height) / 1280;
  const tone = `camera-track-overlay__line camera-track-overlay__line--${view.frame.source}`;
  return (
    <svg
      className="camera-track-overlay"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      data-testid="camera-track-overlay"
    >
      {view.markings.map((m) =>
        m.polylines.map((line, i) => (
          <path key={`${m.marking_id}-${i}`} className={tone} strokeWidth={1.5 * unit} d={pathData(line)} />
        )),
      )}
      {view.goal_frames.map((m) =>
        m.polylines.map((line, i) => (
          <path
            key={`${m.marking_id}-${i}`}
            className="camera-track-overlay__goal"
            strokeWidth={1.5 * unit}
            d={pathData(line)}
          />
        )),
      )}
    </svg>
  );
}
