import { useCallback, useEffect, useState } from 'react';
import {
  getCameraTrack,
  startCameraTrack,
  type CameraTrackRequest,
  type CameraTrackStatus,
} from './camera-track-api';

const POLL_MS = 700;

export interface CameraTrackState {
  /** The backend's status for the incident; null while loading. */
  readonly status: CameraTrackStatus | null;
  /** A request that failed (not a failed track, which is in `status`). */
  readonly error: string | null;
  readonly start: (body: CameraTrackRequest) => Promise<void>;
  /** Read it again: something else has made it. */
  readonly reload: () => Promise<void>;
}

interface Answer {
  /** The incident this answer is for. */
  readonly incidentId: string | null;
  readonly status: CameraTrackStatus | null;
  readonly error: string | null;
}

/**
 * The camera track of an incident: loaded when the incident changes, and
 * polled while tracking runs in the background.
 */
export function useCameraTrack(incidentId: string | null): CameraTrackState {
  const [answer, setAnswer] = useState<Answer>({ incidentId: null, status: null, error: null });
  // Bumped to poll again after starting a track.
  const [round, setRound] = useState(0);

  useEffect(() => {
    if (incidentId === null) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = () => {
      getCameraTrack(incidentId, controller.signal).then(
        (status) => {
          setAnswer({ incidentId, status, error: null });
          if (status.state === 'running') timer = setTimeout(poll, POLL_MS);
        },
        (err: unknown) => {
          if (controller.signal.aborted) return;
          const error = err instanceof Error ? err.message : String(err);
          setAnswer((a) => ({ incidentId, status: a.incidentId === incidentId ? a.status : null, error }));
        },
      );
    };
    poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [incidentId, round]);

  const reload = useCallback(async () => {
    if (incidentId === null) return;
    const status = await getCameraTrack(incidentId);
    setAnswer({ incidentId, status, error: null });
    if (status.state === 'running') setRound((r) => r + 1);
  }, [incidentId]);

  const start = useCallback(
    async (body: CameraTrackRequest) => {
      if (incidentId === null) return;
      try {
        const status = await startCameraTrack(incidentId, body);
        setAnswer({ incidentId, status, error: null });
        setRound((r) => r + 1);
      } catch (err) {
        const error = err instanceof Error ? err.message : String(err);
        setAnswer((a) => ({ incidentId, status: a.incidentId === incidentId ? a.status : null, error }));
      }
    },
    [incidentId],
  );

  const mine = answer.incidentId === incidentId;
  return { status: mine ? answer.status : null, error: mine ? answer.error : null, start, reload };
}
