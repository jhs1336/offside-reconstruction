import { useCallback, useEffect, useState } from 'react';
import { getBallTrack, startBallTrack, type BallTrackRequest, type BallTrackStatus } from './ball-track-api';

const POLL_MS = 700;

export interface BallTrackState {
  /** The backend's status for the incident; null while loading. */
  readonly status: BallTrackStatus | null;
  /** A request that failed (not a failed track, which is in `status`). */
  readonly error: string | null;
  readonly start: (body: BallTrackRequest) => Promise<void>;
  /** Read it again: something else has made it. */
  readonly reload: () => Promise<void>;
}

interface Answer {
  readonly incidentId: string | null;
  readonly status: BallTrackStatus | null;
  readonly error: string | null;
}

/**
 * The ball track of an incident: loaded when the incident changes, and
 * polled while tracking runs in the background.
 */
export function useBallTrack(incidentId: string | null): BallTrackState {
  const [answer, setAnswer] = useState<Answer>({ incidentId: null, status: null, error: null });
  const [round, setRound] = useState(0);

  useEffect(() => {
    if (incidentId === null) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = () => {
      getBallTrack(incidentId, controller.signal).then(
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
    const status = await getBallTrack(incidentId);
    setAnswer({ incidentId, status, error: null });
    if (status.state === 'running') setRound((r) => r + 1);
  }, [incidentId]);

  const start = useCallback(
    async (body: BallTrackRequest) => {
      if (incidentId === null) return;
      try {
        const status = await startBallTrack(incidentId, body);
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
