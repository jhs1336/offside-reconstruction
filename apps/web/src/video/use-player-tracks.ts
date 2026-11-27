import { useCallback, useEffect, useState } from 'react';
import {
  getPlayerTracks,
  startPlayerTracks,
  type PlayerTrackRequest,
  type PlayerTrackStatus,
} from './player-tracks-api';

const POLL_MS = 700;

export interface PlayerTracksState {
  /** The backend's status for the incident; null while loading. */
  readonly status: PlayerTrackStatus | null;
  /** A request that failed (not a failed track, which is in `status`). */
  readonly error: string | null;
  readonly start: (body: PlayerTrackRequest) => Promise<void>;
}

interface Answer {
  /** The incident this answer is for. */
  readonly incidentId: string | null;
  readonly status: PlayerTrackStatus | null;
  readonly error: string | null;
}

/**
 * The player tracks of an incident: loaded when the incident changes, and
 * polled while tracking runs in the background.
 */
export function usePlayerTracks(incidentId: string | null): PlayerTracksState {
  const [answer, setAnswer] = useState<Answer>({ incidentId: null, status: null, error: null });
  // Bumped to poll again after starting tracking.
  const [round, setRound] = useState(0);

  useEffect(() => {
    if (incidentId === null) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = () => {
      getPlayerTracks(incidentId, controller.signal).then(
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

  const start = useCallback(
    async (body: PlayerTrackRequest) => {
      if (incidentId === null) return;
      try {
        const status = await startPlayerTracks(incidentId, body);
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
  return { status: mine ? answer.status : null, error: mine ? answer.error : null, start };
}
