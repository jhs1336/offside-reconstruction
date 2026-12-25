import { useCallback, useEffect, useState } from 'react';
import {
  correctTrack,
  getPlayerTracks,
  startPlayerTracks,
  undoAllCorrections,
  undoLastCorrection,
  type PlayerTrackRecord,
  type PlayerTrackRequest,
  type PlayerTrackStatus,
  type TrackCorrectionRequest,
} from './player-tracks-api';

const POLL_MS = 700;

export interface PlayerTracksState {
  /** The backend's status for the incident; null while loading. */
  readonly status: PlayerTrackStatus | null;
  /** A request that failed (not a failed track, which is in `status`). */
  readonly error: string | null;
  readonly start: (body: PlayerTrackRequest) => Promise<void>;
  /** Read it again: something else has made it. */
  readonly reload: () => Promise<void>;
  /** Put a detection on a track by hand; resolves true once saved. */
  readonly correct: (body: TrackCorrectionRequest) => Promise<boolean>;
  readonly undoLast: () => Promise<void>;
  readonly undoAll: () => Promise<void>;
  /** A correction or undo is being saved. */
  readonly correcting: boolean;
  /** Why the last correction or undo failed. */
  readonly correctionError: string | null;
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

  const reload = useCallback(async () => {
    if (incidentId === null) return;
    const status = await getPlayerTracks(incidentId);
    setAnswer({ incidentId, status, error: null });
    if (status.state === 'running') setRound((r) => r + 1);
  }, [incidentId]);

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

  const [correcting, setCorrecting] = useState(false);
  const [correctionError, setCorrectionError] = useState<{ incidentId: string; message: string } | null>(null);
  const save = useCallback(
    async (request: (id: string) => Promise<PlayerTrackRecord>): Promise<boolean> => {
      if (incidentId === null) return false;
      setCorrecting(true);
      setCorrectionError(null);
      try {
        const record = await request(incidentId);
        setAnswer({ incidentId, status: { state: 'done', progress: null, error: null, record }, error: null });
        return true;
      } catch (err) {
        setCorrectionError({ incidentId, message: err instanceof Error ? err.message : String(err) });
        return false;
      } finally {
        setCorrecting(false);
      }
    },
    [incidentId],
  );
  const correct = useCallback((body: TrackCorrectionRequest) => save((id) => correctTrack(id, body)), [save]);
  const undoLast = useCallback(async () => void (await save(undoLastCorrection)), [save]);
  const undoAll = useCallback(async () => void (await save(undoAllCorrections)), [save]);

  const mine = answer.incidentId === incidentId;
  return {
    status: mine ? answer.status : null,
    error: mine ? answer.error : null,
    start,
    reload,
    correct,
    undoLast,
    undoAll,
    correcting,
    correctionError: correctionError?.incidentId === incidentId ? correctionError.message : null,
  };
}
