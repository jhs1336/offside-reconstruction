import { useCallback, useEffect, useState } from 'react';
import { estimateFrameGround } from '../ground/ground-api';
import { classifyFrameTeams, getFrameTeams, resetMemberTeam, setMemberTeam, type TeamId } from '../teams/teams-api';
import { getSelection, type SelectionStatus } from './selection-api';

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

export interface SelectionState {
  readonly status: SelectionStatus | null;
  /** Loading, or saving a change. */
  readonly busy: boolean;
  readonly error: string | null;
  readonly reload: () => Promise<void>;
  /** Send a change; the response is the new selection. */
  readonly change: (request: () => Promise<SelectionStatus>) => Promise<boolean>;
  /** A detected person's team (through the teams routes, which the selection follows). */
  readonly setTeam: (key: string, team: TeamId | null) => Promise<void>;
  readonly resetTeam: (key: string) => Promise<void>;
  /** Find the people's feet (the pose network), then reload. False: it did not work. */
  readonly findGround: () => Promise<boolean>;
}

/** The selection, after classifying the frame's teams when they are missing or of older detections. */
async function fetchSelection(incidentId: string, signal?: AbortSignal): Promise<SelectionStatus> {
  const teams = await getFrameTeams(incidentId, signal).catch(() => null);
  if (teams !== null && teams.state !== 'current') await classifyFrameTeams(incidentId).catch(() => null);
  return getSelection(incidentId, signal);
}

/**
 * The offside selection of one incident. The incident frame's teams are
 * classified first when they are missing or of older detections (as the
 * detection view does), so the suggestion has teams to work with.
 */
export function useSelection(incidentId: string): SelectionState {
  const [status, setStatus] = useState<SelectionStatus | null>(null);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchSelection(incidentId, controller.signal).then(
      (next) => {
        setStatus(next);
        setError(null);
        setBusy(false);
      },
      (err: unknown) => {
        if (controller.signal.aborted) return;
        setError(message(err));
        setBusy(false);
      },
    );
    return () => controller.abort();
  }, [incidentId]);

  const run = useCallback(async (work: () => Promise<void>): Promise<boolean> => {
    setBusy(true);
    setError(null);
    try {
      await work();
      return true;
    } catch (err) {
      setError(message(err));
      return false;
    } finally {
      setBusy(false);
    }
  }, []);

  const reload = useCallback(
    () => run(async () => setStatus(await fetchSelection(incidentId))).then(() => undefined),
    [incidentId, run],
  );
  const change = useCallback(
    (request: () => Promise<SelectionStatus>) => run(async () => setStatus(await request())),
    [run],
  );
  const setTeam = useCallback(
    (key: string, team: TeamId | null) =>
      run(async () => {
        await setMemberTeam(incidentId, key, team);
        setStatus(await getSelection(incidentId));
      }).then(() => undefined),
    [incidentId, run],
  );
  const resetTeam = useCallback(
    (key: string) =>
      run(async () => {
        await resetMemberTeam(incidentId, key);
        setStatus(await getSelection(incidentId));
      }).then(() => undefined),
    [incidentId, run],
  );
  const findGround = useCallback(
    () =>
      run(async () => {
        await estimateFrameGround(incidentId);
        setStatus(await getSelection(incidentId));
      }),
    [incidentId, run],
  );

  return { status, busy, error, reload, change, setTeam, resetTeam, findGround };
}
