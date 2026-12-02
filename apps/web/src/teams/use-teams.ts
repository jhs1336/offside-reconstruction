import { useCallback, useEffect, useState } from 'react';
import type { DetectionRecord } from '../detection/detection-api';
import { ApiError } from '../video/api';
import {
  classifyFrameTeams,
  getFrameTeams,
  getTrackTeams,
  resetMemberTeam,
  resetTrackTeam,
  setMemberTeam,
  setTrackTeam,
  type FrameTeamRecord,
  type TeamId,
  type TrackTeamRecord,
} from './teams-api';

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

export interface TeamsState<R> {
  readonly record: R | null;
  /** Classifying or saving a correction. */
  readonly busy: boolean;
  readonly error: string | null;
  /** Put a person in a team by hand (`null`: neither). */
  readonly setTeam: (key: string, team: TeamId | null) => Promise<void>;
  /** Back to the automatic team. */
  readonly resetTeam: (key: string) => Promise<void>;
}

/**
 * The teams of the incident frame's detections. Whenever the detections
 * change (detected again, or a role corrected) and the saved teams are not
 * of them, the teams are classified again; the backend carries the user's
 * team corrections over.
 */
export function useFrameTeams(incidentId: string, detections: DetectionRecord | null): TeamsState<FrameTeamRecord> {
  const [answer, setAnswer] = useState<{ version: string | null; record: FrameTeamRecord | null }>({
    version: null,
    record: null,
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const version = detections === null ? null : `${detections.created_at}|${detections.corrected_at ?? ''}`;

  useEffect(() => {
    if (version === null) return;
    let cancelled = false;
    const run = async () => {
      try {
        const status = await getFrameTeams(incidentId);
        if (cancelled) return;
        if (status.state === 'current' && status.record !== null) {
          setAnswer({ version, record: status.record });
          return;
        }
        setBusy(true);
        const record = await classifyFrameTeams(incidentId);
        if (!cancelled) {
          setAnswer({ version, record });
          setError(null);
        }
      } catch (err) {
        if (!cancelled) setError(message(err));
      } finally {
        if (!cancelled) setBusy(false);
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, [incidentId, version]);

  const save = useCallback(
    async (request: () => Promise<FrameTeamRecord>) => {
      setBusy(true);
      setError(null);
      try {
        const record = await request();
        setAnswer((a) => ({ ...a, record }));
      } catch (err) {
        setError(message(err));
      } finally {
        setBusy(false);
      }
    },
    [],
  );
  const setTeam = useCallback(
    (key: string, team: TeamId | null) => save(() => setMemberTeam(incidentId, key, team)),
    [incidentId, save],
  );
  const resetTeam = useCallback((key: string) => save(() => resetMemberTeam(incidentId, key)), [incidentId, save]);

  // Teams of other detections are not shown, even for a moment.
  const record = answer.version === version ? answer.record : null;
  return { record, busy, error, setTeam, resetTeam };
}

/**
 * The teams of an incident's tracks, made by the tracking job
 * (`tracksCreatedAt`: the run shown). They are loaded again whenever
 * `version` changes, e.g. after the tracks are corrected by hand.
 */
export function useTrackTeams(
  incidentId: string | null,
  tracksCreatedAt: string | null,
  version: string | null = tracksCreatedAt,
): TeamsState<TrackTeamRecord> {
  const [record, setRecord] = useState<TrackTeamRecord | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (incidentId === null || tracksCreatedAt === null) return;
    const controller = new AbortController();
    getTrackTeams(incidentId, controller.signal).then(
      (r) => {
        setRecord(r);
        setError(null);
      },
      (err: unknown) => {
        if (controller.signal.aborted) return;
        setRecord(null);
        if (!(err instanceof ApiError && err.status === 404)) setError(message(err));
      },
    );
    return () => controller.abort();
  }, [incidentId, tracksCreatedAt, version]);

  const save = useCallback(async (request: () => Promise<TrackTeamRecord>) => {
    setBusy(true);
    setError(null);
    try {
      setRecord(await request());
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  }, []);
  const setTeam = useCallback(
    async (key: string, team: TeamId | null) => {
      if (incidentId !== null) await save(() => setTrackTeam(incidentId, Number(key), team));
    },
    [incidentId, save],
  );
  const resetTeam = useCallback(
    async (key: string) => {
      if (incidentId !== null) await save(() => resetTrackTeam(incidentId, Number(key)));
    },
    [incidentId, save],
  );

  const current =
    record !== null && incidentId !== null && record.incident_id === incidentId && record.tracks_created_at === tracksCreatedAt
      ? record
      : null;
  return { record: current, busy, error, setTeam, resetTeam };
}
