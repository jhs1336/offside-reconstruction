import { useCallback, useEffect, useState } from 'react';
import {
  estimateFrameGround,
  estimateTrackGround,
  getFrameGround,
  getTrackGround,
  type FrameGroundRecord,
  type FrameGroundStatus,
  type TrackGroundRecord,
} from './ground-api';

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

export interface FrameGroundState {
  readonly status: FrameGroundStatus | null;
  readonly busy: boolean;
  readonly error: string | null;
  /** Estimate (again) and save. */
  readonly run: () => Promise<void>;
}

/**
 * The incident frame's ground positions. The saved result is loaded (and
 * reloaded whenever `version`, the detections' identity, changes); estimating
 * runs the pose network, so it waits for the user to ask.
 */
export function useFrameGround(incidentId: string, version: string | null): FrameGroundState {
  const [status, setStatus] = useState<FrameGroundStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    getFrameGround(incidentId, controller.signal).then(
      (s) => {
        setStatus(s);
        setError(null);
      },
      (err: unknown) => {
        if (!controller.signal.aborted) setError(message(err));
      },
    );
    return () => controller.abort();
  }, [incidentId, version]);

  const run = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      const record: FrameGroundRecord = await estimateFrameGround(incidentId);
      setStatus({ state: 'current', record });
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  }, [incidentId]);

  return { status, busy, error, run };
}

export interface TrackGroundState {
  readonly record: TrackGroundRecord | null;
  /** Why there are none, when something is missing. */
  readonly reason: string | null;
  readonly busy: boolean;
  readonly error: string | null;
}

/**
 * The tracked people's ground positions. They are cheap to compute from the
 * saved keypoints and camera track, so when there are none yet, or they are
 * of older tracks or an older camera track, they are computed at once.
 * `key` changes whenever the tracks or the camera track do.
 */
export function useTrackGround(incidentId: string | null, key: string | null): TrackGroundState {
  const [record, setRecord] = useState<TrackGroundRecord | null>(null);
  const [reason, setReason] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (incidentId === null || key === null) return;
    let cancelled = false;
    const run = async () => {
      try {
        const status = await getTrackGround(incidentId);
        if (cancelled) return;
        if (status.state === 'unavailable') {
          setRecord(null);
          setReason(status.reason);
          return;
        }
        if (status.state === 'current' && status.record !== null) {
          setRecord(status.record);
          setReason(null);
          return;
        }
        setBusy(true);
        const fresh = await estimateTrackGround(incidentId);
        if (!cancelled) {
          setRecord(fresh);
          setReason(null);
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
  }, [incidentId, key]);

  const current = record !== null && incidentId !== null && record.incident_id === incidentId ? record : null;
  return { record: current, reason, busy, error };
}
