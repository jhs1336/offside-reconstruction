import { useCallback, useEffect, useState } from 'react';
import {
  estimateFrameLandmarks,
  getFrameLandmarks,
  getPoseModels,
  type FrameLandmarkStatus,
  type PoseModelEntry,
} from './pose-api';

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

export interface FrameLandmarksState {
  readonly status: FrameLandmarkStatus | null;
  readonly models: readonly PoseModelEntry[];
  readonly busy: boolean;
  readonly error: string | null;
  /** Estimate (again) with `model` (the default when omitted) and save. */
  readonly run: (model?: string) => Promise<void>;
}

/**
 * The incident frame's body landmarks. The saved result is loaded (and
 * reloaded whenever `version`, the detections' identity, changes);
 * estimating runs a pose model, so it waits for the user to ask.
 */
export function useFrameLandmarks(incidentId: string, version: string | null): FrameLandmarksState {
  const [status, setStatus] = useState<FrameLandmarkStatus | null>(null);
  const [models, setModels] = useState<readonly PoseModelEntry[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    getPoseModels(controller.signal).then(setModels, () => {
      // The list is only for choosing; the default model works without it.
    });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    getFrameLandmarks(incidentId, controller.signal).then(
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

  const run = useCallback(
    async (model?: string) => {
      setBusy(true);
      setError(null);
      try {
        const record = await estimateFrameLandmarks(incidentId, model);
        setStatus({ state: 'current', record });
      } catch (err) {
        setError(message(err));
      } finally {
        setBusy(false);
      }
    },
    [incidentId],
  );

  return { status, models, busy, error, run };
}
