import { useEffect, useState } from 'react';
import { getOffside, type OffsideInputs } from './offside-api';

export interface OffsideState {
  /** The latest result; `stale` while the next one loads. */
  readonly inputs: OffsideInputs | null;
  readonly stale: boolean;
  readonly error: string | null;
}

interface Loaded {
  readonly inputs: OffsideInputs | null;
  readonly error: string | null;
  readonly version: unknown;
}

/**
 * The offside calculation's inputs, fetched again whenever `version` changes
 * (pass what they are worked out from: the selection and the body record).
 * Nothing is fetched while `enabled` is false.
 */
export function useOffside(incidentId: string, enabled: boolean, version: unknown): OffsideState {
  const [state, setState] = useState<Loaded>({ inputs: null, error: null, version: null });
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    getOffside(incidentId, controller.signal).then(
      (status) => setState({ inputs: status.inputs, error: status.state === 'ready' ? null : status.reason, version }),
      (err: unknown) => {
        // The last result belongs to other inputs: it is not shown as this one's.
        if (!controller.signal.aborted) {
          setState({ inputs: null, error: err instanceof Error ? err.message : String(err), version });
        }
      },
    );
    return () => controller.abort();
  }, [incidentId, enabled, version]);
  return { inputs: state.inputs, error: state.error, stale: enabled && state.version !== version };
}
