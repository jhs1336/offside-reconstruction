import { useEffect, useState } from 'react';
import { getOffside, type OffsideInputs, type OffsideResult, type OffsideStatus } from './offside-api';

export interface OffsideState {
  /** The whole answer: the corrections in it and the system's own estimate as well. */
  readonly status: OffsideStatus | null;
  /** The latest result; `stale` while the next one loads. */
  readonly inputs: OffsideInputs | null;
  readonly result: OffsideResult | null;
  readonly stale: boolean;
  readonly error: string | null;
}

interface Loaded {
  readonly status: OffsideStatus | null;
  readonly error: string | null;
  readonly version: unknown;
}

/** An answer that is already there (the final scene's), as a state. */
export function offsideState(status: OffsideStatus | null, stale = false): OffsideState {
  return {
    status,
    inputs: status?.inputs ?? null,
    result: status?.result ?? null,
    error: status === null || status.state === 'ready' ? null : status.reason,
    stale,
  };
}

/**
 * The offside calculation, fetched again whenever `version` changes
 * (pass what they are worked out from: the selection and the body record).
 * Nothing is fetched while `enabled` is false.
 */
export function useOffside(incidentId: string, enabled: boolean, version: unknown): OffsideState {
  const [state, setState] = useState<Loaded>({ status: null, error: null, version: null });
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    getOffside(incidentId, controller.signal).then(
      (status) => setState({ status, error: status.state === 'ready' ? null : status.reason, version }),
      (err: unknown) => {
        // The last result belongs to other inputs: it is not shown as this one's.
        if (!controller.signal.aborted) {
          setState({ status: null, error: err instanceof Error ? err.message : String(err), version });
        }
      },
    );
    return () => controller.abort();
  }, [incidentId, enabled, version]);
  return { ...offsideState(state.status, enabled && state.version !== version), error: state.error };
}
