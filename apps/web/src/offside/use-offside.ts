import { useEffect, useState } from 'react';
import { getOffside, type OffsideInputs, type OffsideResult } from './offside-api';

export interface OffsideState {
  /** The latest result; `stale` while the next one loads. */
  readonly inputs: OffsideInputs | null;
  readonly result: OffsideResult | null;
  readonly stale: boolean;
  readonly error: string | null;
}

interface Loaded {
  readonly inputs: OffsideInputs | null;
  readonly result: OffsideResult | null;
  readonly error: string | null;
  readonly version: unknown;
}

/**
 * The offside calculation, fetched again whenever `version` changes
 * (pass what they are worked out from: the selection and the body record).
 * Nothing is fetched while `enabled` is false.
 */
export function useOffside(incidentId: string, enabled: boolean, version: unknown): OffsideState {
  const [state, setState] = useState<Loaded>({ inputs: null, result: null, error: null, version: null });
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    getOffside(incidentId, controller.signal).then(
      (status) =>
        setState({
          inputs: status.inputs,
          result: status.result,
          error: status.state === 'ready' ? null : status.reason,
          version,
        }),
      (err: unknown) => {
        // The last result belongs to other inputs: it is not shown as this one's.
        if (!controller.signal.aborted) {
          setState({ inputs: null, result: null, error: err instanceof Error ? err.message : String(err), version });
        }
      },
    );
    return () => controller.abort();
  }, [incidentId, enabled, version]);
  return {
    inputs: state.inputs,
    result: state.result,
    error: state.error,
    stale: enabled && state.version !== version,
  };
}
