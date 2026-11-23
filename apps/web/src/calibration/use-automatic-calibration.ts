import { useEffect, useState } from 'react';
import {
  solveAutomatic,
  type AutomaticCalibration,
  type CalibrationPointInput,
} from './calibration-api';
import { DEBOUNCE_MS } from './use-calibration-fit';

export interface AutomaticCalibrationState {
  readonly result: AutomaticCalibration | null;
  readonly error: string | null;
  /** True while a calibration for the current corrections is outstanding. */
  readonly pending: boolean;
}

interface Answer {
  readonly result: AutomaticCalibration | null;
  readonly error: string | null;
  /** The corrections this answer is for; compared by identity. */
  readonly points: readonly CalibrationPointInput[] | null;
  readonly swapEnds: boolean;
}

/**
 * Calibrate the incident's frame automatically, and again through the
 * corrections whenever they change. As with the manual fit, only the newest
 * answer is kept and the previous result stays on screen until it arrives.
 * The first call for a frame runs both detectors (and, the first time, loads
 * the model), so it can take seconds; refits take well under a second.
 * While `enabled` is false nothing runs and the state is empty. `swapEnds`
 * turns the pitch end for end.
 */
export function useAutomaticCalibration(
  incidentId: string,
  points: readonly CalibrationPointInput[],
  enabled: boolean,
  swapEnds = false,
): AutomaticCalibrationState {
  const [answer, setAnswer] = useState<Answer>({ result: null, error: null, points: null, swapEnds: false });

  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      solveAutomatic(incidentId, points, controller.signal, swapEnds).then(
        (result) => setAnswer({ result, error: null, points, swapEnds }),
        (err: unknown) => {
          if (controller.signal.aborted) return;
          setAnswer((a) => ({
            result: a.result,
            error: err instanceof Error ? err.message : String(err),
            points,
            swapEnds,
          }));
        },
      );
    }, DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [incidentId, points, enabled, swapEnds]);

  if (!enabled) return { result: null, error: null, pending: false };
  const pending = answer.points !== points || answer.swapEnds !== swapEnds;
  return { result: answer.result, error: answer.error, pending };
}
