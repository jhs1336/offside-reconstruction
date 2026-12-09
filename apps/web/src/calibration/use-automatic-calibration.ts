import { useEffect, useState } from 'react';
import {
  solveAutomatic,
  type AutomaticCalibration,
  type CalibrationLineInput,
  type CalibrationPointInput,
} from './calibration-api';
import { DEBOUNCE_MS } from './use-calibration-fit';

const NO_LINES: readonly CalibrationLineInput[] = [];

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
  readonly lines: readonly CalibrationLineInput[] | null;
  readonly swapEnds: boolean;
  readonly refresh: string;
}

/**
 * Calibrate the incident's frame automatically, and again through the
 * corrections whenever they change. As with the manual fit, only the newest
 * answer is kept and the previous result stays on screen until it arrives.
 * The first call for a frame runs both detectors (and, the first time, loads
 * the model), so it can take seconds; refits take well under a second.
 * While `enabled` is false nothing runs and the state is empty. `swapEnds`
 * turns the pitch end for end; a change of `refresh` (say, the video's line
 * colours) calibrates again. `lines` are straight lines drawn over where the
 * painted lines really run, corrections like the points (compared by
 * identity too).
 */
export function useAutomaticCalibration(
  incidentId: string,
  points: readonly CalibrationPointInput[],
  enabled: boolean,
  swapEnds = false,
  refresh = '',
  lines: readonly CalibrationLineInput[] = NO_LINES,
): AutomaticCalibrationState {
  const [answer, setAnswer] = useState<Answer>({
    result: null,
    error: null,
    points: null,
    lines: null,
    swapEnds: false,
    refresh: '',
  });

  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      solveAutomatic(incidentId, points, controller.signal, swapEnds, lines).then(
        (result) => setAnswer({ result, error: null, points, lines, swapEnds, refresh }),
        (err: unknown) => {
          if (controller.signal.aborted) return;
          setAnswer((a) => ({
            result: a.result,
            error: err instanceof Error ? err.message : String(err),
            points,
            lines,
            swapEnds,
            refresh,
          }));
        },
      );
    }, DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [incidentId, points, lines, enabled, swapEnds, refresh]);

  if (!enabled) return { result: null, error: null, pending: false };
  const pending =
    answer.points !== points || answer.lines !== lines || answer.swapEnds !== swapEnds || answer.refresh !== refresh;
  return { result: answer.result, error: answer.error, pending };
}
