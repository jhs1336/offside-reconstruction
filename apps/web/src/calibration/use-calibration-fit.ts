import { useEffect, useState } from 'react';
import {
  solveIncidentCalibration,
  type CalibrationLineInput,
  type CalibrationPointInput,
  type ManualCalibration,
} from './calibration-api';

const NO_LINES: readonly CalibrationLineInput[] = [];

/** Wait this long after the last click before refitting. */
export const DEBOUNCE_MS = 150;

export interface CalibrationFitState {
  readonly fit: ManualCalibration | null;
  readonly error: string | null;
  /** True while a refit for the current points is outstanding. */
  readonly pending: boolean;
}

interface Result {
  readonly fit: ManualCalibration | null;
  readonly error: string | null;
  /** The points this result answers; compared by identity. */
  readonly points: readonly CalibrationPointInput[] | null;
  readonly lines: readonly CalibrationLineInput[] | null;
  readonly refresh: string;
  readonly width: number;
  readonly height: number;
}

/**
 * Refit the incident's homography on the backend whenever the points
 * change; each fit comes back validated against the frame's detected lines
 * (the first one detects them, which can take a second). Only the
 * newest request's answer is kept, so a slow fit never overwrites a newer
 * one. The previous fit stays on screen until the new one arrives. While
 * `enabled` is false nothing is fitted and the state is empty. `lines` are
 * drawn lines, fitted with the points; a change of `refresh` (say, the
 * video's line colours) fits again.
 */
export function useCalibrationFit(
  incidentId: string,
  width: number,
  height: number,
  points: readonly CalibrationPointInput[],
  enabled = true,
  lines: readonly CalibrationLineInput[] = NO_LINES,
  refresh = '',
): CalibrationFitState {
  const [result, setResult] = useState<Result>({
    fit: null,
    error: null,
    points: null,
    lines: null,
    refresh: '',
    width: 0,
    height: 0,
  });

  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      solveIncidentCalibration(incidentId, points, controller.signal, lines).then(
        (fit) => setResult({ fit, error: null, points, lines, refresh, width, height }),
        (err: unknown) => {
          if (controller.signal.aborted) return;
          setResult((r) => ({
            fit: r.fit,
            error: err instanceof Error ? err.message : String(err),
            points,
            lines,
            refresh,
            width,
            height,
          }));
        },
      );
    }, DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [incidentId, width, height, points, lines, refresh, enabled]);

  if (!enabled) return { fit: null, error: null, pending: false };
  // Derived during render: pending until a result for exactly these inputs.
  const pending =
    result.points !== points ||
    result.lines !== lines ||
    result.refresh !== refresh ||
    result.width !== width ||
    result.height !== height;
  return { fit: result.fit, error: result.error, pending };
}
