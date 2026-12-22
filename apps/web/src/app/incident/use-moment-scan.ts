/** Looking for the touch of the ball round the chosen frame, to check it. */
import { useCallback, useEffect, useState } from 'react';
import { getPassScan, isActive, startPassScan, type PassScanStatus } from '../../passes/pass-scan-api';
import { messageOf } from '../format';

const POLL_MS = 1000;
/** Frames either side: enough of the ball's path before and after a touch. */
const EITHER_SIDE = 30;

export function useMomentScan(videoId: string | null, pts: readonly number[] | null, frame: number | null) {
  const [status, setStatus] = useState<PassScanStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const scanId = status?.scan.id ?? null;
  const running = status !== null && isActive(status.scan.state);
  useEffect(() => {
    if (videoId === null || scanId === null || !running) return;
    let on = true;
    const timer = setInterval(() => {
      getPassScan(videoId, scanId).then((s) => on && setStatus(s), (err: unknown) => {
        if (!on) return;
        setError(messageOf(err));
        setStatus(null);
      });
    }, POLL_MS);
    return () => {
      on = false;
      clearInterval(timer);
    };
  }, [videoId, scanId, running]);
  const start = useCallback(async () => {
    if (videoId === null || pts === null || frame === null) return;
    setError(null);
    try {
      setStatus(await startPassScan(videoId, { start_pts: pts[Math.max(0, frame - EITHER_SIDE)], end_pts: pts[Math.min(pts.length - 1, frame + EITHER_SIDE)], players: true }));
    } catch (err) {
      setError(messageOf(err));
    }
  }, [videoId, pts, frame]);
  const p = status?.scan.progress;
  return {
    running,
    // One short stretch: what counts is how far the part in hand is.
    progress: running && p && p.stage_total > 0 ? { value: p.stage_done, max: p.stage_total } : null,
    madeAt: status !== null && !running ? status.scan.id : null,
    error: error ?? (status?.scan.state === 'failed' ? status.scan.error : null),
    start,
  };
}
