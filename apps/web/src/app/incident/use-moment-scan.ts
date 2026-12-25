/** Looking for the touch of the ball round the chosen frame, to check it. */
import { useCallback, useEffect, useState } from 'react';
import { getPassScan, isActive, startPassScan, stopPassScan, type PassScanStatus } from '../../passes/pass-scan-api';
import { messageOf } from '../format';

const POLL_MS = 1000;
/** Frames either side: enough of the ball's path before and after a touch. */
const EITHER_SIDE = 30;
/** The ball is followed first, then the players around it are looked at: how the time is divided. */
const BALL_SHARE = 0.6;

export function useMomentScan(videoId: string | null, pts: readonly number[] | null, frame: number | null) {
  const [status, setStatus] = useState<PassScanStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [since, setSince] = useState<number | null>(null);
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
    setSince(Date.now());
    try {
      setStatus(await startPassScan(videoId, { start_pts: pts[Math.max(0, frame - EITHER_SIDE)], end_pts: pts[Math.min(pts.length - 1, frame + EITHER_SIDE)], players: true }));
    } catch (err) {
      setError(messageOf(err));
    }
  }, [videoId, pts, frame]);
  const stop = useCallback(async () => {
    if (videoId === null || scanId === null) return;
    try {
      setStatus(await stopPassScan(videoId, scanId));
    } catch (err) {
      setError(messageOf(err));
    }
  }, [videoId, scanId]);
  const p = status?.scan.progress;
  const within = p && p.stage_total > 0 ? p.stage_done / p.stage_total : null;
  return {
    running,
    since,
    // One short stretch: what counts is how far its two parts are.
    share: !running || within === null ? null : p?.stage === 'people' ? BALL_SHARE + (1 - BALL_SHARE) * within : BALL_SHARE * within,
    detail: p?.stage === 'people' ? 'Looking at the players near the ball' : p?.stage === 'ball' ? 'Looking for the ball' : null,
    stopping: status?.scan.state === 'stopping',
    madeAt: status !== null && !running ? status.scan.id : null,
    error: error ?? (status?.scan.state === 'failed' ? status.scan.error : null),
    start,
    stop,
  };
}
