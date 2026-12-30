import { useCallback, useEffect, useState } from 'react';
import {
  deletePassScan,
  getPassScan,
  isActive,
  listPassScans,
  resumePassScan,
  startPassScan,
  stopPassScan,
  type PassScanRequest,
  type PassScanStatus,
  type PassScanSummary,
} from './pass-scan-api';

const POLL_MS = 2000;
const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

export interface PassScans {
  readonly scans: readonly PassScanSummary[];
  readonly selectedId: string | null;
  readonly status: PassScanStatus | null;
  /** Seconds a frame took in the last ones (null: none tell). */
  readonly pace: number | null;
  readonly error: string | null;
  readonly busy: boolean;
  readonly select: (id: string | null) => void;
  readonly start: (body: PassScanRequest) => Promise<void>;
  readonly stop: () => Promise<void>;
  readonly resume: () => Promise<void>;
  readonly remove: () => Promise<void>;
}

/** The video's pass scans, the chosen one's touches, polled while it runs. */
export function usePassScans(videoId: string | null, active: boolean): PassScans {
  const [scans, setScans] = useState<readonly PassScanSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [status, setStatus] = useState<PassScanStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [loadedFor, setLoadedFor] = useState<string | null>(null);
  const [pace, setPace] = useState<number | null>(null);

  // A new video starts with its own scans, the newest chosen.
  if (videoId !== loadedFor) {
    setLoadedFor(videoId);
    setScans([]);
    setSelectedId(null);
    setStatus(null);
    setError(null);
    setPace(null);
  }

  useEffect(() => {
    if (videoId === null || !active) return;
    const controller = new AbortController();
    listPassScans(videoId, controller.signal)
      .then(({ scans: list, seconds_per_frame }) => {
        setScans(list);
        setPace(seconds_per_frame ?? null);
        setSelectedId((id) => id ?? list[0]?.id ?? null);
      })
      .catch((err) => {
        if (!controller.signal.aborted) setError(message(err));
      });
    return () => controller.abort();
  }, [videoId, active]);

  const running = status !== null && isActive(status.scan.state);
  useEffect(() => {
    if (videoId === null || selectedId === null || !active) return;
    let cancelled = false;
    let timer: number | undefined;
    const controller = new AbortController();
    const poll = () => {
      getPassScan(videoId, selectedId, controller.signal)
        .then((next) => {
          if (cancelled) return;
          setStatus(next);
          setScans((list) => list.map((s) => (s.id === next.scan.id ? next.scan : s)));
          if (isActive(next.scan.state)) timer = window.setTimeout(poll, POLL_MS);
        })
        .catch((err) => {
          if (!cancelled && !controller.signal.aborted) setError(message(err));
        });
    };
    poll();
    return () => {
      cancelled = true;
      controller.abort();
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [videoId, selectedId, active, running]);

  const run = useCallback(async (action: () => Promise<PassScanStatus | null>) => {
    setBusy(true);
    setError(null);
    try {
      const next = await action();
      if (next !== null) {
        setStatus(next);
        setSelectedId(next.scan.id);
        setScans((list) => [next.scan, ...list.filter((s) => s.id !== next.scan.id)]);
      }
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  }, []);

  const start = useCallback(
    (body: PassScanRequest) => (videoId === null ? Promise.resolve() : run(() => startPassScan(videoId, body))),
    [videoId, run],
  );
  const stop = useCallback(
    () =>
      videoId === null || selectedId === null ? Promise.resolve() : run(() => stopPassScan(videoId, selectedId)),
    [videoId, selectedId, run],
  );
  const resume = useCallback(
    () =>
      videoId === null || selectedId === null ? Promise.resolve() : run(() => resumePassScan(videoId, selectedId)),
    [videoId, selectedId, run],
  );
  const remove = useCallback(async () => {
    if (videoId === null || selectedId === null) return;
    setBusy(true);
    setError(null);
    try {
      await deletePassScan(videoId, selectedId);
      const rest = scans.filter((s) => s.id !== selectedId);
      setScans(rest);
      setStatus(null);
      setSelectedId(rest[0]?.id ?? null);
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  }, [videoId, selectedId, scans]);

  const select = useCallback((id: string | null) => {
    setStatus(null);
    setSelectedId(id);
  }, []);

  return { scans, selectedId, status, pace, error, busy, select, start, stop, resume, remove };
}
