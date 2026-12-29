/**
 * The first rebuild, done ahead while the user looks at the people and the
 * teams: once the play has been followed, the graphics card has nothing else
 * to do. Nothing of it is shown. What it finds is kept, so that rebuilding at
 * the Bodies step takes seconds. It stops for anything else that needs the
 * card, and where it cannot be done nothing is said: the rebuild then takes
 * as long as it takes.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { activeJobs, cancelJob, finished, projectOf, startPreparation, type Job } from '../../projects/projects-api';
import { JUST_STARTED, runOf } from './run';
import type { Making } from './use-incident';

export function useAhead({ incidentId, due, usual, onMade }: {
  readonly incidentId: string;
  /** What it would be made of now (null: not now). Tried once for each. */
  readonly due: string | null;
  /** Seconds it usually takes. */
  readonly usual: number;
  readonly onMade: () => Promise<unknown>;
}) {
  const [tried, setTried] = useState<ReadonlySet<string>>(new Set());
  const [making, setMaking] = useState<Making | null>(null);
  const [ready, setReady] = useState(false);
  const job = useRef<string | null>(null);
  const latest = useRef({ usual, onMade });
  useEffect(() => {
    latest.current = { usual, onMade };
  });
  const make = useCallback(async (start: () => Promise<Job>) => {
    const what = { id: 'ahead' as const, label: 'Getting the 3D ready', usual: latest.current.usual };
    setMaking({ ...what, run: JUST_STARTED });
    try {
      const started = await start();
      job.current = started.id;
      await finished(started, { onPoll: (j) => setMaking({ ...what, run: runOf(j) }) });
      setReady(true);
      await latest.current.onMade();
    } catch {
      // Stopped, or it cannot be done here: the rebuild does not need it.
    } finally {
      job.current = null;
      setMaking(null);
    }
  }, []);
  const now = due !== null && !tried.has(due) && making === null ? due : null;
  useEffect(() => {
    if (now === null) return;
    setTried((t) => new Set([...t, now]));
    void make(async () => startPreparation(await projectOf(incidentId)));
  }, [now, incidentId, make]);
  // Opened again while it is being done.
  useEffect(() => {
    const controller = new AbortController();
    activeJobs(incidentId, controller.signal).then((all) => {
      const under = all.find((j) => j.kind === 'preparation');
      if (under && job.current === null) void make(async () => under);
    }, () => undefined);
    return () => controller.abort();
  }, [incidentId, make]);
  return {
    making,
    /** It was done: rebuilding takes seconds. */
    ready,
    stop: useCallback(async () => {
      if (job.current === null) return;
      setMaking((m) => m && { ...m, run: { ...m.run, stopping: true } });
      await cancelJob(job.current).catch(() => undefined);
    }, []),
  };
}
