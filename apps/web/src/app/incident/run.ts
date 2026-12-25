/** How far something that is running has got, and how long it still takes. */
import type { Job, JobProgress } from '../../projects/projects-api';

export interface Run {
  /** How much of it is done, from 0 to 1 (null: it cannot say). */
  readonly share: number | null;
  /** When it started, in milliseconds (null: before this page could know). */
  readonly since: number | null;
  /** How far it was when something was first done, and when: loading the models comes before that. */
  readonly from: { readonly share: number; readonly at: number } | null;
  /** What it is at, within what it does. */
  readonly detail: string | null;
  readonly canStop: boolean;
  /** Asked to stop, and about to. */
  readonly stopping: boolean;
}
export const JUST_STARTED: Run = { share: null, since: null, from: null, detail: null, canStop: false, stopping: false };

const PARTS: Readonly<Record<string, string>> = { loading: 'Loading', bodies: 'Estimating the bodies', fitting: 'Fitting them to the picture and the pitch' };
const countOf = (p: JobProgress) => (p.total > 0 ? p.done / p.total : null);
/** A job as the backend tells it. `shareOf`: how far its stage is, where the job itself does not say. */
export function runOf(job: Job, shareOf: (p: JobProgress) => number | null = countOf, detail: string | null = null): Run {
  const p = job.progress;
  const share = (at: JobProgress | null) => (at === null ? null : (at.share ?? shareOf(at)));
  const first = share(job.first_progress);
  const at = Date.parse(job.first_progress_at ?? '');
  return {
    share: share(p),
    since: Date.parse(job.stage_started_at ?? '') || null,
    from: first === null || !at ? null : { share: first, at },
    detail: job.state === 'queued' ? 'Waiting for its turn' : (detail ?? PARTS[p?.part ?? ''] ?? null),
    canStop: true,
    stopping: job.cancelling,
  };
}

/** From this much done on, its own speed says more than what it usually takes. */
const TELLING = 0.4;
const elapsedOf = (run: Pick<Run, 'since'>, now: number) => (run.since === null ? null : Math.max(0, (now - run.since) / 1000));
/**
 * Seconds it still takes; null: that is not known. At first what it usually
 * takes counts; the further it is, the more its own speed.
 */
export function timeLeft({ share, since, from }: Pick<Run, 'share' | 'since' | 'from'>, usual: number | null, now: number): number | null {
  if (share === null || share <= 0) {
    const left = usual === null ? 0 : usual - (elapsedOf({ since }, now) ?? 0);
    return left > 0 ? left : null;
  }
  const rest = 1 - Math.min(1, share);
  const start = from ?? (since === null ? null : { share: 0, at: since });
  const gone = start === null ? 0 : share - start.share;
  const own = start === null || gone <= 0 ? null : (Math.max(0, (now - start.at) / 1000) * rest) / gone;
  if (usual === null) return own !== null && gone >= 0.05 ? own : null;
  if (own === null) return usual * rest;
  const trust = Math.min(1, gone / TELLING);
  return trust * own + (1 - trust) * usual * rest;
}

/** 25 s, 2 min. */
export const brief = (seconds: number) => (seconds < 55 ? `${Math.max(5, Math.round(seconds / 5) * 5)} s` : `${Math.max(1, Math.round(seconds / 60))} min`);

/** What to say of the time (null: nothing is known). */
export function timeText(run: Run, usual: number | null, now: number): string | null {
  if (run.stopping) return 'Stopping';
  if (run.share !== null && run.share >= 1) return 'Finishing';
  const elapsed = elapsedOf(run, now);
  const left = timeLeft(run, usual, now);
  if (left !== null) return `about ${brief(left)} left`;
  return usual !== null && elapsed !== null && elapsed > 1.4 * usual ? 'Longer than usual, still going' : null;
}
