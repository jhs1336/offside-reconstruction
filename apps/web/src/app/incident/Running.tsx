/** Something that runs: what it is, how far, how long still, and stopping it. */
import { useEffect, useState } from 'react';
import { Button } from '../ui/controls';
import { timeText, type Run } from './run';

/** The time, once a second while something runs. */
export function useNow(running: boolean): number {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [running]);
  return now;
}

export function Bar({ label, run }: { readonly label: string; readonly run: Run }) {
  return run.share === null ? <progress aria-label={label} /> : <progress max={1} value={Math.min(1, run.share)} aria-label={label} />;
}

export function Running({ label, run, usual = null, note, onStop }: {
  readonly label: string;
  readonly run: Run;
  /** Seconds it usually takes. */
  readonly usual?: number | null;
  /** Said in place of the time while that is not known. */
  readonly note?: string;
  readonly onStop?: () => void;
}) {
  const now = useNow(true);
  return (
    <div className="working running">
      <p role="status">{label}<small>{timeText(run, usual, now) ?? note}</small></p>
      <Bar label={label} run={run} />
      {run.detail !== null || (onStop && run.canStop) ? (
        <div>
          <small>{run.detail}</small>
          {onStop && run.canStop ? <Button disabled={run.stopping} onClick={onStop}>Stop</Button> : null}
        </div>
      ) : null}
    </div>
  );
}
