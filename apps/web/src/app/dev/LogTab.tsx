/** The backend's log as it is written. */
import { useEffect, useRef, useState } from 'react';
import { messageOf } from '../format';
import { Button, Select } from '../ui/controls';
import { getLog, type LogLine } from './dev-api';
import { Problem } from './ui';

const EVERY_MS = 1500;
const MOST = 3000;
const LEVELS = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'];
const keyOf = (l: LogLine) => `${l.number} ${l.at}`;
const NAME: Readonly<Record<string, string>> = { DEBUG: 'Everything', INFO: 'Info and up', WARNING: 'Warnings and up', ERROR: 'Errors and up', CRITICAL: 'Critical only' };

export function LogTab({ active }: { readonly active: boolean }) {
  const [lines, setLines] = useState<readonly LogLine[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [find, setFind] = useState('');
  const [level, setLevel] = useState('DEBUG');
  const [paused, setPaused] = useState(false);
  const last = useRef(0);
  const box = useRef<HTMLDivElement>(null);
  /** The end is in sight, so it is kept there as lines come in. */
  const following = useRef(true);
  useEffect(() => {
    if (!active || paused) return;
    const controller = new AbortController();
    let timer: number | undefined;
    const once = () => {
      getLog(last.current, controller.signal).then(
        (more) => {
          setError(null);
          if (more.length === 0) return;
          last.current = more[more.length - 1].number;
          setLines((was) => {
            const had = new Set(was.map(keyOf));
            return [...was, ...more.filter((l) => !had.has(keyOf(l)))].slice(-MOST);
          });
        },
        (err: unknown) => {
          if (controller.signal.aborted) return;
          setError(messageOf(err));
          // Most likely it is being started again, and its lines are then counted from the first.
          last.current = 0;
        },
      ).finally(() => {
        if (!controller.signal.aborted) timer = window.setTimeout(once, EVERY_MS);
      });
    };
    once();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [active, paused]);
  useEffect(() => {
    if (following.current && box.current !== null) box.current.scrollTop = box.current.scrollHeight;
  }, [lines, active]);
  const words = find.trim().toLowerCase();
  const shown = lines.filter((l) => LEVELS.indexOf(l.level) >= LEVELS.indexOf(level) && `${l.logger} ${l.text}`.toLowerCase().includes(words));
  return (
    <div className="dev-page">
      <header>
        <span>{shown.length} of {lines.length} lines</span>
        <input className="field" type="search" placeholder="Find" aria-label="Find in the log" value={find} onChange={(e) => setFind(e.target.value)} />
        <Select label="From which level" value={level} options={LEVELS.map((l) => [l, NAME[l]] as const)} onChange={setLevel} />
        <Button onClick={() => setPaused(!paused)}>{paused ? 'Go on' : 'Pause'}</Button>
        <Button onClick={() => setLines([])}>Clear</Button>
      </header>
      <div className="dev-log" role="log" ref={box} onScroll={(e) => { const el = e.currentTarget; following.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40; }}>
        <Problem text={error} />
        {shown.map((l) => <p key={keyOf(l)} data-level={l.level}><time>{new Date(l.at).toLocaleTimeString()}</time> <b>{l.level}</b> <i>{l.logger}</i> {l.text}</p>)}
        {shown.length === 0 && error === null ? <p className="note">{lines.length === 0 ? 'Nothing written yet.' : 'Nothing matches.'}</p> : null}
      </div>
    </div>
  );
}
