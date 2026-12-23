/** The app, with the developer tools under it once they are asked for and the backend lets this browser in. */
import { Fragment, lazy, Suspense, useEffect, useState, type CSSProperties, type FormEvent, type ReactNode } from 'react';
import { ApiError } from '../../video/api';
import { messageOf } from '../format';
import { getSession, giveKey } from './dev-api';
import { beenIn, closeDoor, useDoor } from './door';

// Not even loaded until the key has been given. (Marked, so that a build without the tools leaves it out.)
const Dock = /* @__PURE__ */ lazy(() => import('./Dock'));

const UNDER: CSSProperties = { display: 'grid', gridTemplate: 'minmax(0, 1fr) auto / minmax(0, 1fr)', height: '100%' };
const OVER: CSSProperties = { overflow: 'auto', minHeight: 0 };
/** Shut, the page is laid out as if neither element were there. */
const NOTHING: CSSProperties = { display: 'contents' };

/** Asks for the key, and says no more than that. */
function Key({ problem, onIn }: { readonly problem: string | null; readonly onIn: () => void }) {
  const [key, setKey] = useState('');
  const [error, setError] = useState(problem);
  const submit = (event: FormEvent) => {
    event.preventDefault();
    setError(null);
    giveKey(key).then(onIn, (err: unknown) => {
      setKey('');
      setError(messageOf(err));
    });
  };
  return (
    <form className="menu__panel" style={{ right: 16, bottom: 16, gap: 6 }} onSubmit={submit} onKeyDown={(e) => { if (e.key === 'Escape') closeDoor(); }}>
      <input className="field" type="password" aria-label="Key" autoComplete="current-password" autoFocus value={key} onChange={(e) => setKey(e.target.value)} />
      {error !== null ? <p className="note" role="alert"><em>{error}</em></p> : null}
    </form>
  );
}

export function DevDoor({ children }: { readonly children: ReactNode }) {
  const { wanted, round } = useDoor();
  const [session, setSession] = useState<{ readonly open: boolean; readonly problem: string | null } | null>(null);
  if (wanted === 'no' && session !== null) setSession(null);
  useEffect(() => {
    if (wanted === 'no') return;
    const controller = new AbortController();
    getSession(controller.signal).then(
      () => setSession({ open: true, problem: null }),
      (err: unknown) => {
        if (controller.signal.aborted) return;
        const status = err instanceof ApiError ? err.status : 0;
        // Where there are no developer tools, or nobody asked for them just now, nothing is said.
        if (status === 404 || wanted === 'again') closeDoor(status === 404);
        else setSession({ open: false, problem: status === 401 ? null : messageOf(err) });
      },
    );
    return () => controller.abort();
  }, [wanted]);
  const open = session?.open === true;
  useEffect(() => {
    if (open) beenIn();
  }, [open]);
  return (
    <div style={open ? UNDER : NOTHING}>
      <div style={open ? OVER : NOTHING}><Fragment key={round}>{children}</Fragment></div>
      {open ? <Suspense fallback={null}><Dock /></Suspense> : null}
      {session !== null && !open ? <Key problem={session.problem} onIn={() => setSession({ open: true, problem: null })} /> : null}
    </div>
  );
}
