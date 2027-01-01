/** Has what a screen needs before that is opened, and the backend ready where it needs one; and says so when it has to be started for it. */
import { useEffect, useState, type ReactNode } from 'react';
import { whenText } from '../app/format';
import { go } from '../app/route';
import { Alert, Button, IconButton, Working } from '../app/ui/controls';
import { ask, NoBackend } from './ask';
import { backend, lookAfterIt, lookOn, needNothing, NotKept, saidSo, show, showFrames, tryAgain, type BackendState, type Need } from './backend';
import { DOWNLOAD_URL } from './door';
import { saver } from './saver';
import { whyNot } from './words';

export function Download() {
  return <a className="button link" href={DOWNLOAD_URL} target="_blank" rel="noreferrer">App for Windows</a>;
}

/** How far it is, or why there is none. `onClose`: go on looking without it. */
export function Progress({ state, what, onClose }: { readonly state: BackendState; readonly what: string; readonly onClose?: () => void }) {
  if (state.phase === 'refused' || state.phase === 'failed') {
    const { title, text, retry } = state.phase === 'refused' ? whyNot(state.standing ?? { why: null, again: null }) : { title: 'That did not work', text: state.error ?? '', retry: true };
    return (
      <Alert tone="bad" title={title}>
        <p>{text}</p>
        <div className="actions">
          {retry ? <Button kind="main" onClick={tryAgain}>Try again</Button> : <Download />}
          <Button onClick={() => go({ screen: 'library' })}>All incidents</Button>
          {onClose ? <Button kind="quiet" onClick={onClose}>Close</Button> : null}
        </div>
      </Alert>
    );
  }
  if (state.phase === 'sending') return <Working label={`Sending ${what}`} value={state.share ?? undefined} max={1} />;
  if (state.phase === 'off') return <Working label="Opening" />;
  return <Working label={state.again ? 'Starting the server again' : 'Starting the server'} usual="About half a minute" />;
}

/** While the video is gone through, somebody who is there keeps the server: bringing it back would mean sending the video again. */
const STAY_MS = 60_000;
const THERE_MS = 90_000;
function useStaying(on: boolean): void {
  useEffect(() => {
    showFrames(on);
    if (!on) return;
    let last = Date.now();
    const here = () => void (last = Date.now());
    const events = ['pointermove', 'pointerdown', 'keydown'] as const;
    events.forEach((e) => document.addEventListener(e, here, { passive: true }));
    const timer = setInterval(() => {
      if (document.visibilityState !== 'visible' || Date.now() - last > THERE_MS) return;
      ask('/api/features').catch((err: unknown) => {
        if (err instanceof NoBackend) lookAfterIt();
      });
    }, STAY_MS);
    return () => {
      showFrames(false);
      clearInterval(timer);
      events.forEach((e) => document.removeEventListener(e, here));
    };
  }, [on]);
}

/** `frames`: the screen shows the frames of the video. */
export function Gate({ need, frames = false, children }: { readonly need: Need; readonly frames?: boolean; readonly children: ReactNode }) {
  const state = backend.use();
  const { incident, video } = need;
  const [open, setOpen] = useState(false);
  const [missing, setMissing] = useState<string | null>(null);
  const [closed, setClosed] = useState(false);
  useEffect(() => {
    let left = false;
    show({ incident, video }).then(() => {
      if (!left) setOpen(true);
    }, (err: unknown) => {
      if (!left && err instanceof NotKept) setMissing(err.message);
    });
    return () => {
      left = true;
      needNothing();
    };
  }, [incident, video, state.round]);
  const looking = state.look !== 'none';
  useStaying(open && frames && !looking);

  const busy = looking ? state.look !== 'open' : state.phase !== 'ready';
  if (!busy && closed) setClosed(false);
  if (!open) {
    return (
      <div className="page">
        <header className="page__head">
          <IconButton icon="back" label="All incidents" onClick={() => go({ screen: 'library' })} />
          <h1>{incident !== undefined ? 'Opening your incident' : 'Opening the video'}</h1>
        </header>
        <main className="page__body">
          {missing !== null ? (
            <Alert title={incident !== undefined ? 'This incident is not here' : 'The video is not here'}>
              <p>{missing}</p>
              <div className="actions"><Button onClick={() => go(incident !== undefined ? { screen: 'library' } : { screen: 'new', video: null, at: null })}>{incident !== undefined ? 'All incidents' : 'Choose the video'}</Button></div>
            </Alert>
          ) : <Progress state={state} what={incident !== undefined ? 'your incident' : 'the video'} />}
        </main>
      </div>
    );
  }
  return (
    <>
      <div className="gate" key={state.round} inert={busy && !closed}>{children}</div>
      {busy && !closed ? (
        <div className="over" role="dialog" aria-label="The server">
          <div>
            <Progress state={state} what="your incident" onClose={looking ? lookOn : () => setClosed(true)} />
            {state.phase === 'starting' || state.phase === 'sending' ? <p className="note">{looking ? 'Looking at a saved incident needs no server, but a change does. Yours is made as soon as it runs.' : 'It stops when nothing is asked of it for a while. Your incident is saved in this browser, and goes back to it now.'}</p> : null}
          </div>
        </div>
      ) : null}
      {state.phase === 'ready' && state.lostWork ? <LostWork /> : null}
    </>
  );
}

function LostWork() {
  const { at } = saver.use();
  return (
    <div className="stale gate__said" role="status">
      <p>The server was lost while it worked. This is your incident as it was last saved{at !== null ? `, at ${whenText(at)}` : ''}.</p>
      <button type="button" onClick={saidSo}>OK</button>
    </div>
  );
}
