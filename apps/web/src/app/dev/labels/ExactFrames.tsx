/**
 * Marking the exact frame of a pass, one after another: go to the frame where
 * the foot is on the ball, press Enter, and the next one opens. There are two
 * sets: what picks the frame in the app is fitted on one (training) and scored
 * on the other (checking).
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { exactFrameUrl, listExact, nextOpen, saveExact, type ExactAnswer, type ExactMoment, type ExactMoments, type ExactSet } from '../../../labels/exact-labels-api';
import { messageOf } from '../../format';
import { Picture, type PictureHandle } from '../../incident/Picture';
import { Button, Facts, Section, Segments } from '../../ui/controls';
import { Problem } from '../ui';
import { useKeys } from './use-keys';

/** How much of the picture is shown round the ball at first, and in each small frame (pixels, 1920 across). */
const ROUND = 100;
const SMALL = [150, 180] as const;

/** Load the pictures of a moment ahead, so that stepping never waits. */
function useAhead(set: ExactSet, moments: readonly (ExactMoment | undefined)[]) {
  const held = useRef<HTMLImageElement[]>([]);
  const key = moments.map((m) => m?.id ?? '').join('|');
  useEffect(() => {
    held.current = moments.flatMap((m) => (m === undefined ? [] : Array.from({ length: m.last - m.first + 1 }, (_, i) => {
      const image = new Image();
      image.src = exactFrameUrl(set, m.id, m.first + i);
      return image;
    })));
    // eslint-disable-next-line react-hooks/exhaustive-deps -- the moments with these ids
  }, [key]);
}

function Marking({ set, moment: m, active, busy, onAnswer, onBack }: {
  readonly set: ExactSet;
  readonly moment: ExactMoment;
  readonly active: boolean;
  readonly busy: boolean;
  readonly onAnswer: (answer: ExactAnswer) => void;
  /** To the moment before (null: this is the first). */
  readonly onBack: (() => void) | null;
}) {
  const [frame, setFrame] = useState(m.answer?.frame ?? Math.round((m.first + m.last) / 2));
  const go = (to: number) => setFrame(Math.max(m.first, Math.min(m.last, to)));
  const frames = Array.from({ length: m.last - m.first + 1 }, (_, i) => m.first + i);
  // Close to the ball as soon as the picture has a size; from then on it is the user's to move.
  const zoomed = useRef(false);
  const picture = useCallback((handle: PictureHandle | null) => {
    if (handle === null || zoomed.current || handle.place() === null) return;
    zoomed.current = true;
    handle.zoomTo({ x: m.at[0] - ROUND / 2, y: m.at[1] - ROUND / 2, w: ROUND, h: ROUND });
  }, [m]);
  useKeys(active, (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey) return false;
    const key = e.key.toLowerCase();
    if (key === 'arrowleft' || key === 'arrowright') go(frame + (key === 'arrowleft' ? -1 : 1) * (e.shiftKey ? 5 : 1));
    else if (busy) return ['enter', 'n', 'u', 'backspace'].includes(key);
    else if (key === 'enter') onAnswer({ verdict: 'frame', frame });
    else if (key === 'n') onAnswer({ verdict: 'nobody', frame: null });
    else if (key === 'u') onAnswer({ verdict: 'unclear', frame: null });
    else if (key === 'backspace') onBack?.();
    else return false;
    return true;
  });
  const said = m.answer?.verdict;
  return (
    <>
      <div className="dev-label__picture">
        <Picture ref={picture} src={exactFrameUrl(set, m.id, frame)} width={m.width} height={m.height} label={`Frame ${frame - m.first + 1} of ${frames.length}`} />
        <footer className="frames" aria-label="Frames">
          <ol>
            {frames.map((f) => (
              <li key={f}>
                <button type="button" aria-label={`Frame ${f - m.first + 1}`} aria-pressed={f === frame} data-chosen={m.answer?.frame === f || undefined} onClick={() => go(f)}>
                  <svg viewBox={`${m.at[0] - SMALL[0] / 2} ${m.at[1] - SMALL[1] / 2} ${SMALL[0]} ${SMALL[1]}`} preserveAspectRatio="xMidYMid slice" aria-hidden="true">
                    <image href={exactFrameUrl(set, m.id, f)} width={m.width} height={m.height} />
                  </svg>
                  <span>{f - m.first + 1}</span>
                </button>
              </li>
            ))}
          </ol>
        </footer>
      </div>
      <aside>
        <Section title="Which frame is the ball played in?">
          <p className="note">The one where the foot or head is on the ball. If several show it, the middle one; of two, the first. If none does, the nearest.</p>
          <div className="actions">
            <Button kind="main" disabled={busy} onClick={() => onAnswer({ verdict: 'frame', frame })}>This frame</Button>
          </div>
          <div className="actions">
            <Button disabled={busy} onClick={() => onAnswer({ verdict: 'nobody', frame: null })}>Nobody plays it</Button>
            <Button disabled={busy} onClick={() => onAnswer({ verdict: 'unclear', frame: null })}>Cannot tell</Button>
          </div>
          {said ? <p className="note">You said: {said === 'frame' ? `frame ${m.answer!.frame! - m.first + 1}` : said === 'nobody' ? 'nobody plays it' : 'cannot tell'}.</p> : null}
          {onBack ? <Button kind="quiet" onClick={onBack}>Back to the one before</Button> : null}
        </Section>
        <Section title="Keys">
          <Facts rows={[['← →', 'a frame, five with Shift'], ['Enter', 'this frame'], ['N', 'nobody plays it'], ['U', 'cannot tell'], ['Backspace', 'the one before']]} />
        </Section>
      </aside>
    </>
  );
}

const SETS = [['train', 'Training'], ['score', 'Checking']] as const;
const WHAT: Record<ExactSet, string> = {
  train: 'The app learns to pick the frame from these. They come in random order, so you can stop at any point.',
  score: 'What the app picks is checked against these. It never learns from them. Some come twice, on purpose.',
};

export function ExactFrames({ active }: { readonly active: boolean }) {
  const [set, setSet] = useState<ExactSet>('train');
  return <Marked key={set} set={set} active={active} onSet={setSet} />;
}

function Marked({ set, active, onSet }: { readonly set: ExactSet; readonly active: boolean; readonly onSet: (set: ExactSet) => void }) {
  const [listed, setListed] = useState<ExactMoments | null>(null);
  const [at, setAt] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const waiting = active && listed === null;
  useEffect(() => {
    if (!waiting) return;
    const controller = new AbortController();
    listExact(set, controller.signal).then((now) => {
      setListed(now);
      setAt(nextOpen(now.moments, now.moments.length - 1) ?? 0);
    }, (err: unknown) => { if (!controller.signal.aborted) setError(messageOf(err)); });
    return () => controller.abort();
  }, [waiting, set]);
  const all = listed?.moments ?? [];
  const m = all[at];
  const then = nextOpen(all, at);
  useAhead(set, active ? [m, then === null || then === at ? undefined : all[then]] : []);
  const answer = async (said: ExactAnswer) => {
    setBusy(true);
    setError(null);
    try {
      const now = await saveExact(set, m.id, said);
      setListed(now);
      setAt(nextOpen(now.moments, at) ?? at);
    } catch (err) {
      setError(`Not saved: ${messageOf(err)}`);
    } finally {
      setBusy(false);
    }
  };
  const done = all.filter((x) => x.answer !== null).length;
  const goal = listed?.goal ?? all.length;
  return (
    <div className="dev-label" style={{ gridTemplateColumns: '180px minmax(0, 1fr) 300px' }}>
      <aside style={{ border: 0, borderRight: '1px solid var(--edge)' }}>
        <Section title="Passes" aside={<span className="count">{done} of {goal}</span>}>
          <Segments label="Which passes" value={set} options={SETS} disabled={busy} onChange={onSet} />
          <p className="note">{WHAT[set]}</p>
          {all.length > 0 ? <div className="working"><progress aria-label="Passes marked" value={Math.min(done, goal)} max={goal} /></div> : null}
          {listed !== null && all.length === 0 ? <p className="note">There are none to mark yet. They are made with “evaluation {set === 'train' ? 'contact-marks' : 'pass-reliability'} queue”.</p> : null}
          {all.length > 0 && done === all.length ? <p className="note"><b>All of them are marked.</b> Thank you.</p> : null}
          {done >= goal && done < all.length ? <p className="note"><b>That is enough.</b> Thank you. {all.length - done} more are there if you want to go on: each one still helps.</p> : null}
          {all.length > 0 ? <p className="note">Every answer is saved at once.</p> : null}
          <Problem text={error} />
        </Section>
      </aside>
      {m === undefined ? <div className="pictures"><p className="picture__wait">{listed === null && error === null ? 'Looking for passes to mark' : ''}</p></div>
        : <Marking key={m.id} set={set} moment={m} active={active} busy={busy} onAnswer={(said) => void answer(said)} onBack={at > 0 ? () => setAt(at - 1) : null} />}
    </div>
  );
}
