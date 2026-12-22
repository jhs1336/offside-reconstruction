/** Moving through the video: the frames around the pass, and the whole clip with the passes found in it. */
import { useEffect } from 'react';
import { CHOSEN_FRAME, frames, frameTime } from '../data';
import { touches, VIDEO_FRAMES } from './facts';
import { Icon } from './Icon';
import type { Flow } from './use-flow';
import './frames.css';

const FIRST = frames[0].n;
const LAST = frames.at(-1)!.n;

/** Left and right arrows step a frame, unless they are typed into a control. */
export function useFrameKeys(flow: Flow) {
  const { frame, setFrame } = flow;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const by = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
      if (by === undefined || (e.target as Element).closest?.('select, input, [role="separator"]')) return;
      setFrame(Math.min(LAST, Math.max(FIRST, frame + by)));
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [frame, setFrame]);
}

export function Stepper({ flow }: { readonly flow: Flow }) {
  const { frame, setFrame } = flow;
  return (
    <div className="fr-stepper">
      <button type="button" className="pn-icon" aria-label="Previous frame" title="Previous frame (←)" disabled={frame === FIRST} onClick={() => setFrame(frame - 1)}><Icon name="left" /></button>
      <output>{frameTime(frame)}</output>
      <button type="button" className="pn-icon" aria-label="Next frame" title="Next frame (→)" disabled={frame === LAST} onClick={() => setFrame(frame + 1)}><Icon name="right" /></button>
      {frame === CHOSEN_FRAME ? null : <button type="button" className="fr-back" onClick={() => setFrame(CHOSEN_FRAME)}>Back to the pass</button>}
    </div>
  );
}

const share = (n: number) => `${(n / VIDEO_FRAMES) * 100}%`;
export function Clip({ flow }: { readonly flow: Flow }) {
  return (
    <div className="fr-clip" role="img" aria-label={`The whole video, now at ${frameTime(flow.frame)}`}>
      <i className="fr-clip__shown" style={{ left: share(FIRST), width: share(LAST - FIRST) }} />
      {touches.map((t) => <i key={t.n} className="fr-clip__touch" style={{ left: share(t.n) }} title={`${t.what}, ${t.time}`} />)}
      <b style={{ left: share(flow.frame) }} />
    </div>
  );
}

export function Strip({ flow }: { readonly flow: Flow }) {
  return (
    <ol className="fr-strip">
      {frames.map((f) => (
        <li key={f.n}>
          <button type="button" aria-label={`Frame ${f.n}`} aria-pressed={f.n === flow.frame} data-chosen={f.n === CHOSEN_FRAME || undefined} onClick={() => flow.setFrame(f.n)}>
            <img src={f.url} alt="" />
          </button>
        </li>
      ))}
    </ol>
  );
}
