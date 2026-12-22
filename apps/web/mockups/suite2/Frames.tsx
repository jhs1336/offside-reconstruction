/** The frames round the pass, for choosing the moment: each one close up on the ball. */
import { CHOSEN_FRAME, frames, frameTime } from '../_shared/data';
import { touches, VIDEO_FRAMES } from '../_shared/flow/facts';
import type { Flow } from '../_shared/flow/use-flow';
import { IconButton } from './controls';

const FIRST = frames[0].n;
const LAST = frames.at(-1)!.n;
const share = (n: number) => `${(n / VIDEO_FRAMES) * 100}%`;
/** ball_track.json: where the ball is in each of these frames, so that every picture keeps it in the middle. */
const BALL: Readonly<Record<number, readonly [number, number]>> = {
  749: [896, 439], 750: [897, 435], 751: [899, 432], 752: [901, 430], 753: [902, 426], 754: [902, 423], 755: [903, 420], 756: [903, 418],
  757: [903, 416], 758: [901, 415], 759: [897, 413], 760: [892, 411], 761: [886, 409], 762: [882, 407], 763: [877, 404], 764: [871, 402],
};
export const ballAt = (n: number) => BALL[n] ?? BALL[764];
const viewOf = (n: number) => `${ballAt(n)[0] - 54} ${ballAt(n)[1] - 92} 92 126`;

export function Frames({ flow }: { readonly flow: Flow }) {
  return (
    <footer className="s2-frames" aria-label="Frames">
      <div>
        <IconButton icon="back" label="Previous frame" keys="←" disabled={flow.frame === FIRST} onClick={() => flow.setFrame(flow.frame - 1)} />
        <output>{frameTime(flow.frame)}</output>
        <IconButton icon="next" label="Next frame" keys="→" disabled={flow.frame === LAST} onClick={() => flow.setFrame(flow.frame + 1)} />
        <span>0:00</span>
        <div className="s2-clip" role="img" aria-label="The whole video, with the passes found">
          <i className="s2-clip__here" style={{ left: share(FIRST), width: share(LAST - FIRST) }} />
          {touches.map((t) => <i key={t.n} className="s2-clip__touch" data-tip={`${t.what}, ${t.time}`} style={{ left: share(t.n) }} />)}
          <b style={{ left: share(flow.frame) }} />
        </div>
        <span>{frameTime(VIDEO_FRAMES).slice(0, 4)}</span>
      </div>
      <ol>
        {frames.map((f) => (
          <li key={f.n}>
            <button type="button" aria-label={`Frame ${f.n}`} aria-pressed={f.n === flow.frame} data-chosen={f.n === CHOSEN_FRAME || undefined} onClick={() => flow.setFrame(f.n)}>
              <svg viewBox={viewOf(f.n)} preserveAspectRatio="xMidYMid slice" aria-hidden="true"><image href={f.url} width={1280} height={720} /></svg>
              <span>{f.n === CHOSEN_FRAME ? 'Pass' : `${f.n < CHOSEN_FRAME ? '−' : '+'}${Math.abs(f.n - CHOSEN_FRAME)}`}</span>
            </button>
          </li>
        ))}
      </ol>
    </footer>
  );
}
