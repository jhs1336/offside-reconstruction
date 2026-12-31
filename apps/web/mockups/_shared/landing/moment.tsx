/** The call that visitors work through themselves (`beyond`): its frames, one of which is the pass. */
import { CHOSEN_FRAME, ball, frames, frameUrl } from '../data';
import './parts.css';

export const FIRST = frames[0].n;
export const LAST = frames[frames.length - 1].n;
/** Frames from the pass: 0 is right, and so is one late, while they still touch. */
export const offBy = (frame: number) => frame - CHOSEN_FRAME;
export const isPass = (frame: number) => offBy(frame) === 0 || offBy(frame) === 1;
export { CHOSEN_FRAME };

/** One frame of the clip, with the passer's boot shown larger in the corner. */
export function Moment({ frame }: { readonly frame: number }) {
  const [x, y] = ball.image;
  return (
    <div className="moment">
      <img src={frameUrl(frame)} alt={`Frame ${frame - FIRST + 1} of the clip`} />
      <div className="moment__near" aria-hidden="true">
        <svg viewBox={`${x - 84} ${y - 72} 164 123`}><image href={frameUrl(frame)} width="1280" height="720" /></svg>
      </div>
    </div>
  );
}

/** The slider over the clip, and a button for one frame either way. */
export const Scrub = ({ frame, onFrame }: { readonly frame: number; readonly onFrame: (n: number) => void }) => (
  <div className="scrub">
    <label>
      <span>Frame {frame - FIRST + 1} of {frames.length}</span>
      <input type="range" min={FIRST} max={LAST} value={frame} onChange={(e) => onFrame(Number(e.target.value))} />
    </label>
    <div>
      <button type="button" className="button" disabled={frame === FIRST} onClick={() => onFrame(frame - 1)}>Back one</button>
      <button type="button" className="button" disabled={frame === LAST} onClick={() => onFrame(frame + 1)}>On one</button>
    </div>
  </div>
);
