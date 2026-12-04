import { evidenceLabel, type TouchRecord } from './pass-scan-api';

interface RefinementPanelProps {
  readonly touch: TouchRecord;
  /** The frame on screen. */
  readonly current: number;
  /** The frame the incident is confirmed at, if any. */
  readonly confirmed: number | null;
  readonly onShow: (frame: number) => void;
  /** Select and confirm this frame as the incident's. */
  readonly onUse: (frame: number) => void;
}

const percent = (p: number) => `${Math.round(p * 100)}%`;
/** A frame's offset from the most likely one: "●" for itself, "+2", "-1". */
const offsetText = (d: number) => (d === 0 ? '●' : d > 0 ? `+${d}` : String(d));

/**
 * Stage 2 of a suggested touch: every frame of its window with how likely
 * it is the contact frame (a bar each), and the few most likely listed
 * with what each shows, to step through and confirm.
 */
export function RefinementPanel({ touch, current, confirmed, onShow, onUse }: RefinementPanelProps) {
  const r = touch.refinement;
  if (!r) {
    return (
      <section className="refinement" aria-label="Contact frame candidates">
        <p className="frame-panel__note">
          This touch has one suggested frame only (its scan was made before frames were ranked). Scan again to rank
          the frames around it.
        </p>
      </section>
    );
  }
  const peak = Math.max(...r.frames.map((f) => f.probability), 1e-6);
  const byFrame = new Map(r.frames.map((f) => [f.frame_index, f]));
  return (
    <section className="refinement" aria-label="Contact frame candidates">
      <h3>Contact frame candidates</h3>
      <div className="refinement__bars" role="group" aria-label="Probability of each frame">
        {r.frames.map((f) => {
          const classes = ['refinement__bar'];
          if (r.candidates.includes(f.frame_index)) classes.push('refinement__bar--listed');
          if (f.frame_index === current) classes.push('refinement__bar--current');
          return (
            <button
              key={f.frame_index}
              type="button"
              className={classes.join(' ')}
              aria-label={`Frame ${f.frame_index + 1}: ${percent(f.probability)}`}
              aria-current={f.frame_index === current ? 'true' : undefined}
              onClick={() => onShow(f.frame_index)}
            >
              <span className="refinement__fill" style={{ height: `${Math.max((f.probability / peak) * 100, 2)}%` }} />
              <span className="refinement__frame">{offsetText(f.frame_index - touch.frame_index)}</span>
            </button>
          );
        })}
      </div>
      <ol className="refinement__list">
        {r.candidates.map((frame, rank) => {
          const f = byFrame.get(frame);
          if (f === undefined) return null;
          return (
            <li key={frame} className={frame === current ? 'refinement__item--current' : undefined}>
              <span className="refinement__rank">{rank === 0 ? 'Most likely' : `${rank + 1}.`}</span>
              <span className="refinement__what">
                {`Frame ${frame + 1} · ${percent(f.probability)}`}
                <small>{evidenceLabel(f)}</small>
              </span>
              <button type="button" onClick={() => onShow(frame)} disabled={frame === current}>
                Show
              </button>
              <button
                type="button"
                className={rank === 0 ? 'frame-panel__primary' : undefined}
                onClick={() => onUse(frame)}
                disabled={frame === confirmed}
              >
                {frame === confirmed ? 'Confirmed' : 'Use this frame'}
              </button>
            </li>
          );
        })}
      </ol>
      <p className="frame-panel__note">
        {`The frames are ranked by where the ball's path breaks, how near the toucher's foot or head is to the ball, and the action spotter. Found first at frame ${(touch.stage1_frame_index ?? touch.frame_index) + 1}${
          r.weak_detections > 0 ? `; ${r.weak_detections} faint ball detections used` : ''
        }. Check the frames either side before confirming.`}
      </p>
    </section>
  );
}
