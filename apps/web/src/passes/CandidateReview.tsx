import { formatClock, type Timeline } from '../video/timeline';
import { recommendedFrame, touchLabel, touchWindow, type TouchRecord } from './pass-scan-api';
import { RefinementPanel } from './RefinementPanel';

interface CandidateReviewProps {
  readonly touch: TouchRecord;
  readonly timeline: Timeline;
  /** The frame on screen. */
  readonly current: number;
  /** The confirmed frame, when it was confirmed from this touch. */
  readonly confirmed: number | null;
  readonly onShow: (frame: number) => void;
  /** Confirm this frame as the analysis frame, chosen from this touch. */
  readonly onUse: (frame: number) => void;
}

const percent = (p: number) => `${Math.round(p * 100)}%`;
const signed = (d: number) => (d > 0 ? `+${d}` : String(d));

/**
 * Automatic detection, step 2: the touch the user chose, its recommended
 * contact frame and the frames ranked around it. The user confirms one of
 * them, or any frame of its window they stepped to; a frame elsewhere is a
 * manual choice, not this suggestion's.
 */
export function CandidateReview({ touch, timeline, current, confirmed, onShow, onUse }: CandidateReviewProps) {
  const recommended = recommendedFrame(touch);
  const { first, last } = touchWindow(touch);
  const inWindow = current >= first && current <= last;
  const offset = current - recommended;
  const time = timeline.times[touch.frame_index] ?? touch.time_s ?? 0;
  return (
    <section className="frame-panel candidate-review" aria-label="Suggested touch">
      <h2>{`Suggested ${touch.kind === 'pass' ? 'pass' : 'touch'} at ${formatClock(time)}`}</h2>
      <p className="frame-panel__note">{`${touchLabel(touch)} · ${percent(touch.confidence)} likely to be a touch`}</p>
      {touch.refinement ? null : (
        <div className="frame-panel__row candidate-review__recommended">
          <span>{`Recommended contact frame: frame ${recommended + 1}`}</span>
          <button type="button" onClick={() => onShow(recommended)} disabled={current === recommended}>
            Show
          </button>
          <button
            type="button"
            className="frame-panel__primary"
            onClick={() => onUse(recommended)}
            disabled={confirmed === recommended}
          >
            {confirmed === recommended ? 'Confirmed' : 'Use this frame'}
          </button>
        </div>
      )}
      <RefinementPanel touch={touch} current={current} confirmed={confirmed} onShow={onShow} onUse={onUse} />
      <div className="frame-panel__row candidate-review__onscreen" aria-live="polite">
        {inWindow ? (
          <>
            <span>
              {`On screen: frame ${current + 1}${offset === 0 ? ', the recommended one' : `, ${signed(offset)} from the recommended`}`}
            </span>
            <button type="button" onClick={() => onUse(current)} disabled={confirmed === current}>
              {confirmed === current ? 'Confirmed' : 'Use the frame on screen'}
            </button>
          </>
        ) : (
          <>
            <span className="frame-panel__note">
              {`Frame ${current + 1} is outside this suggestion's frames (${first + 1}–${last + 1}). For a frame elsewhere, use Manual selection.`}
            </span>
            <button type="button" onClick={() => onShow(recommended)}>
              Back to the recommended frame
            </button>
          </>
        )}
      </div>
    </section>
  );
}
