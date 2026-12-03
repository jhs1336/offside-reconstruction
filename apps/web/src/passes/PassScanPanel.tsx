import { useState } from 'react';
import { formatClock, type Timeline } from '../video/timeline';
import {
  actionLabel,
  formatDuration,
  isActive,
  PART_LABEL,
  visibleTouches,
  type TouchRecord,
} from './pass-scan-api';
import type { PassScans } from './use-pass-scans';
import './passes.css';

/** Seconds per frame a scan takes, roughly: the ball detector on every frame, the players around each break. */
const SECONDS_PER_FRAME = 0.3;

interface PassScanPanelProps {
  readonly scans: PassScans;
  readonly timeline: Timeline;
  readonly position: number;
  /** The touch the user is looking at, if any. */
  readonly chosenId: string | null;
  readonly onChoose: (touch: TouchRecord) => void;
}

function touchLabel(t: TouchRecord): string {
  const part = t.part !== null ? (PART_LABEL[t.part] ?? t.part) : 'nobody seen';
  const speed = t.speed_out_ms !== null ? ` · ${Math.round(t.speed_out_ms)} m/s` : '';
  const what = t.action ? actionLabel(t.action) : t.kind === 'pass' ? 'Pass' : 'Touch';
  return `${what} · ${part}${speed}`;
}

/**
 * Find passes: scan the whole video, or a stretch of it, for every touch of
 * the ball, then step through one and create the incident at the frame
 * you choose. Every touch found is listed in time order; the ones the
 * system is less sure of are hidden until asked for.
 */
export function PassScanPanel({ scans, timeline, position, chosenId, onChoose }: PassScanPanelProps) {
  const [whole, setWhole] = useState(false);
  const [start, setStart] = useState<number | null>(null);
  const [end, setEnd] = useState<number | null>(null);
  const [players, setPlayers] = useState(true);
  const [passesOnly, setPassesOnly] = useState(false);
  const [lowConfidence, setLowConfidence] = useState(false);
  const count = timeline.pts.length;

  const first = whole ? 0 : start;
  const last = whole ? count - 1 : end;
  const valid = first !== null && last !== null && last - first >= 10;
  const frames = valid ? last - first + 1 : 0;
  const status = scans.status;
  const summary = status?.scan ?? null;
  const running = summary !== null && isActive(summary.state);
  const touches = status !== null ? visibleTouches(status.touches, { passesOnly, lowConfidence }) : [];
  const hidden =
    status !== null
      ? visibleTouches(status.touches, { passesOnly, lowConfidence: true }).length -
        visibleTouches(status.touches, { passesOnly, lowConfidence: false }).length
      : 0;

  const scan = () => {
    if (!valid || first === null || last === null) return;
    void scans.start(
      whole ? { players } : { start_pts: timeline.pts[first], end_pts: timeline.pts[last], players },
    );
  };

  return (
    <section className="frame-panel pass-scan" aria-label="Find passes">
      <h2>Find passes</h2>
      <div className="pass-scan__range" role="group" aria-label="What to scan">
        <label className="frame-panel__row">
          <input type="radio" checked={!whole} onChange={() => setWhole(false)} />
          From
          <button type="button" onClick={() => setStart(position)} disabled={whole}>
            {start !== null ? formatClock(timeline.times[start]) : 'Start here'}
          </button>
          to
          <button type="button" onClick={() => setEnd(position)} disabled={whole}>
            {end !== null ? formatClock(timeline.times[end]) : 'End here'}
          </button>
        </label>
        <label className="frame-panel__row">
          <input type="radio" checked={whole} onChange={() => setWhole(true)} />
          The whole video
        </label>
        <label className="frame-panel__row">
          <input type="checkbox" checked={players} onChange={(event) => setPlayers(event.target.checked)} />
          Look at the players’ feet (slower, better)
        </label>
      </div>
      {!whole && start !== null && end !== null && !valid ? (
        <p className="frame-tool__error">The end must be at least ten frames after the start.</p>
      ) : null}
      <button type="button" onClick={scan} disabled={!valid || scans.busy || running}>
        Scan for passes
      </button>
      {valid ? (
        <p className="frame-panel__note">
          {`${frames} frames; about ${formatDuration(frames * SECONDS_PER_FRAME)}. It runs in the background and can be stopped and resumed.`}
        </p>
      ) : (
        <p className="frame-panel__note">Set the start and end on the frames, or scan the whole video.</p>
      )}

      {scans.scans.length > 0 ? (
        <label className="frame-panel__row">
          Scan
          <select value={scans.selectedId ?? ''} onChange={(event) => scans.select(event.target.value || null)}>
            {scans.scans.map((s) => (
              <option key={s.id} value={s.id}>
                {`${s.whole_video ? 'Whole video' : `${formatClock(s.first_time_s ?? 0)}–${formatClock(s.last_time_s ?? 0)}`} · ${s.shown} shown · ${s.state}`}
              </option>
            ))}
          </select>
        </label>
      ) : null}
      {scans.error ? <p className="frame-tool__error">{scans.error}</p> : null}

      {summary !== null ? (
        <div className="pass-scan__status" aria-live="polite">
          <progress value={summary.progress.done_frames} max={Math.max(summary.progress.total_frames, 1)} />
          <p className="frame-panel__note">
            {summary.state === 'done'
              ? `Done: ${summary.touches} touches found, ${summary.shown} likely.`
              : summary.state === 'failed'
                ? `Failed: ${summary.error ?? 'unknown error'}`
                : `${summary.state === 'running' ? 'Scanning' : summary.state === 'stopping' ? 'Stopping' : 'Stopped'}: ${summary.progress.done_frames} of ${summary.progress.total_frames} frames${
                    summary.progress.stage ? ` (${summary.progress.stage} ${summary.progress.stage_done}/${summary.progress.stage_total})` : ''
                  }${summary.progress.remaining_s !== null && running ? `, about ${formatDuration(summary.progress.remaining_s)} left` : ''}.`}
          </p>
          <div className="playback__buttons">
            {running ? (
              <button type="button" onClick={() => void scans.stop()} disabled={scans.busy || summary.state === 'stopping'}>
                Stop
              </button>
            ) : null}
            {!running && summary.state !== 'done' ? (
              <button type="button" onClick={() => void scans.resume()} disabled={scans.busy}>
                Resume
              </button>
            ) : null}
            {!running ? (
              <button type="button" onClick={() => void scans.remove()} disabled={scans.busy}>
                Delete scan
              </button>
            ) : null}
          </div>
          {status !== null && status.record.warnings.length > 0 ? (
            <ul className="frame-panel__warnings">
              {status.record.warnings.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : null}

      {status !== null ? (
        <>
          <div className="pass-scan__filters">
            <label>
              <input type="checkbox" checked={passesOnly} onChange={(event) => setPassesOnly(event.target.checked)} />
              Passes only
            </label>
            <label>
              <input
                type="checkbox"
                checked={lowConfidence}
                onChange={(event) => setLowConfidence(event.target.checked)}
              />
              {`Show less likely${hidden > 0 && !lowConfidence ? ` (${hidden})` : ''}`}
            </label>
          </div>
          {touches.length === 0 ? (
            <p className="frame-panel__note">{running ? 'No touches yet.' : 'No touches to show.'}</p>
          ) : (
            <ol className="pass-scan__list" aria-label="Touches in time order">
              {touches.map((t) => (
                <li key={t.id}>
                  <button
                    type="button"
                    aria-pressed={t.id === chosenId}
                    className={t.shown ? undefined : 'pass-scan__touch--low'}
                    onClick={() => onChoose(t)}
                  >
                    <span className="pass-scan__time">{formatClock(timeline.times[t.frame_index] ?? t.time_s ?? 0)}</span>
                    <span>{touchLabel(t)}</span>
                    <span className="pass-scan__confidence">{`${Math.round(t.confidence * 100)}%`}</span>
                  </button>
                </li>
              ))}
            </ol>
          )}
          <p className="frame-panel__note">
            A touch is a suggestion: step through its frames, select the contact frame and confirm it to make the
            incident.
          </p>
        </>
      ) : null}
    </section>
  );
}
