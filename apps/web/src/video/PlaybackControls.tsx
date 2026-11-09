import { PLAYBACK_SPEEDS, formatClock } from './timeline';

interface PlaybackControlsProps {
  readonly playing: boolean;
  readonly position: number;
  readonly count: number;
  /** Frame times in seconds, from PTS. */
  readonly times: readonly number[];
  readonly speed: number;
  readonly onTogglePlay: () => void;
  readonly onStep: (delta: number) => void;
  readonly onSeek: (position: number) => void;
  readonly onSpeedChange: (speed: number) => void;
}

/** Play/pause, one-frame steps, timeline scrubbing and playback speed. */
export function PlaybackControls({
  playing,
  position,
  count,
  times,
  speed,
  onTogglePlay,
  onStep,
  onSeek,
  onSpeedChange,
}: PlaybackControlsProps) {
  const last = count - 1;
  return (
    <div className="playback" role="group" aria-label="Playback">
      <div className="playback__buttons">
        <button
          type="button"
          aria-label="Previous frame"
          disabled={position <= 0}
          onClick={() => onStep(-1)}
        >
          ◀ 1
        </button>
        <button type="button" className="playback__play" onClick={onTogglePlay}>
          {playing ? 'Pause' : 'Play'}
        </button>
        <button
          type="button"
          aria-label="Next frame"
          disabled={position >= last}
          onClick={() => onStep(1)}
        >
          1 ▶
        </button>
        <label className="playback__speed">
          Speed
          <select
            value={speed}
            onChange={(event) => onSpeedChange(Number(event.target.value))}
          >
            {PLAYBACK_SPEEDS.map((s) => (
              <option key={s} value={s}>
                {s}×
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="playback__timeline">
        <span className="playback__clock">{formatClock(times[position] ?? 0)}</span>
        {/* The slider moves by decoded frame, not by fixed time steps. */}
        <input
          type="range"
          aria-label="Timeline"
          min={0}
          max={Math.max(last, 0)}
          step={1}
          value={position}
          aria-valuetext={`Frame ${position + 1} of ${count}, ${formatClock(times[position] ?? 0)}`}
          onChange={(event) => onSeek(Number(event.target.value))}
        />
        <span className="playback__clock">{formatClock(times[last] ?? 0)}</span>
      </div>
    </div>
  );
}
