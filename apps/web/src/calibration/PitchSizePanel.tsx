import { useState } from 'react';
import { LENGTH_RANGE, WIDTH_RANGE } from './field-settings-api';
import type { PitchSizeState } from './use-pitch-size';

const parse = (text: string): number | null => (text.trim() === '' ? null : Number(text));
const inRange = (value: number | null, [lo, hi]: readonly [number, number]) =>
  value === null || (Number.isFinite(value) && value >= lo && value <= hi);

interface PitchSizePanelProps {
  readonly state: PitchSizeState;
}

/**
 * The pitch's length and width for the whole video, when known. Left blank,
 * a manual calibration measures each one its points and lines pin down
 * (both touchlines, or a touchline and a box, for the width; both goal
 * lines and a box for the length) and otherwise leaves it unknown. Entered,
 * it is held as given, and an automatic calibration starts from it.
 */
export function PitchSizePanel({ state }: PitchSizePanelProps) {
  // What the user typed; null shows the saved size.
  const [typedLength, setLength] = useState<string | null>(null);
  const [typedWidth, setWidth] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const shown = (value: number | null) => (value === null ? '' : String(value));
  const length = typedLength ?? shown(state.length);
  const width = typedWidth ?? shown(state.width);

  const l = parse(length);
  const w = parse(width);
  const valid = inRange(l, LENGTH_RANGE) && inRange(w, WIDTH_RANGE);
  const dirty = l !== state.length || w !== state.width;

  const save = () => {
    setSaving(true);
    setError(null);
    state.save(l, w).then(
      (saved) => {
        setLength(null);
        setWidth(null);
        const refitted = saved.refitted?.length ?? 0;
        const outdated = saved.outdated?.length ?? 0;
        const parts = [
          l === null && w === null
            ? 'Saved: the size is measured from each calibration where it can be.'
            : 'Saved for this video.',
        ];
        if (refitted > 0) {
          parts.push(`${refitted} manual calibration${refitted === 1 ? ' was' : 's were'} fitted again from ${refitted === 1 ? 'its' : 'their'} points and lines.`);
        }
        if (outdated > 0) {
          parts.push(`${outdated} automatic calibration${outdated === 1 ? ' was' : 's were'} made for another size: calibrate ${outdated === 1 ? 'it' : 'them'} again (${(saved.outdated ?? []).join(', ')}).`);
        }
        setMessage(parts.join(' '));
        setSaving(false);
      },
      (err: unknown) => {
        setError(err instanceof Error ? err.message : String(err));
        setSaving(false);
      },
    );
  };

  return (
    <section className="frame-panel pitch-size" aria-label="Pitch size">
      <h2>Pitch size</h2>
      <p className="frame-panel__note">
        For this video. Leave blank when you do not know it: a manual calibration then measures the width or length
        where your points and lines pin it down (both touchlines, or a touchline and a box, for the width), and
        otherwise leaves it unknown. A size entered here is used as given.
      </p>
      <div className="frame-panel__row pitch-size__fields">
        <label>
          Length (m)
          <input
            type="number"
            inputMode="decimal"
            min={LENGTH_RANGE[0]}
            max={LENGTH_RANGE[1]}
            step={0.1}
            placeholder="unknown"
            value={length}
            disabled={!state.loaded}
            onChange={(event) => {
              setLength(event.target.value);
              setMessage(null);
            }}
          />
        </label>
        <label>
          Width (m)
          <input
            type="number"
            inputMode="decimal"
            min={WIDTH_RANGE[0]}
            max={WIDTH_RANGE[1]}
            step={0.1}
            placeholder="unknown"
            value={width}
            disabled={!state.loaded}
            onChange={(event) => {
              setWidth(event.target.value);
              setMessage(null);
            }}
          />
        </label>
        <button
          type="button"
          className="frame-panel__primary"
          disabled={!dirty || !valid || saving}
          onClick={save}
        >
          {saving ? 'Saving…' : 'Save for this video'}
        </button>
      </div>
      {!valid ? (
        <p className="frame-tool__error" role="alert">
          {`An 11-a-side pitch is ${LENGTH_RANGE[0]}–${LENGTH_RANGE[1]} m long and ${WIDTH_RANGE[0]}–${WIDTH_RANGE[1]} m wide.`}
        </p>
      ) : null}
      {message ? (
        <p className="frame-panel__note" role="status">
          {message}
        </p>
      ) : null}
      {error ? (
        <p className="frame-tool__error" role="alert">
          {error}
        </p>
      ) : null}
    </section>
  );
}
