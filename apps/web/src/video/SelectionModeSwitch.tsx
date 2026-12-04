import { useState } from 'react';
import type { SelectionMode } from './selection-method';

interface SelectionModeSwitchProps {
  readonly mode: SelectionMode;
  readonly onChange: (mode: SelectionMode) => void;
  /** A confirmed frame is not stored yet: switching would discard it, so ask first. */
  readonly unsaved: boolean;
}

const MODES: readonly { mode: SelectionMode; title: string; description: string }[] = [
  {
    mode: 'manual',
    title: 'Manual selection',
    description: 'Pause the video and choose the exact frame yourself.',
  },
  {
    mode: 'automatic',
    title: 'Automatic detection',
    description: 'The system finds candidate passes and recommends the contact frame for you to confirm.',
  },
];

/** Choose how the analysis frame is found. Each way keeps its own tools; the frame is confirmed and saved alike. */
export function SelectionModeSwitch({ mode, onChange, unsaved }: SelectionModeSwitchProps) {
  const [pending, setPending] = useState<SelectionMode | null>(null);
  const choose = (next: SelectionMode) => {
    if (next === mode) return;
    if (unsaved) setPending(next);
    else onChange(next);
  };
  return (
    <section className="selection-mode" aria-label="How to choose the analysis frame">
      <div className="selection-mode__options" role="radiogroup" aria-label="Analysis frame selection">
        {MODES.map((m) => (
          <button
            key={m.mode}
            type="button"
            role="radio"
            aria-checked={m.mode === mode}
            className="selection-mode__option"
            onClick={() => choose(m.mode)}
          >
            <span className="selection-mode__title">{m.title}</span>
            <span className="selection-mode__description">{m.description}</span>
          </button>
        ))}
      </div>
      {pending !== null ? (
        <div className="selection-mode__confirm" role="alertdialog" aria-label="Discard the unsaved frame?">
          <p>The confirmed frame is not saved as an incident yet. Switching discards it and its annotations.</p>
          <div className="frame-panel__row">
            <button
              type="button"
              onClick={() => {
                setPending(null);
                onChange(pending);
              }}
            >
              Switch and discard
            </button>
            <button type="button" className="frame-panel__primary" onClick={() => setPending(null)}>
              Keep working
            </button>
          </div>
        </div>
      ) : null}
    </section>
  );
}
