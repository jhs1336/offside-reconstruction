import { describeChoice, sameFrame, type FrameChoice } from './timeline';

interface ManualFramePanelProps {
  readonly canSelect: boolean;
  readonly selected: FrameChoice | null;
  readonly confirmed: FrameChoice | null;
  readonly contactMode: boolean;
  readonly contactRadius: number;
  readonly onSelect: () => void;
  readonly onConfirm: () => void;
  readonly onJumpToSelected: () => void;
  readonly onContactModeChange: (on: boolean) => void;
  readonly onContactRadiusChange: (radius: number) => void;
}

const RADII = [1, 2, 3, 4, 5];

/** Manual selection: pause on a frame, select it, check its neighbours, and confirm it. */
export function ManualFramePanel({
  canSelect,
  selected,
  confirmed,
  contactMode,
  contactRadius,
  onSelect,
  onConfirm,
  onJumpToSelected,
  onContactModeChange,
  onContactRadiusChange,
}: ManualFramePanelProps) {
  const alreadyConfirmed = sameFrame(selected, confirmed);
  return (
    <section className="frame-panel" aria-label="Manual selection">
      <h2>Manual selection</h2>
      <p className="frame-panel__note">
        Pause on the frame where the passer touches the ball, select it, check the frames either side, and confirm
        it.
      </p>
      <div className="frame-panel__row">
        <button type="button" disabled={!canSelect} onClick={onSelect}>
          Select this frame
        </button>
        <button type="button" disabled={selected === null} onClick={onJumpToSelected}>
          Go to selected
        </button>
      </div>
      <dl className="frame-panel__facts">
        <dt>Selected</dt>
        <dd>{selected ? describeChoice(selected) : 'None'}</dd>
      </dl>
      <button
        type="button"
        className="frame-panel__primary"
        disabled={selected === null || alreadyConfirmed}
        onClick={onConfirm}
      >
        {alreadyConfirmed ? 'Confirmed' : 'Confirm as analysis frame'}
      </button>
      {confirmed && selected && !alreadyConfirmed ? (
        <p className="frame-panel__note">The selected frame differs from the confirmed one.</p>
      ) : null}

      <h3>Contact-frame inspection</h3>
      <div className="frame-panel__row">
        <button
          type="button"
          aria-pressed={contactMode}
          disabled={selected === null}
          onClick={() => onContactModeChange(!contactMode)}
        >
          {contactMode ? 'Hide neighbouring frames' : 'Show neighbouring frames'}
        </button>
        <label>
          Each side
          <select
            value={contactRadius}
            onChange={(event) => onContactRadiusChange(Number(event.target.value))}
          >
            {RADII.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
        </label>
      </div>
    </section>
  );
}
