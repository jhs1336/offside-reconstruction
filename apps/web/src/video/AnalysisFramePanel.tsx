import { describeChoice, sameFrame, type FrameChoice } from './timeline';

interface AnalysisFramePanelProps {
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

/** Select a frame, confirm it as the analysis frame, and inspect its neighbours. */
export function AnalysisFramePanel({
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
}: AnalysisFramePanelProps) {
  const alreadyConfirmed = sameFrame(selected, confirmed);
  return (
    <section className="frame-panel" aria-label="Analysis frame">
      <h2>Analysis frame</h2>
      <button type="button" disabled={!canSelect} onClick={onSelect}>
        Select this frame
      </button>
      <dl className="frame-panel__facts">
        <dt>Selected</dt>
        <dd>{selected ? describeChoice(selected) : 'None'}</dd>
        <dt>Confirmed</dt>
        <dd>{confirmed ? describeChoice(confirmed) : 'None'}</dd>
      </dl>
      <div className="frame-panel__row">
        <button
          type="button"
          className="frame-panel__primary"
          disabled={selected === null || alreadyConfirmed}
          onClick={onConfirm}
        >
          Confirm as analysis frame
        </button>
        <button type="button" disabled={selected === null} onClick={onJumpToSelected}>
          Go to selected
        </button>
      </div>
      {confirmed && selected && !alreadyConfirmed ? (
        <p className="frame-panel__note">The selected frame differs from the confirmed one.</p>
      ) : null}
      {confirmed ? (
        <p className="frame-panel__note" role="status">
          Confirmed analysis frame: {describeChoice(confirmed)}. Held in memory only; it is not
          saved and is lost on reload.
        </p>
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
