import type { Landmark } from './calibration-api';
import { groupLandmarks } from './calibration';

interface CalibrationControlsProps {
  readonly landmarks: readonly Landmark[];
  readonly active: Landmark | null;
  readonly placed: ReadonlyMap<string, number>;
  readonly onSelect: (landmarkId: string | null) => void;
  readonly showOverlay: boolean;
  readonly onShowOverlayChange: (show: boolean) => void;
  readonly onRemoveActive: () => void;
  readonly onClear: () => void;
  readonly onRevert: () => void;
  readonly onSave: () => void;
  readonly canClear: boolean;
  readonly canRevert: boolean;
  readonly canSave: boolean;
  readonly saving: boolean;
  readonly saveMessage: string | null;
  readonly saveError: string | null;
}

/** Landmark choice, point editing and saving for the calibration view. */
export function CalibrationControls({
  landmarks,
  active,
  placed,
  onSelect,
  showOverlay,
  onShowOverlayChange,
  onRemoveActive,
  onClear,
  onRevert,
  onSave,
  canClear,
  canRevert,
  canSave,
  saving,
  saveMessage,
  saveError,
}: CalibrationControlsProps) {
  return (
    <div className="frame-panel calibration__controls">
      <label className="calibration__picker">
        Landmark
        <select value={active?.id ?? ''} onChange={(event) => onSelect(event.target.value || null)}>
          {groupLandmarks(landmarks).map(([group, items]) => (
            <optgroup key={group} label={group}>
              {items.map((l) => (
                <option key={l.id} value={l.id}>
                  {placed.has(l.id) ? `✓ ${l.name}` : l.name}
                </option>
              ))}
            </optgroup>
          ))}
        </select>
      </label>
      <p className="frame-panel__note" aria-live="polite">
        {active === null
          ? 'Choose a landmark.'
          : `Click the ${active.name.toLowerCase()} on the frame` +
            (placed.has(active.id) ? ' to move its point.' : '.') +
            ` Pitch position (${active.x.toFixed(2)}, ${active.z.toFixed(2)}) m.`}
      </p>
      {active?.approximate ? (
        <p className="calibration__approximate" role="note">
          Not recommended: no line crosses the circle here, so this point has to be judged by eye
          and is hard to place accurately. Use intersections such as the halfway line with the
          touchlines or with the centre circle where you can, and check the fitted pitch lines
          afterwards.
        </p>
      ) : null}
      <div className="frame-panel__row">
        <label>
          <input
            type="checkbox"
            checked={showOverlay}
            onChange={(event) => onShowOverlayChange(event.target.checked)}
          />
          Show fitted pitch lines
        </label>
        <button
          type="button"
          disabled={active === null || !placed.has(active.id)}
          onClick={onRemoveActive}
        >
          Remove this point
        </button>
        <button type="button" disabled={!canClear} onClick={onClear}>
          Clear all
        </button>
        <button type="button" disabled={!canRevert} onClick={onRevert}>
          Revert to saved
        </button>
        <button type="button" className="frame-panel__primary" disabled={!canSave} onClick={onSave}>
          {saving ? 'Saving…' : 'Save calibration'}
        </button>
      </div>
      {saveMessage ? (
        <p className="frame-panel__note" role="status">
          {saveMessage}
        </p>
      ) : null}
      {saveError ? (
        <p className="frame-tool__error" role="alert">
          {saveError}
        </p>
      ) : null}
      <p className="frame-tool__hint">
        Scroll to zoom and drag to pan for precise clicks. After a new point is placed, the next
        unplaced point in the same group is selected. Moving a point that is already placed keeps it
        selected, so it can be adjusted again. Dashed landmarks on the diagram are approximate.
      </p>
    </div>
  );
}
