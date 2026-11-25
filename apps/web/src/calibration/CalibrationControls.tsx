import type { Landmark } from './calibration-api';
import { groupLandmarks, OVERLAY_LAYERS, type EditorMode, type OverlayLayer } from './calibration';

interface CalibrationControlsProps {
  readonly mode: EditorMode;
  /** Switch between automatic and manual calibration. */
  readonly onModeChange: (mode: EditorMode) => void;
  /** False when the automatic calibration cannot run on this machine. */
  readonly automaticAvailable: boolean;
  readonly landmarks: readonly Landmark[];
  readonly active: Landmark | null;
  readonly placed: ReadonlyMap<string, number>;
  readonly onSelect: (landmarkId: string | null) => void;
  /** Which overlay layers are drawn on the frame. */
  readonly layers: ReadonlySet<OverlayLayer>;
  readonly onLayersChange: (layers: ReadonlySet<OverlayLayer>) => void;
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

function instruction(mode: EditorMode, active: Landmark | null, placed: ReadonlyMap<string, number>): string {
  if (active === null) {
    return mode === 'automatic'
      ? 'To correct a line, choose a landmark on it here or on the pitch diagram, then click where that landmark really is on the frame.'
      : 'Choose a landmark.';
  }
  const where =
    (active.y ?? 0) > 0
      ? ` Pitch position (${active.x.toFixed(2)}, ${active.z.toFixed(2)}) m, ${(active.y ?? 0).toFixed(2)} m up: it fixes the camera, not the pitch lines.`
      : ` Pitch position (${active.x.toFixed(2)}, ${active.z.toFixed(2)}) m.`;
  if (mode === 'automatic') {
    return (
      `Click where the ${active.name.toLowerCase()} really is on the frame` +
      (placed.has(active.id) ? ' to move your correction.' : '; the pitch is refitted through your point.') +
      where
    );
  }
  return (
    `Click the ${active.name.toLowerCase()} on the frame` +
    (placed.has(active.id) ? ' to move its point.' : '.') +
    where
  );
}

/** Method choice, landmark choice, point editing and saving for the calibration view. */
export function CalibrationControls({
  mode,
  onModeChange,
  automaticAvailable,
  landmarks,
  active,
  placed,
  onSelect,
  layers,
  onLayersChange,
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
  const automatic = mode === 'automatic';
  return (
    <div className="frame-panel calibration__controls">
      <div className="frame-panel__row calibration__method">
        <span>
          <strong>{automatic ? 'Automatic calibration' : 'Manual calibration'}</strong>
          {automatic ? ' with your corrections' : null}
        </span>
        {automatic ? (
          <button type="button" onClick={() => onModeChange('manual')}>
            Calibrate manually instead
          </button>
        ) : (
          <button
            type="button"
            disabled={!automaticAvailable}
            title={automaticAvailable ? undefined : 'The automatic calibration model is not installed.'}
            onClick={() => onModeChange('automatic')}
          >
            Calibrate automatically
          </button>
        )}
      </div>
      <label className="calibration__picker">
        {automatic ? 'Landmark to correct' : 'Landmark'}
        <select value={active?.id ?? ''} onChange={(event) => onSelect(event.target.value || null)}>
          {automatic ? <option value="">None (look, do not correct)</option> : null}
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
        {instruction(mode, active, placed)}
      </p>
      {active?.approximate ? (
        <p className="calibration__approximate" role="note">
          Not recommended: no line crosses the circle here, so this point has to be judged by eye
          and is hard to place accurately. Use intersections such as the halfway line with the
          touchlines or with the centre circle where you can, and check the fitted pitch lines
          afterwards.
        </p>
      ) : null}
      <fieldset className="calibration-layers">
        <legend>Show on the frame</legend>
        {OVERLAY_LAYERS.map((layer) => (
          <label key={layer.id} title={layer.hint}>
            <input
              type="checkbox"
              checked={layers.has(layer.id)}
              onChange={(event) => {
                const next = new Set(layers);
                if (event.target.checked) next.add(layer.id);
                else next.delete(layer.id);
                onLayersChange(next);
              }}
            />
            {layer.label}
          </label>
        ))}
      </fieldset>
      <div className="frame-panel__row">
        <button
          type="button"
          disabled={active === null || !placed.has(active.id)}
          onClick={onRemoveActive}
        >
          Remove this point
        </button>
        <button type="button" disabled={!canClear} onClick={onClear}>
          {automatic ? 'Remove all corrections' : 'Clear all'}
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
        Scroll to zoom and drag to pan for precise clicks.{' '}
        {automatic
          ? 'Rings on the frame show where the calibration puts each landmark; a short red line joins each of your points to it.'
          : 'After a new point is placed, the next unplaced point in the same group is selected. Moving a point that is already placed keeps it selected, so it can be adjusted again.'}{' '}
        Dashed landmarks on the diagram are approximate.
      </p>
    </div>
  );
}
