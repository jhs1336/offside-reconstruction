import type { Landmark, PitchLine } from './calibration-api';
import {
  groupLandmarks,
  groupLines,
  OVERLAY_LAYERS,
  type EditorMode,
  type ManualTool,
  type OverlayLayer,
} from './calibration';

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
  /** Manual only: click points, or draw lines over painted lines. */
  readonly tool?: ManualTool;
  readonly onToolChange?: (tool: ManualTool) => void;
  readonly lines?: readonly PitchLine[];
  readonly activeLine?: PitchLine | null;
  readonly drawnLines?: ReadonlySet<string>;
  readonly onSelectLine?: (lineId: string | null) => void;
  readonly onRemoveActiveLine?: () => void;
  /** True once the first end of a line has been clicked. */
  readonly lineStarted?: boolean;
}

function lineInstruction(
  mode: EditorMode,
  active: PitchLine | null,
  drawn: ReadonlySet<string>,
  started: boolean,
): string {
  if (active === null) return 'Choose a line.';
  if (started) return `Click the other end of the ${active.name.toLowerCase()}. Press Escape to start again.`;
  if (mode === 'automatic') {
    return (
      `Click two points along where the ${active.name.toLowerCase()} really runs on the frame, as far apart as you can see it` +
      (drawn.has(active.id) ? ' (this replaces your line).' : '; the pitch is refitted through your line.') +
      ' Its corners need not be in view: only where it runs counts.'
    );
  }
  return (
    `Click two points along the ${active.name.toLowerCase()} on the frame, as far apart as you can see it` +
    (drawn.has(active.id) ? ' (this replaces its drawing).' : '.') +
    ' Where the drawing starts and stops does not matter, only where it runs; a line counts like a point.'
  );
}

function instruction(mode: EditorMode, active: Landmark | null, placed: ReadonlyMap<string, number>): string {
  if (active === null) {
    return mode === 'automatic'
      ? 'To correct a line, choose a landmark on it here or on the pitch diagram, then click where that landmark really is on the frame; or choose Draw lines and draw over where the painted line really runs.'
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
  tool = 'points',
  onToolChange,
  lines = [],
  activeLine = null,
  drawnLines = new Set<string>(),
  onSelectLine,
  onRemoveActiveLine,
  lineStarted = false,
}: CalibrationControlsProps) {
  const automatic = mode === 'automatic';
  const drawing = tool === 'lines';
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
      {onToolChange && lines.length > 0 ? (
        <div className="calibration-tool" role="radiogroup" aria-label={automatic ? 'Correction tool' : 'Manual tool'}>
          <label>
            <input
              type="radio"
              name="calibration-tool"
              checked={tool === 'points'}
              onChange={() => onToolChange('points')}
            />
            Click points
          </label>
          <label>
            <input
              type="radio"
              name="calibration-tool"
              checked={tool === 'lines'}
              onChange={() => onToolChange('lines')}
            />
            Draw lines
          </label>
        </div>
      ) : null}
      {drawing ? (
        <label className="calibration__picker">
          Line
          <select value={activeLine?.id ?? ''} onChange={(event) => onSelectLine?.(event.target.value || null)}>
            {groupLines(lines).map(([group, items]) => (
              <optgroup key={group} label={group}>
                {items.map((l) => (
                  <option key={l.id} value={l.id}>
                    {drawnLines.has(l.id) ? `✓ ${l.name}` : l.name}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
      ) : null}
      {drawing ? null : (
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
      )}
      <p className="frame-panel__note" aria-live="polite">
        {drawing ? lineInstruction(mode, activeLine, drawnLines, lineStarted) : instruction(mode, active, placed)}
      </p>
      {!drawing && active?.approximate ? (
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
        {drawing ? (
          <button
            type="button"
            disabled={activeLine === null || !drawnLines.has(activeLine.id)}
            onClick={onRemoveActiveLine}
          >
            Remove this line
          </button>
        ) : (
          <button
            type="button"
            disabled={active === null || !placed.has(active.id)}
            onClick={onRemoveActive}
          >
            Remove this point
          </button>
        )}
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
