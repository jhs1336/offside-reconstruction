import {
  MAX_COLOURS,
  MAX_TOLERANCE,
  MIN_CONTRAST,
  MIN_TOLERANCE,
  type SampledColour,
} from './field-settings-api';
import type { LineColoursState } from './use-line-colours';

interface LineColoursPanelProps {
  readonly state: LineColoursState;
  /** True while the next click on the frame picks a colour. */
  readonly picking: boolean;
  readonly onPickingChange: (picking: boolean) => void;
  /** The last colour picked, to warn when it was not on a line. */
  readonly lastSample: SampledColour | null;
  readonly sampleError: string | null;
  /** Show the frame as the detectors see it with the draft colours. */
  readonly preview: boolean;
  readonly onPreviewChange: (preview: boolean) => void;
}

/**
 * Which colours of painted line calibrate, for grounds with several sports'
 * lines. Saved per video: the automatic calibration, the validation of any
 * calibration, and camera tracking then see only lines of these colours,
 * painted white. Off by default.
 */
export function LineColoursPanel({
  state,
  picking,
  onPickingChange,
  lastSample,
  sampleError,
  preview,
  onPreviewChange,
}: LineColoursPanelProps) {
  const { draft, saved } = state;
  const full = draft.colours.length >= MAX_COLOURS;
  return (
    <section className="frame-panel line-colours" aria-label="Line colours">
      <h2>Line colours</h2>
      <label className="line-colours__toggle">
        <input
          type="checkbox"
          checked={draft.enabled}
          disabled={!state.loaded}
          onChange={(event) => state.setEnabled(event.target.checked)}
        />
        Only use lines of chosen colours
      </label>
      <p className="frame-panel__note">
        For grounds with other sports&apos; lines painted on them. The pitch detectors then see only lines of these
        colours. Saved for every incident from this video, and used by automatic calibration, the validation of
        every calibration, and camera tracking. Currently:{' '}
        <strong>{saved === null ? 'every line' : `${saved.colours.length} colour${saved.colours.length === 1 ? '' : 's'}`}</strong>.
      </p>
      {draft.enabled ? (
        <>
          <div className="line-colours__swatches" role="list" aria-label="Chosen colours">
            {draft.colours.length === 0 ? (
              <span className="frame-panel__note">No colours yet: pick one from the frame.</span>
            ) : (
              draft.colours.map((c) => (
                <span key={c} className="line-colours__swatch" role="listitem">
                  <span className="line-colours__chip" style={{ background: c }} aria-hidden="true" />
                  <code>{c}</code>
                  <button type="button" aria-label={`Remove colour ${c}`} onClick={() => state.removeColour(c)}>
                    ×
                  </button>
                </span>
              ))
            )}
          </div>
          <div className="frame-panel__row">
            <button
              type="button"
              aria-pressed={picking}
              disabled={full && !picking}
              title={full ? `At most ${MAX_COLOURS} colours.` : undefined}
              onClick={() => onPickingChange(!picking)}
            >
              {picking ? 'Cancel picking' : 'Pick a line colour from the frame'}
            </button>
          </div>
          {picking ? (
            <p className="frame-panel__note" aria-live="polite">
              Click on a painted line of the colour to keep. Zoom in on thin lines; the click may be a pixel or
              two off.
            </p>
          ) : null}
          {lastSample && lastSample.contrast < MIN_CONTRAST ? (
            <p className="calibration__approximate" role="note">
              The last colour picked ({lastSample.colour}) hardly stands out from the grass, so the click was
              probably not on a line. Remove it and click right on a line.
            </p>
          ) : null}
          {sampleError ? (
            <p className="frame-tool__error" role="alert">
              {sampleError}
            </p>
          ) : null}
          <label className="calibration__picker">
            {`Tolerance: ${draft.tolerance} (how far a pixel's colour may be from a chosen one)`}
            <input
              type="range"
              min={MIN_TOLERANCE}
              max={MAX_TOLERANCE}
              step={1}
              value={draft.tolerance}
              onChange={(event) => state.setTolerance(Number(event.target.value))}
            />
          </label>
          <label className="line-colours__toggle">
            <input
              type="checkbox"
              checked={preview}
              disabled={state.draftFilter === null}
              onChange={(event) => onPreviewChange(event.target.checked)}
            />
            Show the frame as the detectors see it (kept lines in white)
          </label>
        </>
      ) : null}
      <div className="frame-panel__row">
        <button type="button" disabled={!state.dirty} onClick={state.revert}>
          Revert
        </button>
        <button
          type="button"
          className="frame-panel__primary"
          disabled={!state.dirty || state.saving || (draft.enabled && draft.colours.length === 0)}
          onClick={state.save}
        >
          {state.saving ? 'Saving…' : 'Save for this video'}
        </button>
      </div>
      {state.message ? (
        <p className="frame-panel__note" role="status">
          {state.message}
        </p>
      ) : null}
      {state.error ? (
        <p className="frame-tool__error" role="alert">
          {state.error}
        </p>
      ) : null}
    </section>
  );
}
