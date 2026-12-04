import type { ReactNode } from 'react';
import { describeConfirmed, type ConfirmedFrame } from './selection-method';
import { describeChoice } from './timeline';

interface AnalysisFramePanelProps {
  readonly confirmed: ConfirmedFrame | null;
  /** What to do to confirm a frame, shown until one is. */
  readonly emptyHint: string;
  readonly onJumpToConfirmed: () => void;
  /** Editor shown once a frame is confirmed. */
  readonly annotationEditor: ReactNode;
  readonly canSave: boolean;
  readonly saveLabel: string;
  readonly saveMessage: string | null;
  readonly saveError: string | null;
  readonly onSave: () => void;
}

/**
 * The confirmed analysis frame, however it was chosen: how it was chosen,
 * its annotations, and saving it as an incident.
 */
export function AnalysisFramePanel({
  confirmed,
  emptyHint,
  onJumpToConfirmed,
  annotationEditor,
  canSave,
  saveLabel,
  saveMessage,
  saveError,
  onSave,
}: AnalysisFramePanelProps) {
  return (
    <section className="frame-panel" aria-label="Analysis frame">
      <h2>Analysis frame</h2>
      {confirmed === null ? (
        <p className="frame-panel__note">{emptyHint}</p>
      ) : (
        <>
          <dl className="frame-panel__facts">
            <dt>Confirmed</dt>
            <dd>{describeChoice(confirmed.choice)}</dd>
            <dt>Chosen by</dt>
            <dd>{describeConfirmed(confirmed)}</dd>
          </dl>
          <button type="button" onClick={onJumpToConfirmed}>
            Go to confirmed frame
          </button>
          <h3>Annotations</h3>
          {annotationEditor}
          <div className="frame-panel__row">
            <button
              type="button"
              className="frame-panel__primary"
              disabled={!canSave}
              onClick={onSave}
            >
              {saveLabel}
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
        </>
      )}
    </section>
  );
}
