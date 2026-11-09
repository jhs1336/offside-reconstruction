import { MAX_LABEL, MAX_NOTE, MAX_POINTS, type AnnotationDraft } from './annotations';

interface AnnotationEditorProps {
  readonly draft: AnnotationDraft;
  readonly onChange: (draft: AnnotationDraft) => void;
  /** True while clicks on the frame add points. */
  readonly placing: boolean;
  readonly onPlacingChange: (placing: boolean) => void;
  /** False when the frame on screen is not the confirmed frame. */
  readonly canPlace: boolean;
}

/** Notes and labelled points for the confirmed frame, in source pixels. */
export function AnnotationEditor({
  draft,
  onChange,
  placing,
  onPlacingChange,
  canPlace,
}: AnnotationEditorProps) {
  const full = draft.points.length >= MAX_POINTS;
  const setLabel = (key: string, label: string) =>
    onChange({
      ...draft,
      points: draft.points.map((p) => (p.key === key ? { ...p, label } : p)),
    });
  const remove = (key: string) =>
    onChange({ ...draft, points: draft.points.filter((p) => p.key !== key) });

  return (
    <div className="annotation-editor">
      <label className="annotation-editor__note">
        Note
        <textarea
          value={draft.note}
          maxLength={MAX_NOTE}
          rows={3}
          placeholder="e.g. Through ball from the number 8; attacker on the far side"
          onChange={(event) => onChange({ ...draft, note: event.target.value })}
        />
      </label>
      <div className="frame-panel__row">
        <button
          type="button"
          aria-pressed={placing}
          disabled={!canPlace || (full && !placing)}
          onClick={() => onPlacingChange(!placing)}
        >
          {placing ? 'Stop placing points' : 'Place points on frame'}
        </button>
        <span className="frame-panel__note">
          {draft.points.length} point{draft.points.length === 1 ? '' : 's'}
        </span>
      </div>
      {!canPlace ? (
        <p className="frame-panel__note">Go to the confirmed frame to place points.</p>
      ) : placing ? (
        <p className="frame-panel__note">Click the frame to add a point. Drag still pans.</p>
      ) : null}
      {draft.points.length > 0 ? (
        <ol className="annotation-editor__points">
          {draft.points.map((p, i) => (
            <li key={p.key}>
              <span className="annotation-editor__index">{i + 1}</span>
              <input
                type="text"
                aria-label={`Label for point ${i + 1}`}
                value={p.label}
                maxLength={MAX_LABEL}
                placeholder="label"
                onChange={(event) => setLabel(p.key, event.target.value)}
              />
              <span className="annotation-editor__coords">
                {p.x.toFixed(1)}, {p.y.toFixed(1)}
              </span>
              <button
                type="button"
                aria-label={`Remove point ${i + 1}`}
                onClick={() => remove(p.key)}
              >
                ×
              </button>
            </li>
          ))}
        </ol>
      ) : null}
    </div>
  );
}
