import { useEffect, useState } from 'react';
import { listIncidents, type IncidentSummary } from './incidents-api';
import { formatClock } from './timeline';

interface IncidentListProps {
  /** The list reloads each time the view becomes active. */
  readonly active: boolean;
  readonly selectedId: string | null;
  readonly onOpen: (incidentId: string) => void;
}

/** Stored incidents, newest first. */
export function IncidentList({ active, selectedId, onOpen }: IncidentListProps) {
  const [items, setItems] = useState<IncidentSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);

  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    listIncidents(controller.signal).then(
      (list) => {
        setItems(list);
        setError(null);
      },
      (err: unknown) => {
        if (!controller.signal.aborted) setError(err instanceof Error ? err.message : String(err));
      },
    );
    return () => controller.abort();
  }, [active, reload]);

  return (
    <section className="frame-panel" aria-label="Stored incidents">
      <div className="frame-panel__row incident-list__header">
        <h2>Incidents</h2>
        <button type="button" onClick={() => setReload((n) => n + 1)}>
          Refresh
        </button>
      </div>
      {error ? <p className="frame-tool__error">{error}</p> : null}
      {items === null ? (
        error ? null : <p className="frame-panel__note">Loading…</p>
      ) : items.length === 0 ? (
        <p className="frame-panel__note">
          No incidents stored yet. Confirm a frame in Frame selection and save it.
        </p>
      ) : (
        <ul className="incident-list">
          {items.map((item) => (
            <li key={item.id}>
              <button
                type="button"
                className="incident-list__item"
                aria-current={item.id === selectedId ? 'true' : undefined}
                onClick={() => onOpen(item.id)}
              >
                <span className="incident-list__file">{item.file_name}</span>
                <span>
                  {formatClock(item.time_s)} · frame index {item.frame_index} · PTS {item.pts}
                </span>
                {item.note_preview ? (
                  <span className="incident-list__note">{item.note_preview}</span>
                ) : null}
                <span className="incident-list__meta">
                  {new Date(item.created_at).toLocaleString()} · {item.point_count} point
                  {item.point_count === 1 ? '' : 's'} ·{' '}
                  {item.selection_method === 'automatic_candidate_confirmed' ? 'automatic detection' : 'manual selection'}
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
