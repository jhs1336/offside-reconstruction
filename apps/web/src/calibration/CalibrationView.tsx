import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiError } from '../video/api';
import { IncidentList } from '../video/IncidentList';
import { getIncident, type IncidentRecord } from '../video/incidents-api';
import { CalibrationEditor } from './CalibrationEditor';
import {
  getCalibration,
  getPitchTemplate,
  type CalibrationRecord,
  type PitchTemplate,
} from './calibration-api';
import '../video/video.css';
import './calibration.css';

interface Opened {
  readonly incident: IncidentRecord;
  readonly stored: CalibrationRecord | null;
}

/**
 * Manual pitch calibration for a stored incident frame. The frame and the
 * pitch diagram sit side by side; each clicked image point is matched to a
 * named landmark and the homography is refitted after every change.
 */
export function CalibrationView({ active = true }: { readonly active?: boolean }) {
  const [template, setTemplate] = useState<PitchTemplate | null>(null);
  const [opened, setOpened] = useState<Opened | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const generation = useRef(0);

  useEffect(() => {
    const controller = new AbortController();
    getPitchTemplate(controller.signal).then(setTemplate, (err: unknown) => {
      if (!controller.signal.aborted) setError(err instanceof Error ? err.message : String(err));
    });
    return () => controller.abort();
  }, []);

  const open = useCallback(async (incidentId: string) => {
    generation.current += 1;
    const mine = generation.current;
    setLoading(true);
    setError(null);
    try {
      const [incident, stored] = await Promise.all([
        getIncident(incidentId),
        getCalibration(incidentId).catch((err: unknown) => {
          if (err instanceof ApiError && err.status === 404) return null;
          throw err;
        }),
      ]);
      if (mine === generation.current) setOpened({ incident, stored });
    } catch (err) {
      if (mine === generation.current) setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (mine === generation.current) setLoading(false);
    }
  }, []);

  return (
    <section className="frame-tool" aria-label="Pitch calibration">
      <header className="frame-tool__header">
        <h1>Pitch calibration</h1>
        <p className="frame-tool__hint">
          Match points on the frame to landmarks on the pitch. Four points fit a homography; six
          or more let bad clicks be found and rejected.
        </p>
        {error ? (
          <p className="frame-tool__error" role="alert">
            {error}
          </p>
        ) : null}
      </header>
      {loading ? <p role="status">Opening the incident…</p> : null}
      {!loading && opened === null ? (
        <p className="frame-panel__note">Choose a stored incident to calibrate its frame.</p>
      ) : null}
      {/* Frame and diagram share the top row; the editor's panels and the
          incident list share the row below (see calibration.css). The list
          sits outside the keyed editor so opening an incident keeps it. */}
      <div className="calibration-layout">
        {opened !== null && template !== null ? (
          <CalibrationEditor
            key={opened.incident.id}
            incident={opened.incident}
            template={template}
            stored={opened.stored}
          />
        ) : null}
        <aside className="calibration-layout__incidents">
          <IncidentList
            active={active}
            selectedId={opened?.incident.id ?? null}
            onOpen={(id) => void open(id)}
          />
        </aside>
      </div>
    </section>
  );
}
