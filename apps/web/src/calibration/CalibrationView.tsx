import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiError } from '../video/api';
import { IncidentList } from '../video/IncidentList';
import { getIncident, type IncidentRecord } from '../video/incidents-api';
import { CalibrationEditor } from './CalibrationEditor';
import {
  getAutomaticStatus,
  getCalibration,
  getPitchTemplate,
  warmUpAutomatic,
  type AutomaticCalibrationStatus,
  type CalibrationRecord,
  type PitchTemplate,
} from './calibration-api';
import '../video/video.css';
import './calibration.css';

interface Opened {
  readonly incident: IncidentRecord;
  readonly stored: CalibrationRecord | null;
  /** Whether "Calibrate automatically" was ticked when it was opened. */
  readonly automatic: boolean;
}

/** The automatic calibration's status, or null when it cannot be read. */
function readStatus(signal?: AbortSignal): Promise<AutomaticCalibrationStatus | null> {
  return getAutomaticStatus(signal).catch(() => null);
}

interface AutomaticOptionProps {
  readonly checked: boolean;
  readonly onChange: (checked: boolean) => void;
  readonly status: AutomaticCalibrationStatus | null;
}

/** The "Calibrate automatically" choice, ticked by default. */
export function AutomaticOption({ checked, onChange, status }: AutomaticOptionProps) {
  const unavailable = status !== null && !status.available;
  return (
    <div className="frame-panel calibration-auto">
      <label className="calibration-auto__option">
        <input
          type="checkbox"
          checked={checked && !unavailable}
          disabled={unavailable}
          onChange={(event) => onChange(event.target.checked)}
        />
        <span>
          Calibrate automatically <span className="calibration-auto__badge">Recommended</span>
        </span>
      </label>
      <p className="calibration-auto__hint">
        Finds the pitch lines in the frame for you, so you do not have to click them. You can still
        adjust the result by hand afterwards.
      </p>
      {unavailable && status.message ? (
        <p className="frame-tool__error" role="note">
          {status.message}
        </p>
      ) : null}
    </div>
  );
}

/**
 * Pitch calibration for a stored incident frame: automatic, with the user
 * able to correct it, or manual. The frame and the pitch diagram sit side by
 * side; the calibration is refitted after every change.
 */
export function CalibrationView({ active = true }: { readonly active?: boolean }) {
  const [template, setTemplate] = useState<PitchTemplate | null>(null);
  const [opened, setOpened] = useState<Opened | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [automatic, setAutomatic] = useState(true);
  const [status, setStatus] = useState<AutomaticCalibrationStatus | null>(null);
  const generation = useRef(0);

  // Read whether the model is installed, and start loading it so the first
  // incident does not wait for it. If the status cannot be read, the option
  // stays on and a failed calibration explains itself.
  const gotStatus = useCallback((s: AutomaticCalibrationStatus | null) => {
    if (s === null) return;
    setStatus(s);
    if (s.available) warmUpAutomatic().catch(() => undefined);
  }, []);

  // Both are read again on opening an incident if this fails, e.g. when the
  // page loaded before the backend had started.
  useEffect(() => {
    const controller = new AbortController();
    getPitchTemplate(controller.signal).then(setTemplate, (err: unknown) => {
      if (!controller.signal.aborted) setError(err instanceof Error ? err.message : String(err));
    });
    readStatus(controller.signal).then(gotStatus);
    return () => controller.abort();
  }, [gotStatus]);

  const available = status?.available ?? true;

  const open = useCallback(
    async (incidentId: string) => {
      generation.current += 1;
      const mine = generation.current;
      setLoading(true);
      setError(null);
      try {
        const [incident, stored, pitch, s] = await Promise.all([
          getIncident(incidentId),
          getCalibration(incidentId).catch((err: unknown) => {
            if (err instanceof ApiError && err.status === 404) return null;
            throw err;
          }),
          template ?? getPitchTemplate(),
          status ?? readStatus(),
        ]);
        if (mine !== generation.current) return;
        setTemplate(pitch);
        if (status === null) gotStatus(s);
        setOpened({ incident, stored, automatic: automatic && (s?.available ?? true) });
      } catch (err) {
        if (mine === generation.current) setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (mine === generation.current) setLoading(false);
      }
    },
    [automatic, template, status, gotStatus],
  );

  return (
    <section className="frame-tool" aria-label="Pitch calibration">
      <header className="frame-tool__header">
        <h1>Pitch calibration</h1>
        <p className="frame-tool__hint">
          Choose a stored incident. With automatic calibration the pitch lines are found for you to
          check; manually, you match points on the frame to landmarks on the pitch.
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
            automatic={opened.automatic}
            automaticAvailable={available}
          />
        ) : null}
        <aside className="calibration-layout__incidents">
          <AutomaticOption checked={automatic} onChange={setAutomatic} status={status} />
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
