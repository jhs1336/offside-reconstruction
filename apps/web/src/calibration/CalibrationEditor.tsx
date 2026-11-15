import { useMemo, useState } from 'react';
import { FrameViewport, type ViewportMarker } from '../video/FrameViewport';
import { incidentFrameUrl, type IncidentRecord } from '../video/incidents-api';
import { roundPixel } from '../video/annotations';
import { CalibrationControls } from './CalibrationControls';
import { CalibrationOverlay } from './CalibrationOverlay';
import { CalibrationResults } from './CalibrationResults';
import { PitchDiagram } from './PitchDiagram';
import {
  saveCalibration,
  type CalibrationPointInput,
  type CalibrationRecord,
  type PitchTemplate,
} from './calibration-api';
import { landmarkAfterPlacing, removePoint, samePoints, upsertPoint } from './calibration';
import { useCalibrationFit } from './use-calibration-fit';
import { useLoadedImage } from './use-loaded-image';

interface CalibrationEditorProps {
  readonly incident: IncidentRecord;
  readonly template: PitchTemplate;
  /** The stored calibration, or null when the incident has none yet. */
  readonly stored: CalibrationRecord | null;
}

/**
 * Match points on one stored incident frame to pitch landmarks: choose a
 * landmark on the diagram or in the list, then click it on the frame.
 * Remount (change `key`) for another incident.
 */
export function CalibrationEditor({ incident, template, stored }: CalibrationEditorProps) {
  const { width, height } = incident.frame_image;
  const initial = useMemo(
    () => (stored?.points ?? []).map(({ landmark_id, u, v }) => ({ landmark_id, u, v })),
    [stored],
  );
  const [points, setPoints] = useState<readonly CalibrationPointInput[]>(initial);
  const [savedPoints, setSavedPoints] = useState<readonly CalibrationPointInput[]>(initial);
  const [activeId, setActiveId] = useState<string | null>(template.landmarks[0]?.id ?? null);
  const [showOverlay, setShowOverlay] = useState(true);
  const [saving, setSaving] = useState(false);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const src = useLoadedImage(incidentFrameUrl(incident.id));
  const { fit, error, pending } = useCalibrationFit(width, height, points);

  const active = template.landmarks.find((l) => l.id === activeId) ?? null;
  const placed = new Map(points.map((p, i) => [p.landmark_id, i + 1]));
  const rejected = new Set((fit?.residuals ?? []).filter((r) => !r.inlier).map((r) => r.landmark_id));
  const dirty = !samePoints(points, savedPoints);

  const edit = (next: readonly CalibrationPointInput[]) => {
    setPoints(next);
    setSaveMessage(null);
  };

  const place = ({ x, y }: { x: number; y: number }) => {
    if (activeId === null) return;
    const next = upsertPoint(points, { landmark_id: activeId, u: roundPixel(x), v: roundPixel(y) });
    edit(next);
    setActiveId(landmarkAfterPlacing(template.landmarks, points, next, activeId));
  };

  const save = async () => {
    setSaving(true);
    setSaveError(null);
    try {
      const record = await saveCalibration(incident.id, points);
      setSavedPoints(points);
      const time = new Date(record.updated_at).toLocaleTimeString();
      setSaveMessage(`Saved ${record.points.length} points at ${time}.`);
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const markers: ViewportMarker[] = points.map((p, i) => ({
    id: p.landmark_id,
    label: String(i + 1),
    x: p.u,
    y: p.v,
    tone: p.landmark_id === activeId ? 'active' : rejected.has(p.landmark_id) ? 'rejected' : undefined,
  }));

  return (
    <div className="calibration">
      <div className="calibration__views">
        <div className="calibration__frame">
          <FrameViewport
            src={src}
            width={width}
            height={height}
            alt={`Stored frame of ${incident.video.file_name}`}
            markers={markers}
            onPick={activeId === null ? undefined : place}
            overlay={
              showOverlay && fit ? (
                <CalibrationOverlay
                  width={width}
                  height={height}
                  fit={fit}
                  landmarks={template.landmarks}
                  points={points}
                  highlighted={new Set(active?.lines ?? [])}
                />
              ) : undefined
            }
          />
        </div>
        <div className="calibration__diagram">
          <PitchDiagram
            dimensions={template.dimensions}
            landmarks={template.landmarks}
            markings={template.markings}
            activeId={activeId}
            placed={placed}
            rejected={rejected}
            onSelect={setActiveId}
          />
        </div>
      </div>
      <CalibrationControls
        landmarks={template.landmarks}
        active={active}
        placed={placed}
        onSelect={setActiveId}
        showOverlay={showOverlay}
        onShowOverlayChange={setShowOverlay}
        onRemoveActive={() => active && edit(removePoint(points, active.id))}
        onClear={() => edit([])}
        onRevert={() => edit(savedPoints)}
        onSave={() => void save()}
        canClear={points.length > 0}
        canRevert={dirty}
        canSave={fit?.status === 'ok' && !pending && dirty && !saving}
        saving={saving}
        saveMessage={saveMessage}
        saveError={saveError}
      />
      <CalibrationResults
        fit={fit}
        pending={pending}
        error={error}
        landmarks={template.landmarks}
        points={points}
        activeId={activeId}
        onSelect={setActiveId}
        onRemove={(id) => edit(removePoint(points, id))}
      />
    </div>
  );
}
