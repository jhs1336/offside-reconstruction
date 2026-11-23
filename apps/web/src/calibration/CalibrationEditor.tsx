import { useMemo, useState } from 'react';
import { FrameViewport, type ViewportMarker } from '../video/FrameViewport';
import { incidentFrameUrl, type IncidentRecord } from '../video/incidents-api';
import { roundPixel } from '../video/annotations';
import { AutomaticResults } from './AutomaticResults';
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
import {
  automaticPredictions,
  cameraPredictions,
  editorModeOf,
  hasUnsavedChanges,
  landmarkAfterPlacing,
  manualPredictions,
  pickableLandmarks,
  removePoint,
  upsertPoint,
  type EditorMode,
  type SavedCalibration,
} from './calibration';
import { useAutomaticCalibration } from './use-automatic-calibration';
import { useCalibrationFit } from './use-calibration-fit';
import { useLoadedImage } from './use-loaded-image';

interface CalibrationEditorProps {
  readonly incident: IncidentRecord;
  readonly template: PitchTemplate;
  /** The stored calibration, or null when the incident has none yet. */
  readonly stored: CalibrationRecord | null;
  /** Start with the automatic calibration when nothing is stored yet. */
  readonly automatic: boolean;
  /** False when the automatic calibration cannot run on this machine. */
  readonly automaticAvailable: boolean;
}

const toInput = ({ landmark_id, u, v }: CalibrationPointInput): CalibrationPointInput => ({
  landmark_id,
  u,
  v,
});

/**
 * Calibrate one stored incident frame. Automatically: the pitch lines are
 * found for the user, who can correct any that are off by choosing a
 * landmark and clicking where it really is. Manually: choose a landmark on
 * the diagram or in the list, then click it on the frame. Either way the
 * camera behind the calibration is shown, and goal-frame landmarks (above
 * the ground) can be clicked to help fix it. Remount (change `key`) for
 * another incident.
 */
export function CalibrationEditor({
  incident,
  template,
  stored,
  automatic,
  automaticAvailable,
}: CalibrationEditorProps) {
  const { width, height } = incident.frame_image;
  const landmarks = useMemo(() => pickableLandmarks(template), [template]);
  const initial = useMemo<SavedCalibration | null>(
    () =>
      stored === null
        ? null
        : {
            mode: editorModeOf(stored.method),
            points: stored.points.map(toInput),
            swapEnds: stored.automatic?.ends === 'swapped_by_user',
          },
    [stored],
  );
  const [saved, setSaved] = useState<SavedCalibration | null>(initial);
  const [mode, setMode] = useState<EditorMode>(
    () => initial?.mode ?? (automatic && automaticAvailable ? 'automatic' : 'manual'),
  );
  const [points, setPoints] = useState<readonly CalibrationPointInput[]>(initial?.points ?? []);
  const [swapEnds, setSwapEnds] = useState(initial?.swapEnds ?? false);
  // Automatic: nothing selected, so looking round the frame places nothing.
  const [activeId, setActiveId] = useState<string | null>(() =>
    mode === 'automatic' ? null : (template.landmarks[0]?.id ?? null),
  );
  const [showOverlay, setShowOverlay] = useState(true);
  const [saving, setSaving] = useState(false);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const src = useLoadedImage(incidentFrameUrl(incident.id));
  const manual = useCalibrationFit(width, height, points, mode === 'manual');
  const auto = useAutomaticCalibration(incident.id, points, mode === 'automatic', swapEnds);

  const active = landmarks.find((l) => l.id === activeId) ?? null;
  const placed = new Map(points.map((p, i) => [p.landmark_id, i + 1]));
  const dirty = hasUnsavedChanges(mode, points, saved, swapEnds);

  // What the current method shows: the lines, the rings and where each
  // placed landmark lands, and which points it could not follow.
  const view = (() => {
    if (mode === 'automatic') {
      const r = auto.result?.status === 'ok' ? auto.result : null;
      return {
        markings: r?.projected_markings ?? null,
        landmarks: r?.projected_landmarks ?? [],
        goalFrames: r?.camera?.projected_goal_frames ?? [],
        predicted: new Map([...cameraPredictions(r?.camera), ...automaticPredictions(r?.corrections ?? [])]),
        rejected: new Set((r?.corrections ?? []).filter((c) => !c.followed).map((c) => c.landmark_id)),
        canSave: r !== null && !auto.pending,
      };
    }
    const fit = manual.fit?.status === 'ok' ? manual.fit : null;
    return {
      markings: fit?.projected_markings ?? null,
      landmarks: fit?.projected_landmarks ?? [],
      goalFrames: fit?.camera?.projected_goal_frames ?? [],
      predicted: new Map([
        ...cameraPredictions(fit?.camera),
        ...manualPredictions(fit?.homography_pitch_to_image ?? null, landmarks, points),
      ]),
      rejected: new Set((manual.fit?.residuals ?? []).filter((r) => !r.inlier).map((r) => r.landmark_id)),
      canSave: fit !== null && !manual.pending,
    };
  })();

  const edit = (next: readonly CalibrationPointInput[]) => {
    setPoints(next);
    setSaveMessage(null);
  };

  const place = ({ x, y }: { x: number; y: number }) => {
    if (activeId === null) return;
    const next = upsertPoint(points, { landmark_id: activeId, u: roundPixel(x), v: roundPixel(y) });
    edit(next);
    // A correction usually stands alone, so it stays selected to be nudged;
    // manual points move on through their group.
    if (mode === 'manual') setActiveId(landmarkAfterPlacing(landmarks, points, next, activeId));
  };

  const changeMode = (next: EditorMode) => {
    if (next === 'automatic') {
      // Corrections are strong constraints, so manual points are not reused.
      if (
        points.length > 0 &&
        !window.confirm(
          `Replace your ${points.length} point${points.length === 1 ? '' : 's'} with an automatic calibration?`,
        )
      ) {
        return;
      }
      setPoints([]);
      setActiveId(null);
    } else if (activeId === null) {
      setActiveId(template.landmarks.find((l) => !placed.has(l.id))?.id ?? template.landmarks[0]?.id ?? null);
    }
    setMode(next);
    setSaveMessage(null);
  };

  const revert = () => {
    if (saved === null) return;
    setMode(saved.mode);
    setSwapEnds(saved.swapEnds ?? false);
    edit(saved.points);
  };

  const changeEnds = (swap: boolean) => {
    setSwapEnds(swap);
    setSaveMessage(null);
  };

  const save = async () => {
    setSaving(true);
    setSaveError(null);
    try {
      const record = await saveCalibration(
        incident.id,
        points,
        mode === 'automatic' ? 'automatic' : 'manual_correspondences',
        mode === 'automatic' && swapEnds,
      );
      setSaved({ mode, points, swapEnds: mode === 'automatic' && swapEnds });
      const time = new Date(record.updated_at).toLocaleTimeString();
      const n = record.points.length;
      setSaveMessage(
        mode === 'automatic'
          ? `Saved the automatic calibration${n ? ` with ${n} correction${n === 1 ? '' : 's'}` : ''} at ${time}.`
          : `Saved ${n} points at ${time}.`,
      );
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
    tone:
      p.landmark_id === activeId ? 'active' : view.rejected.has(p.landmark_id) ? 'rejected' : undefined,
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
              showOverlay && view.markings !== null ? (
                <CalibrationOverlay
                  width={width}
                  height={height}
                  markings={view.markings}
                  projectedLandmarks={view.landmarks}
                  landmarks={landmarks}
                  points={points}
                  predicted={view.predicted}
                  highlighted={new Set(active?.lines ?? [])}
                  goalFrames={view.goalFrames}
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
            rejected={view.rejected}
            onSelect={setActiveId}
          />
        </div>
      </div>
      <CalibrationControls
        mode={mode}
        onModeChange={changeMode}
        automaticAvailable={automaticAvailable}
        landmarks={landmarks}
        active={active}
        placed={placed}
        onSelect={setActiveId}
        showOverlay={showOverlay}
        onShowOverlayChange={setShowOverlay}
        onRemoveActive={() => active && edit(removePoint(points, active.id))}
        onClear={() => edit([])}
        onRevert={revert}
        onSave={() => void save()}
        canClear={points.length > 0}
        canRevert={saved !== null && dirty}
        canSave={view.canSave && dirty && !saving}
        saving={saving}
        saveMessage={saveMessage}
        saveError={saveError}
      />
      {mode === 'automatic' ? (
        <AutomaticResults
          result={auto.result}
          pending={auto.pending}
          error={auto.error}
          landmarks={landmarks}
          points={points}
          activeId={activeId}
          onSelect={setActiveId}
          onRemove={(id) => edit(removePoint(points, id))}
          onManual={() => changeMode('manual')}
          swapEnds={swapEnds}
          onSwapEnds={changeEnds}
        />
      ) : (
        <CalibrationResults
          fit={manual.fit}
          pitchWidth={template.dimensions.width}
          pending={manual.pending}
          error={manual.error}
          landmarks={landmarks}
          points={points}
          activeId={activeId}
          onSelect={setActiveId}
          onRemove={(id) => edit(removePoint(points, id))}
        />
      )}
    </div>
  );
}
