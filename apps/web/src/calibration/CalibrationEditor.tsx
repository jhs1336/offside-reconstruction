import { useEffect, useMemo, useState } from 'react';
import { FrameViewport, type ViewportMarker } from '../video/FrameViewport';
import { incidentFrameUrl, type IncidentRecord } from '../video/incidents-api';
import { roundPixel } from '../video/annotations';
import { AutomaticResults } from './AutomaticResults';
import { CalibrationControls } from './CalibrationControls';
import { CalibrationOverlay } from './CalibrationOverlay';
import { CalibrationResults } from './CalibrationResults';
import { DrawnLinesOverlay } from './DrawnLinesOverlay';
import { LineColoursPanel } from './LineColoursPanel';
import { FootballPanel } from './FootballPanel';
import { PitchSizePanel } from './PitchSizePanel';
import { useFootball } from './use-football';
import { usePitchSize } from './use-pitch-size';
import { PitchDiagram } from './PitchDiagram';
import { ValidationPanel } from './ValidationPanel';
import {
  calibrationDebugUrl,
  saveCalibration,
  type CalibrationLineInput,
  type CalibrationPointInput,
  type CalibrationRecord,
  type PitchTemplate,
} from './calibration-api';
import {
  automaticPredictions,
  cameraPredictions,
  DEFAULT_LAYERS,
  imageToPitch,
  editorModeOf,
  hasUnsavedChanges,
  landmarkAfterPlacing,
  manualPredictions,
  MIN_LINE_PX,
  nextLine,
  pickableLandmarks,
  removeLine,
  removePoint,
  upsertLine,
  upsertPoint,
  type EditorMode,
  type ManualTool,
  type OverlayLayer,
  type SavedCalibration,
} from './calibration';
import { filterKey, lineColourPreviewUrl, sampleLineColour, type SampledColour } from './field-settings-api';
import { useAutomaticCalibration } from './use-automatic-calibration';
import { useCalibrationFit } from './use-calibration-fit';
import { useLineColours } from './use-line-colours';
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

const toLineInput = ({ line_id, u1, v1, u2, v2 }: CalibrationLineInput): CalibrationLineInput => ({
  line_id,
  u1,
  v1,
  u2,
  v2,
});

const NO_LINES: readonly CalibrationLineInput[] = [];

/**
 * Calibrate one stored incident frame. Automatically: the pitch lines are
 * found for the user, who can correct any that are off by choosing a
 * landmark and clicking where it really is. Manually: choose a landmark on
 * the diagram or in the list, then click it on the frame. Either way the
 * camera behind the calibration is shown, and goal-frame landmarks (above
 * the ground) can be clicked to help fix it. Every calibration is validated
 * against the frame: the overlay's layers show detected and predicted lines,
 * landmarks, the world grid and residuals, the cursor shows the pitch
 * position under it, and the validation panel gives the decision and the
 * reprojection errors. Remount (change `key`) for another incident.
 *
 * Lines can be used too: choose a straight painted line and click two
 * points along it; where they are on the line does not matter. In a manual
 * calibration they are correspondences like the points; in an automatic one
 * they are corrections (the pitch is refitted through them), handy where a
 * line is off but none of its corners is in view. The line colours panel
 * chooses which colours of line the detectors use, for the whole video.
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
  const football = useFootball(incident.video.video_id);
  const templateLines = football.lines ?? template.lines ?? [];
  const initial = useMemo<SavedCalibration | null>(
    () =>
      stored === null
        ? null
        : {
            mode: editorModeOf(stored.method),
            points: stored.points.map(toInput),
            lines: (stored.lines ?? []).map(toLineInput),
            swapEnds: stored.automatic?.ends === 'swapped_by_user',
          },
    [stored],
  );
  const [saved, setSaved] = useState<SavedCalibration | null>(initial);
  const [mode, setMode] = useState<EditorMode>(
    () => initial?.mode ?? (automatic && automaticAvailable ? 'automatic' : 'manual'),
  );
  const [points, setPoints] = useState<readonly CalibrationPointInput[]>(initial?.points ?? []);
  const [lines, setLines] = useState<readonly CalibrationLineInput[]>(initial?.lines ?? NO_LINES);
  const [tool, setTool] = useState<ManualTool>(() => ((initial?.lines?.length ?? 0) > 0 ? 'lines' : 'points'));
  const [activeLineId, setActiveLineId] = useState<string | null>(template.lines?.[0]?.id ?? null);
  // The first end of a line being drawn.
  const [lineStart, setLineStart] = useState<{ x: number; y: number } | null>(null);
  const colours = useLineColours(incident.video.video_id);
  const pitchSize = usePitchSize(incident.video.video_id);
  const [picking, setPicking] = useState(false);
  const [lastSample, setLastSample] = useState<SampledColour | null>(null);
  const [sampleError, setSampleError] = useState<string | null>(null);
  const [preview, setPreview] = useState(false);
  const [swapEnds, setSwapEnds] = useState(initial?.swapEnds ?? false);
  // Automatic: nothing selected, so looking round the frame places nothing.
  const [activeId, setActiveId] = useState<string | null>(() =>
    mode === 'automatic' ? null : (template.landmarks[0]?.id ?? null),
  );
  const [layers, setLayers] = useState<ReadonlySet<OverlayLayer>>(DEFAULT_LAYERS);
  const [hover, setHover] = useState<{ x: number; y: number } | null>(null);
  // The saved debug image exists for records saved with a validation.
  const [debugVersion, setDebugVersion] = useState<string | null>(
    stored?.validation ? stored.updated_at : null,
  );
  const [saving, setSaving] = useState(false);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const showPreview = preview && colours.draftFilter !== null;
  const src = useLoadedImage(
    showPreview && colours.draftFilter !== null
      ? lineColourPreviewUrl(incident.id, colours.draftFilter)
      : incidentFrameUrl(incident.id),
  );
  // Fitted once the video's line colours and pitch size are known, and
  // again when either is saved: they change what the detectors find and the
  // pitch the points are fitted to.
  const refresh = `${filterKey(colours.saved)}|${pitchSize.key}|${football.key}`;
  const settingsLoaded = colours.loaded && pitchSize.loaded && football.loaded;
  // A saved automatic calibration made for another size than the one now
  // known for the video.
  const outdatedSize =
    stored !== null &&
    stored.method === 'automatic' &&
    ((pitchSize.length !== null && pitchSize.length !== stored.dimensions.length) ||
      (pitchSize.width !== null && pitchSize.width !== stored.dimensions.width));
  const manual = useCalibrationFit(
    incident.id,
    width,
    height,
    points,
    mode === 'manual' && settingsLoaded,
    mode === 'manual' ? lines : NO_LINES,
    refresh,
  );
  const auto = useAutomaticCalibration(
    incident.id,
    points,
    mode === 'automatic' && settingsLoaded,
    swapEnds,
    refresh,
    mode === 'automatic' ? lines : NO_LINES,
  );

  // Automatic calibration never runs on a football field, so its corrections are soccer lines only.
  const lineChoices = mode === 'automatic' ? (template.lines ?? []) : templateLines;
  const drawing = tool === 'lines';
  const active = landmarks.find((l) => l.id === activeId) ?? null;
  const activeLine = lineChoices.find((l) => l.id === activeLineId) ?? null;
  const placed = new Map(points.map((p, i) => [p.landmark_id, i + 1]));
  const drawn = new Map(lines.map((l, i) => [l.line_id, i + 1]));
  const dirty = hasUnsavedChanges(mode, points, saved, swapEnds, lines);

  // Escape abandons a line half drawn.
  useEffect(() => {
    if (lineStart === null) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setLineStart(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [lineStart]);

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
        rejectedLines: new Set((r?.line_corrections ?? []).filter((c) => !c.followed).map((c) => c.line_id)),
        canSave: r !== null && !auto.pending,
        validation: auto.result?.validation ?? null,
        pending: auto.pending,
        mapping:
          r && r.homography_pitch_to_image && r.homography_image_to_pitch
            ? { h: r.homography_pitch_to_image, inverse: r.homography_image_to_pitch, k: r.lens_k }
            : null,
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
      rejectedLines: new Set((manual.fit?.line_residuals ?? []).filter((r) => !r.inlier).map((r) => r.line_id)),
      canSave: fit !== null && !manual.pending,
      validation: manual.fit?.validation ?? null,
      pending: manual.pending,
      mapping:
        fit && fit.homography_pitch_to_image && fit.homography_image_to_pitch
          ? { h: fit.homography_pitch_to_image, inverse: fit.homography_image_to_pitch, k: 0 }
          : null,
    };
  })();

  const edit = (next: readonly CalibrationPointInput[]) => {
    setPoints(next);
    setSaveMessage(null);
  };

  const editLines = (next: readonly CalibrationLineInput[]) => {
    setLines(next);
    setSaveMessage(null);
  };

  const pickColour = ({ x, y }: { x: number; y: number }) => {
    setSampleError(null);
    sampleLineColour(incident.id, roundPixel(x), roundPixel(y)).then(
      (sample) => {
        colours.addColour(sample.colour);
        setLastSample(sample);
        setPicking(false);
      },
      (err: unknown) => setSampleError(err instanceof Error ? err.message : String(err)),
    );
  };

  // The first click starts a line, the second ends it; a new line moves on
  // to the next line not drawn yet.
  const drawLine = ({ x, y }: { x: number; y: number }) => {
    if (activeLineId === null) return;
    if (lineStart === null) {
      setLineStart({ x, y });
      return;
    }
    if (Math.hypot(x - lineStart.x, y - lineStart.y) < MIN_LINE_PX) return;
    const next = upsertLine(lines, {
      line_id: activeLineId,
      u1: roundPixel(lineStart.x),
      v1: roundPixel(lineStart.y),
      u2: roundPixel(x),
      v2: roundPixel(y),
    });
    const isNew = !drawn.has(activeLineId);
    editLines(next);
    setLineStart(null);
    // A correction usually stands alone, so it stays selected to be redrawn;
    // manual lines move on to the next one not drawn.
    if (isNew && mode === 'manual') {
      setActiveLineId(nextLine(lineChoices, new Set(next.map((l) => l.line_id)), activeLineId) ?? activeLineId);
    }
  };

  const selectLine = (lineId: string | null) => {
    setActiveLineId(lineId);
    setLineStart(null);
  };

  const changeTool = (next: ManualTool) => {
    setTool(next);
    setLineStart(null);
    setPicking(false);
  };

  const place = ({ x, y }: { x: number; y: number }) => {
    if (picking) {
      pickColour({ x, y });
      return;
    }
    if (drawing) {
      drawLine({ x, y });
      return;
    }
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
      const n = points.length + lines.length;
      if (
        n > 0 &&
        !window.confirm(
          lines.length > 0
            ? `Replace your ${points.length} point${points.length === 1 ? '' : 's'} and ${lines.length} line${lines.length === 1 ? '' : 's'} with an automatic calibration?`
            : `Replace your ${points.length} point${points.length === 1 ? '' : 's'} with an automatic calibration?`,
        )
      ) {
        return;
      }
      setPoints([]);
      setLines(NO_LINES);
      setLineStart(null);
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
    setLines(saved.lines ?? NO_LINES);
    setLineStart(null);
  };

  // Correcting: start with the landmark the network found farthest from the
  // calibration, else the first landmark not yet placed.
  const startCorrecting = () => {
    const known = new Set(landmarks.map((l) => l.id));
    const worst = (view.validation?.landmarks ?? [])
      .filter((r) => r.source === 'network' && known.has(r.landmark_id) && !placed.has(r.landmark_id))
      .sort((a, b) => (b.error_px ?? 0) - (a.error_px ?? 0))[0];
    changeTool('points');
    setActiveId(worst?.landmark_id ?? landmarks.find((l) => !placed.has(l.id))?.id ?? null);
  };

  const cursor =
    hover !== null && view.mapping !== null
      ? imageToPitch(view.mapping.h, view.mapping.inverse, view.mapping.k, width, height, hover.x, hover.y)
      : null;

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
        lines,
      );
      setSaved({ mode, points, lines, swapEnds: mode === 'automatic' && swapEnds });
      setDebugVersion(record.validation ? record.updated_at : null);
      const time = new Date(record.updated_at).toLocaleTimeString();
      const n = record.points.length + (mode === 'automatic' ? lines.length : 0);
      setSaveMessage(
        mode === 'automatic'
          ? `Saved the automatic calibration${n ? ` with ${n} correction${n === 1 ? '' : 's'}` : ''} at ${time}.`
          : `Saved ${n} points${lines.length > 0 ? ` and ${lines.length} line${lines.length === 1 ? '' : 's'}` : ''} at ${time}.`,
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
      {outdatedSize && stored !== null ? (
        <p className="calibration__approximate" role="note" data-testid="outdated-size">
          {`The saved calibration was made for a ${stored.dimensions.length.toFixed(1)} × ${stored.dimensions.width.toFixed(1)} m pitch, ` +
            'but another size is now entered for this video. Save the calibration again to use it.'}
        </p>
      ) : null}
      <div className="calibration__views">
        <div className="calibration__frame">
          <FrameViewport
            src={src}
            width={width}
            height={height}
            alt={`Stored frame of ${incident.video.file_name}`}
            markers={markers}
            onPick={
              picking || (drawing ? activeLineId !== null : activeId !== null)
                ? place
                : undefined
            }
            onHover={setHover}
            overlay={
              (view.markings !== null && layers.size > 0) || lines.length > 0 || lineStart ? (
                <>
                  {view.markings !== null && layers.size > 0 ? (
                    <CalibrationOverlay
                      width={width}
                      height={height}
                      markings={view.markings}
                      projectedLandmarks={view.landmarks}
                      landmarks={landmarks}
                      points={points}
                      predicted={view.predicted}
                      highlighted={new Set(drawing ? (activeLine ? [activeLine.marking_id] : []) : (active?.lines ?? []))}
                      goalFrames={view.goalFrames}
                      validation={view.validation}
                      layers={layers}
                    />
                  ) : null}
                  <DrawnLinesOverlay
                    width={width}
                    height={height}
                    lines={lines}
                    templateLines={lineChoices}
                    activeId={drawing ? activeLineId : null}
                    rejected={view.rejectedLines}
                    draft={lineStart === null ? null : { start: lineStart, end: hover }}
                  />
                </>
              ) : undefined
            }
          />
          {showPreview ? (
            <p className="calibration__cursor" role="note">
              Showing the frame as the detectors see it with the chosen line colours (kept lines in white).
            </p>
          ) : null}
          <p className="calibration__cursor" data-testid="field-coordinates">
            {hover === null
              ? 'Point at the frame to read the pitch position under the cursor.'
              : cursor === null
                ? `(${Math.round(hover.x)}, ${Math.round(hover.y)}) px: ${view.mapping === null ? 'no calibration yet' : 'above the horizon'}`
                : `(${Math.round(hover.x)}, ${Math.round(hover.y)}) px → pitch x ${cursor[0].toFixed(2)} m, z ${cursor[1].toFixed(2)} m` +
                  ' (x from the left goal line, z from the far touchline)'}
          </p>
        </div>
        <div className="calibration__diagram">
          <PitchDiagram
            dimensions={template.dimensions}
            landmarks={template.landmarks}
            markings={template.markings}
            activeId={activeId}
            placed={placed}
            rejected={view.rejected}
            onSelect={(id) => {
              if (drawing) changeTool('points');
              setActiveId(id);
            }}
            lineMode={drawing}
            lines={lineChoices}
            activeLineId={activeLineId}
            drawnLines={drawn}
            rejectedLines={view.rejectedLines}
            onSelectLine={selectLine}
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
        layers={layers}
        onLayersChange={setLayers}
        onRemoveActive={() => active && edit(removePoint(points, active.id))}
        onClear={() => {
          edit([]);
          setLines(NO_LINES);
          setLineStart(null);
        }}
        onRevert={revert}
        onSave={() => void save()}
        canClear={points.length > 0 || lines.length > 0}
        canRevert={saved !== null && dirty}
        canSave={view.canSave && dirty && !saving}
        saving={saving}
        saveMessage={saveMessage}
        saveError={saveError}
        tool={tool}
        onToolChange={changeTool}
        lines={lineChoices}
        activeLine={activeLine}
        drawnLines={new Set(drawn.keys())}
        onSelectLine={selectLine}
        onRemoveActiveLine={() => activeLine && editLines(removeLine(lines, activeLine.id))}
        lineStarted={lineStart !== null}
      />
      <LineColoursPanel
        state={colours}
        picking={picking}
        onPickingChange={(next) => {
          setPicking(next);
          setLineStart(null);
          setSampleError(null);
        }}
        lastSample={lastSample}
        sampleError={sampleError}
        preview={showPreview}
        onPreviewChange={setPreview}
      />
      <PitchSizePanel state={pitchSize} />
      <FootballPanel state={football} />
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
          lines={lines}
          templateLines={lineChoices}
          activeLineId={drawing ? activeLineId : null}
          onSelectLine={(id) => {
            changeTool('lines');
            selectLine(id);
          }}
          onRemoveLine={(id) => editLines(removeLine(lines, id))}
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
          onSelect={(id) => {
            changeTool('points');
            setActiveId(id);
          }}
          onRemove={(id) => edit(removePoint(points, id))}
          lines={lines}
          templateLines={templateLines}
          activeLineId={drawing ? activeLineId : null}
          onSelectLine={(id) => {
            changeTool('lines');
            selectLine(id);
          }}
          onRemoveLine={(id) => editLines(removeLine(lines, id))}
        />
      )}
      <ValidationPanel
        validation={view.validation}
        pending={view.pending}
        landmarks={landmarks}
        onCorrect={mode === 'automatic' ? startCorrecting : undefined}
        onManual={mode === 'automatic' ? () => changeMode('manual') : undefined}
        debugUrl={debugVersion !== null && !dirty ? calibrationDebugUrl(incident.id, debugVersion) : null}
      />
    </div>
  );
}
