import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useLoadedImage } from '../calibration/use-loaded-image';
import { ApiError } from '../video/api';
import { FrameViewport } from '../video/FrameViewport';
import { IncidentList } from '../video/IncidentList';
import { getIncident, incidentFrameUrl, type IncidentRecord } from '../video/incidents-api';
import {
  detectionDebugUrl,
  getDetections,
  getDetectionStatus,
  runDetection,
  warmUpDetection,
  type DetectionRecord,
  type DetectionStatus,
} from './detection-api';
import {
  CLASS_COLOUR,
  CLASS_LABEL,
  CLASS_ORDER,
  countByClass,
  isShown,
  runnerUp,
  thresholdFor,
} from './detection';
import { DetectionOverlay, type DetectionLayers } from './DetectionOverlay';
import '../video/video.css';
import './detection.css';

interface Opened {
  readonly incident: IncidentRecord;
  readonly record: DetectionRecord | null;
}

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

interface DetectionEditorProps {
  readonly incident: IncidentRecord;
  readonly stored: DetectionRecord | null;
  readonly status: DetectionStatus | null;
}

/** One incident's frame and its detections. */
export function DetectionEditor({ incident, stored, status }: DetectionEditorProps) {
  const [record, setRecord] = useState<DetectionRecord | null>(stored);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [layers, setLayers] = useState<DetectionLayers>({ boxes: true, masks: true, labels: true });
  const [showBelow, setShowBelow] = useState(false);
  const [measured, setMeasured] = useState(true);
  const [minimum, setMinimum] = useState(0.5);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const src = useLoadedImage(incidentFrameUrl(incident.id));
  const { width, height } = incident.frame_image;

  const run = useCallback(async () => {
    setRunning(true);
    setError(null);
    try {
      setRecord(await runDetection(incident.id));
      setSelectedId(null);
    } catch (err) {
      setError(message(err));
    } finally {
      setRunning(false);
    }
  }, [incident.id]);

  const result = record?.result ?? null;
  const detector = result?.detector ?? null;
  const hasMeasured = detector?.thresholds != null;
  const useMeasured = measured && hasMeasured;
  const [shown, faint] = useMemo(() => {
    if (result === null) return [[], []];
    const on = result.detections.filter((d) => isShown(d, result.detector, useMeasured, minimum));
    const off = result.detections.filter((d) => !isShown(d, result.detector, useMeasured, minimum));
    return [on, off];
  }, [result, useMeasured, minimum]);
  const counts = countByClass(shown);
  const classes = CLASS_ORDER.filter((c) => detector?.classes.includes(c) || counts.has(c));

  return (
    <div className="detection">
      <div className="detection__frame">
        <FrameViewport
          src={src}
          width={width}
          height={height}
          alt={`Stored frame of ${incident.video.file_name}`}
          overlay={
            result !== null ? (
              <DetectionOverlay
                width={width}
                height={height}
                shown={shown}
                faint={showBelow ? faint : []}
                layers={layers}
                selectedId={selectedId}
              />
            ) : undefined
          }
        />
        <p className="frame-panel__note">
          Frame {incident.timing.frame_index} (PTS {incident.timing.pts}), {width}×{height} px. Boxes and
          masks are in these original pixels.
        </p>
      </div>

      <section className="frame-panel detection__controls" aria-label="Detection">
        <div className="frame-panel__row">
          <h2>Detection</h2>
          <button type="button" onClick={() => void run()} disabled={running || status?.available === false}>
            {running ? 'Detecting…' : record === null ? 'Detect players and ball' : 'Detect again'}
          </button>
        </div>
        {status?.message ? (
          <p className="frame-panel__note" role="note">
            {status.message}
          </p>
        ) : null}
        {error ? (
          <p className="frame-tool__error" role="alert">
            {error}
          </p>
        ) : null}
        {result === null ? (
          <p className="frame-panel__note">
            No detections yet. Detection runs on this incident’s stored frame and is saved with it.
          </p>
        ) : (
          <>
            {result.warnings.map((w) => (
              <p key={w} className="detection__warning" role="note">
                {w}
              </p>
            ))}
            <ul className="detection__counts" aria-label="Detections shown per class">
              {classes.map((c) => (
                <li key={c}>
                  <span className="detection__swatch" style={{ background: CLASS_COLOUR[c] }} />
                  {CLASS_LABEL[c]}: <strong>{counts.get(c) ?? 0}</strong>
                  {useMeasured && detector?.thresholds?.[c] !== undefined ? (
                    <span className="frame-panel__note">
                      {' '}
                      (score ≥ {thresholdFor(c, result.detector, true, minimum).toFixed(2)})
                    </span>
                  ) : null}
                </li>
              ))}
            </ul>
            <fieldset className="detection__options">
              <legend>Show</legend>
              {(['boxes', 'masks', 'labels'] as const).map((key) => (
                <label key={key}>
                  <input
                    type="checkbox"
                    checked={layers[key]}
                    onChange={(e) => setLayers({ ...layers, [key]: e.target.checked })}
                  />{' '}
                  {key[0].toUpperCase() + key.slice(1)}
                </label>
              ))}
              <label>
                <input type="checkbox" checked={showBelow} onChange={(e) => setShowBelow(e.target.checked)} />{' '}
                Below threshold ({faint.length}, dashed)
              </label>
            </fieldset>
            <fieldset className="detection__options">
              <legend>Threshold</legend>
              {hasMeasured ? (
                <label>
                  <input type="checkbox" checked={measured} onChange={(e) => setMeasured(e.target.checked)} /> Use
                  the thresholds measured for this model
                </label>
              ) : (
                <p className="frame-panel__note">
                  No thresholds have been measured for this model; choose one.
                </p>
              )}
              <label className="detection__slider">
                Minimum score {minimum.toFixed(2)}
                <input
                  type="range"
                  min={result.detector.keep_threshold}
                  max={0.95}
                  step={0.01}
                  value={minimum}
                  disabled={useMeasured}
                  aria-label="Minimum score"
                  onChange={(e) => setMinimum(Number(e.target.value))}
                />
              </label>
            </fieldset>
            <table className="detection__table">
              <thead>
                <tr>
                  <th scope="col">ID</th>
                  <th scope="col">Class</th>
                  <th scope="col">Score</th>
                  <th scope="col">Next class</th>
                  <th scope="col">Box (px)</th>
                  <th scope="col">Mask</th>
                </tr>
              </thead>
              <tbody>
                {shown.map((d) => (
                  <tr
                    key={d.id}
                    aria-selected={d.id === selectedId}
                    onClick={() => setSelectedId(d.id === selectedId ? null : d.id)}
                  >
                    <td>{d.id}</td>
                    <td>
                      <span className="detection__swatch" style={{ background: CLASS_COLOUR[d.class_name] }} />
                      {d.class_name}
                    </td>
                    <td>{d.confidence.toFixed(2)}</td>
                    <td>
                      {(() => {
                        const next = runnerUp(d);
                        return next === null ? '–' : `${next.cls} ${next.score.toFixed(2)}`;
                      })()}
                      {d.role_limited_from ? (
                        <span className="frame-panel__note" title="Moved by the per-frame role limit">
                          {' '}
                          (was {d.role_limited_from})
                        </span>
                      ) : null}
                    </td>
                    <td>
                      {Math.round(d.box.x_min)}, {Math.round(d.box.y_min)} – {Math.round(d.box.x_max)},{' '}
                      {Math.round(d.box.y_max)}
                    </td>
                    <td>{d.mask ? `${d.mask.area} px` : '–'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="frame-panel__note">
              {result.detector.models
                .map((m) => `${m.architecture} (${m.role}, ${m.trained_on}, ${m.input_size.join('×')})`)
                .join('; ')}{' '}
              on {result.detector.device}, {result.elapsed_s.toFixed(2)} s.{' '}
              <a href={detectionDebugUrl(incident.id, record!.created_at)} target="_blank" rel="noreferrer">
                Debug image
              </a>
            </p>
          </>
        )}
      </section>
    </div>
  );
}

/** Player, goalkeeper, referee and ball detection on stored incident frames. */
export function DetectionView({ active = true }: { readonly active?: boolean }) {
  const [opened, setOpened] = useState<Opened | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<DetectionStatus | null>(null);
  const generation = useRef(0);
  const warmed = useRef(false);

  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    getDetectionStatus(controller.signal).then(
      (s) => {
        setStatus(s);
        // Load the model in the background the first time the view opens.
        if (s.available && !s.loaded && !warmed.current) {
          warmed.current = true;
          warmUpDetection().catch(() => undefined);
        }
      },
      () => undefined,
    );
    return () => controller.abort();
  }, [active]);

  const open = useCallback(async (incidentId: string) => {
    generation.current += 1;
    const mine = generation.current;
    setLoading(true);
    setError(null);
    try {
      const [incident, record] = await Promise.all([
        getIncident(incidentId),
        getDetections(incidentId).catch((err: unknown) => {
          if (err instanceof ApiError && err.status === 404) return null;
          throw err;
        }),
      ]);
      if (mine === generation.current) setOpened({ incident, record });
    } catch (err) {
      if (mine === generation.current) setError(message(err));
    } finally {
      if (mine === generation.current) setLoading(false);
    }
  }, []);

  return (
    <section className="frame-tool" aria-label="Player detection">
      <header className="frame-tool__header">
        <h1>Player detection</h1>
        <p className="frame-tool__hint">
          Choose a stored incident to find the players, goalkeepers, referees, other people and the ball in its
          frame. Each detection has a box, a score, a class and, where available, a mask.
        </p>
        {error ? (
          <p className="frame-tool__error" role="alert">
            {error}
          </p>
        ) : null}
      </header>
      {loading ? <p role="status">Opening the incident…</p> : null}
      <div className="detection-layout">
        {opened !== null ? (
          <DetectionEditor
            key={opened.incident.id}
            incident={opened.incident}
            stored={opened.record}
            status={status}
          />
        ) : (
          <p className="frame-panel__note">{loading ? '' : 'Choose a stored incident.'}</p>
        )}
        <aside className="detection-layout__incidents">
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
