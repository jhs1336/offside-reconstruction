import { useEffect, useMemo, useState } from 'react';
import { useLoadedImage } from '../calibration/use-loaded-image';
import { BALL_KEY, pickAt } from '../selection/selection';
import { SelectionOverlay } from '../selection/SelectionOverlay';
import { FrameViewport } from '../video/FrameViewport';
import { formatClock } from '../video/timeline';
import { ReprojectionOverlay } from '../world/ReprojectionOverlay';
import {
  finalSceneUrl,
  listScenes,
  sceneReadiness,
  type FinalScene,
  type SceneApproach,
  type SceneListEntry,
} from '../world/scene-api';
import { checksOf, objectFacts, planeInFrame, STATE_LABEL, STATE_MARK } from './final-scene';
import { IncidentScene } from './IncidentScene';
import { worldBodies } from './incident-scene';
import { useFinalScene, type SceneSource } from './use-final-scene';
import '../world/reprojection.css';
import '../selection/selection.css';
import '../bodies/bodies.css';
import '../video/video.css';
import './viewer.css';

/** Arrows out to the corners (fill the page) or in from them (back). */
function ExpandIcon({ expanded }: { readonly expanded: boolean }) {
  const d = expanded
    ? 'M6 2v4H2M10 2v4h4M6 14v-4H2M10 14v-4h4'
    : 'M2 6V2h4M14 6V2h-4M2 10v4h4M14 10v4h-4';
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
      <path d={d} fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

/** Height of the offside plane drawn (m): above any header. */
const PLANE_HEIGHT_M = 4.88;

const APPROACH_OPTIONS: readonly { value: SceneApproach; label: string }[] = [
  { value: 'auto', label: 'Best available' },
  { value: 'hybrid', label: 'Hybrid (C)' },
  { value: 'appearance', label: 'Appearance (A)' },
  { value: 'geometric', label: 'Geometric (B)' },
  { value: 'none', label: 'None (figures)' },
];

function SceneList({
  active,
  selectedId,
  onOpen,
}: {
  readonly active: boolean;
  readonly selectedId: string | null;
  readonly onOpen: (id: string) => void;
}) {
  const [items, setItems] = useState<SceneListEntry[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    listScenes(controller.signal).then(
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
    <aside className="frame-panel viewer-page__list" aria-label="Incidents">
      <div className="frame-panel__row">
        <h2>Incidents</h2>
        <button type="button" onClick={() => setReload((n) => n + 1)}>
          Refresh
        </button>
      </div>
      {error ? <p className="frame-tool__error">{error}</p> : null}
      {items === null ? (
        <p className="frame-panel__note">{error ? '' : 'Loading…'}</p>
      ) : (
        <ul className="viewer-page__incidents">
          {items.map((item) => {
            const ready = sceneReadiness(item);
            return (
              <li key={item.id}>
                <button
                  type="button"
                  aria-current={item.id === selectedId ? 'true' : undefined}
                  disabled={ready.level === 'missing'}
                  title={ready.level === 'missing' ? `No scene yet: ${ready.text}` : undefined}
                  onClick={() => onOpen(item.id)}
                >
                  <span className="viewer-page__incident-name">
                    {item.file_name} · {formatClock(item.time_s)}
                  </span>
                  <span className={`viewer-page__ready viewer-page__ready--${ready.level}`}>
                    {STATE_MARK[ready.level]} {ready.text}
                    {item.stored_at !== null ? ' · stored' : ''}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </aside>
  );
}

/** The scene drawn into the frame: the offside plane, the people, the reprojection check. */
function FootageOverlay({
  scene,
  plane,
  showPeople,
  showReprojection,
  selectedKey,
}: {
  readonly scene: FinalScene;
  readonly plane: number | null;
  readonly showPeople: boolean;
  readonly showReprojection: boolean;
  readonly selectedKey: string | null;
}) {
  const { frame_width: width, frame_height: height } = scene.incident;
  const camera = scene.world.camera;
  const drawn = useMemo(
    () => (camera !== null && plane !== null ? planeInFrame(camera, plane, scene.world.dimensions.width, PLANE_HEIGHT_M) : null),
    [camera, plane, scene.world.dimensions.width],
  );
  const unit = Math.max(width, height) / 1280;
  const path = (points: readonly (readonly [number, number])[]) => points.map((p) => p.join(',')).join(' ');
  return (
    <>
      {showPeople ? (
        <SelectionOverlay width={width} height={height} selection={scene.selection} selectedKey={selectedKey} />
      ) : null}
      {showReprojection && scene.reprojection !== null ? (
        <ReprojectionOverlay reprojection={scene.reprojection} width={width} height={height} selectedKey={selectedKey} />
      ) : null}
      {drawn !== null ? (
        <svg className="selection-overlay" viewBox={`0 0 ${width} ${height}`} aria-label="Offside plane in the frame">
          <polygon points={path(drawn.outline)} fill="#ffeb3b" fillOpacity={0.16} stroke="none" />
          <polyline points={path(drawn.ground)} fill="none" stroke="#ffeb3b" strokeWidth={2 * unit} />
        </svg>
      ) : null}
    </>
  );
}

function Inspector({ scene, selectedKey, onClear }: { readonly scene: FinalScene; readonly selectedKey: string; readonly onClear: () => void }) {
  const facts = objectFacts(scene, selectedKey);
  const checks = checksOf(scene, selectedKey);
  return (
    <section className="viewer-page__section" aria-label="Selected object">
      <div className="frame-panel__row">
        <h3>{selectedKey === BALL_KEY ? 'Ball' : selectedKey}</h3>
        <button type="button" onClick={onClear}>
          Clear
        </button>
      </div>
      <dl className="frame-panel__facts">
        {facts.map(([label, value]) => (
          <div key={label} className="viewer-page__fact">
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      {checks.map((c) => (
        <p key={`${c.kind}-${c.keys.join()}`} className={`viewer-page__check viewer-page__check--${c.severity}`}>
          {c.detail}
        </p>
      ))}
    </section>
  );
}

/** One incident's final scene: the 3D scene next to the footage, and the panel. */
function SceneViewer({ incidentId, active }: { readonly incidentId: string; readonly active: boolean }) {
  const [approach, setApproach] = useState<SceneApproach>('auto');
  const [source, setSource] = useState<SceneSource>('live');
  const state = useFinalScene(incidentId, approach, source);
  const { scene, status } = state;
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [showPlane, setShowPlane] = useState(true);
  const [planeX, setPlaneX] = useState<number | null>(null);
  const [allLabels, setAllLabels] = useState(false);
  const [sideBySide, setSideBySide] = useState(true);
  const [footagePlane, setFootagePlane] = useState(true);
  const [footagePeople, setFootagePeople] = useState(false);
  const [footageReprojection, setFootageReprojection] = useState(false);
  // The 3D scene over the whole page: no list, footage or panel.
  const [expanded, setExpanded] = useState(false);
  useEffect(() => {
    if (!expanded || !active) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setExpanded(false);
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [expanded, active]);
  const frameSrc = useLoadedImage(scene?.frame_url ?? `/api/incidents/${encodeURIComponent(incidentId)}/frame`);
  const bodies = useMemo(() => worldBodies(scene?.world ?? null, state.meshes), [scene, state.meshes]);

  const reference = scene?.selection.line?.x_m ?? null;
  const length = scene?.world.dimensions.length ?? 105;
  const plane = showPlane ? (planeX ?? reference ?? length / 2) : null;
  const exists = selectedKey !== null && scene?.world.objects.some((o) => o.key === selectedKey) === true;
  const picked = exists ? selectedKey : null;

  if (status?.state === 'unavailable') {
    return (
      <div className="frame-panel viewer-page__main">
        <p className="frame-tool__error" role="alert">
          {status.reason}
        </p>
      </div>
    );
  }
  if (scene === null) {
    return (
      <div className="frame-panel viewer-page__main">
        <p className="frame-panel__note" role="status">
          {state.error ?? (source === 'stored' && !state.busy ? 'No stored scene for this incident.' : 'Building the scene…')}
        </p>
        {source === 'stored' ? (
          <button type="button" onClick={() => setSource('live')}>
            Back to the live scene
          </button>
        ) : null}
      </div>
    );
  }

  const { incident } = scene;
  const aspect = incident.frame_width / incident.frame_height;
  const unit = Math.max(incident.frame_width, incident.frame_height) / 1280;
  const warnings = scene.checks.filter((c) => c.severity === 'warning').length;
  const stored = status?.stored_at ?? null;

  return (
    <>
      <div className="viewer-page__main">
        <div className="viewer-page__toolbar" role="group" aria-label="Scene">
          <strong>
            {incident.video_file_name} · frame {incident.frame_index} · {formatClock(incident.time_s)}
          </strong>
          <label>
            Bodies{' '}
            <select value={approach} disabled={source === 'stored'} onChange={(e) => setApproach(e.target.value as SceneApproach)}>
              {APPROACH_OPTIONS.map((o) => (
                <option key={o.value} value={o.value}>
                  {o.label}
                </option>
              ))}
            </select>
          </label>
          <label>
            Scene{' '}
            <select value={source} onChange={(e) => setSource(e.target.value as SceneSource)}>
              <option value="live">Live (from the saved inputs)</option>
              <option value="stored" disabled={stored === null}>
                Stored{stored !== null ? ` (${new Date(stored).toLocaleString()})` : ''}
              </option>
            </select>
          </label>
          <button type="button" disabled={state.busy || source === 'stored'} onClick={() => void state.store()}>
            Store this scene
          </button>
          <a href={finalSceneUrl(incidentId, approach)} download={`${incidentId}-scene.json`}>
            Scene JSON
          </a>
          <span className="viewer-page__stored" role="status">
            {state.busy
              ? 'Working…'
              : stored === null
                ? 'Not stored yet'
                : status?.stored_current
                  ? 'Stored scene is current'
                  : 'Stored scene is out of date'}
          </span>
        </div>
        {state.error ? (
          <p className="frame-tool__error" role="alert">
            {state.error}
          </p>
        ) : null}
        <div className={sideBySide ? 'viewer-page__views' : 'viewer-page__views viewer-page__views--single'}>
          <div className={expanded ? 'viewer-page__view viewer-page__view--expanded' : 'viewer-page__view'}>
            <IncidentScene
              key={`${incidentId}-${source}`}
              selection={scene.selection}
              selectedKey={picked}
              onPick={setSelectedKey}
              aspect={aspect}
              active={active}
              bodies={bodies}
              world={scene.world}
              reprojection={scene.reprojection}
              frameSrc={frameSrc}
              plane={plane}
              labels={allLabels ? 'all' : 'roles'}
              fitHeight={expanded ? 'calc(100vh - 72px)' : '68vh'}
              corner={
                <button
                  type="button"
                  className="viewer-page__expand"
                  aria-pressed={expanded}
                  aria-label={expanded ? 'Back to the page' : 'Fill the page with the 3D scene'}
                  title={expanded ? 'Back to the page (Esc)' : 'Fill the page with the 3D scene'}
                  onClick={() => setExpanded((e) => !e)}
                >
                  <ExpandIcon expanded={expanded} />
                </button>
              }
            />
          </div>
          {sideBySide ? (
            <div className="viewer-page__view">
              <FrameViewport
                src={frameSrc}
                width={incident.frame_width}
                height={incident.frame_height}
                alt={`Frame ${incident.frame_index} of ${incident.video_file_name}`}
                onPick={(point) => setSelectedKey(pickAt(scene.selection, point, unit))}
                isClickable={(point) => pickAt(scene.selection, point, unit) !== null}
                overlay={
                  <FootageOverlay
                    scene={scene}
                    plane={footagePlane ? plane : null}
                    showPeople={footagePeople}
                    showReprojection={footageReprojection}
                    selectedKey={picked}
                  />
                }
              />
              <div className="viewer-page__footage-controls" role="group" aria-label="Footage">
                <span>Footage:</span>
                <label>
                  <input type="checkbox" checked={footagePlane} disabled={plane === null || scene.world.camera === null} onChange={(e) => setFootagePlane(e.target.checked)} />
                  Offside plane
                </label>
                <label>
                  <input type="checkbox" checked={footagePeople} onChange={(e) => setFootagePeople(e.target.checked)} />
                  People and roles
                </label>
                <label>
                  <input type="checkbox" checked={footageReprojection} disabled={scene.reprojection === null} onChange={(e) => setFootageReprojection(e.target.checked)} />
                  Reprojection
                </label>
              </div>
            </div>
          ) : null}
        </div>
        {scene.world.pitch && !scene.world.pitch.length_known ? (
          <p className="frame-panel__note" role="note" data-testid="assumed-length">
            {`The pitch length is not known, so ${scene.world.dimensions.length.toFixed(0)} m is assumed: `}
            {scene.world.pitch.anchor_end
              ? `positions are exact from the ${scene.world.pitch.anchor_end} goal line, which the frame shows; the halfway line and the far end are dashed. `
              : 'the halfway line is dashed. '}
            Enter the length for the video in Calibration if you know it.
          </p>
        ) : null}
        <p className="frame-panel__note">
          World metres: x along the pitch from the left goal line, y up, z across from the far touchline. Video camera
          looks through the recording camera (fade the video in to compare); Free 3D moves anywhere; Top-down and
          Side-on have no perspective, so positions and the plane are to scale. Click a person or the ball in either
          view to inspect it.
        </p>
      </div>

      <aside className="frame-panel viewer-page__panel" aria-label="Scene details">
        <section className="viewer-page__section" aria-label="Display">
          <h3>Display</h3>
          <label className="viewer-page__toggle">
            <input type="checkbox" checked={sideBySide} onChange={(e) => setSideBySide(e.target.checked)} />
            The footage next to the 3D scene
          </label>
          <label className="viewer-page__toggle">
            <input type="checkbox" checked={allLabels} onChange={(e) => setAllLabels(e.target.checked)} />
            Name everyone (else only the selected roles)
          </label>
          <label className="viewer-page__toggle">
            <input type="checkbox" checked={showPlane} onChange={(e) => setShowPlane(e.target.checked)} />
            Offside plane
          </label>
          {showPlane ? (
            <div className="viewer-page__plane">
              <input
                type="range"
                min={0}
                max={length}
                step={0.01}
                value={plane ?? 0}
                aria-label="Offside plane x"
                onChange={(e) => setPlaneX(Number(e.target.value))}
              />
              <output>x {plane?.toFixed(2)} m</output>
              <button type="button" disabled={reference === null || planeX === null} onClick={() => setPlaneX(null)}>
                Reference
              </button>
            </div>
          ) : null}
          <p className="frame-panel__note">
            {reference !== null
              ? `The reference is the selection's: ${scene.components.find((c) => c.name === 'offside_reference')?.detail ?? ''}`
              : 'No reference line: choose the attack in Offside selection.'}
          </p>
        </section>

        {picked !== null ? <Inspector scene={scene} selectedKey={picked} onClear={() => setSelectedKey(null)} /> : null}

        <section className="viewer-page__section" aria-label="What the scene is made of">
          <h3>What the scene is made of</h3>
          <ul className="viewer-page__components">
            {scene.components.map((c) => (
              <li key={c.name} className={`viewer-page__component viewer-page__component--${c.state}`}>
                <span aria-label={STATE_LABEL[c.state]}>{STATE_MARK[c.state]}</span>
                <div>
                  <strong>{c.label}</strong>
                  <span>{c.detail}</span>
                </div>
              </li>
            ))}
          </ul>
        </section>

        <section className="viewer-page__section" aria-label="Checks">
          <h3>
            Checks{' '}
            <span className="viewer-page__count">
              {scene.checks.length === 0 ? 'none failed' : `${warnings} warning${warnings === 1 ? '' : 's'}, ${scene.checks.length - warnings} to look at`}
            </span>
          </h3>
          {scene.checks.length === 0 ? (
            <p className="frame-panel__note">
              No overlapping people, nobody off the pitch, in the ground or floating, plausible statures, and every
              player redrawn in the frame where the footage shows them. Rules of thumb, not a proof.
            </p>
          ) : (
            <ul className="viewer-page__checks">
              {scene.checks.map((c) => (
                <li key={`${c.kind}-${c.keys.join()}`}>
                  <button
                    type="button"
                    className={`viewer-page__check viewer-page__check--${c.severity}`}
                    disabled={c.keys[0] === 'camera'}
                    onClick={() => setSelectedKey(c.keys[0] ?? null)}
                  >
                    {c.detail}
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>
      </aside>
    </>
  );
}

/**
 * The reconstructed incident in 3D: every detected person at their place on
 * the pitch with their reconstructed body, the ball, both goals, the pitch
 * markings and the recording camera, from the backend's final scene, next
 * to the footage it was made from.
 */
export function Viewer({ active = true }: { readonly active?: boolean }) {
  const [incidentId, setIncidentId] = useState<string | null>(null);
  return (
    <section className="frame-tool viewer-page" aria-label="3D viewer">
      <header className="frame-tool__header">
        <h1>3D viewer</h1>
        <p className="frame-tool__hint">
          The incident’s reconstruction as one scene: players, their bodies, the ball, the goals, the pitch and the
          recording camera, in world metres. Compare it with the footage through the recording camera, from above,
          from the side along the offside plane, or from anywhere.
        </p>
      </header>
      <div className="viewer-page__layout">
        <SceneList active={active} selectedId={incidentId} onOpen={setIncidentId} />
        {incidentId !== null ? (
          <SceneViewer key={incidentId} incidentId={incidentId} active={active} />
        ) : (
          <p className="frame-panel__note">Choose an incident with detections and a calibration.</p>
        )}
      </div>
    </section>
  );
}
