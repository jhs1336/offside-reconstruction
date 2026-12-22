import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BodyOverlay, BodyPanel } from '../bodies/BodyPanel';
import { thresholds } from '../bodies/confidence';
import { sceneBodies } from '../bodies/scene-bodies';
import { useBodies } from '../bodies/use-bodies';
import type { BodyApproach } from '../bodies/bodies-api';
import { useLoadedImage } from '../calibration/use-loaded-image';
import { FramePlaneOverlay } from '../scene/FramePlaneOverlay';
import { IncidentScene } from '../scene/IncidentScene';
import { teamLetter, type TeamId } from '../teams/teams-api';
import { FrameViewport } from '../video/FrameViewport';
import { IncidentList } from '../video/IncidentList';
import { getIncident, incidentFrameUrl, type IncidentRecord } from '../video/incidents-api';
import { addPerson, resetSelection, setBall, setOffsideRole, setPlacement } from './selection-api';
import { BALL_KEY, membersByKey, peopleByKey, pickAt, ROLE_KEYS } from './selection';
import { SelectionOverlay } from './SelectionOverlay';
import { AttackSection, BallInspector, PersonInspector, RoleLists, type Tool } from './SelectionPanel';
import { useSelection } from './use-selection';
import { CorrectionsPanel, type PartToMark } from '../offside/CorrectionsPanel';
import { MarginPanel } from '../offside/MarginPanel';
import { setBoundary, setMeasuredPart } from '../offside/offside-api';
import { OffsidePanel } from '../offside/OffsidePanel';
import { useOffside } from '../offside/use-offside';
import { useWorldScene } from '../world/use-world';
import { ReprojectionOverlay } from '../world/ReprojectionOverlay';
import { ReprojectionPanel } from '../world/ReprojectionPanel';
import '../world/reprojection.css';
import '../detection/detection.css';
import '../teams/teams.css';
import '../video/video.css';
import './selection.css';
import '../bodies/bodies.css';

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

const TOOL_HINT: Record<Tool, string> = {
  select: 'Click a person or the ball, on the frame or in 3D. Keys: P passer, A attacker, D defender, N none.',
  ball: 'Click the centre of the ball on the frame. Esc to cancel.',
  add: 'Click where the missed person’s feet meet the pitch. Esc to cancel.',
  place: 'Click where the selected person’s feet meet the pitch. Esc to cancel.',
  mark: 'Click the body part’s point nearest the goal line. Esc to cancel.',
  boundary: 'Click a spot on the pitch: the offside boundary goes through it. Esc to cancel.',
  under: 'Click the spot on the pitch straight under the ball (its height follows). Esc to cancel.',
};

const ELIGIBLE = new Set(['player', 'goalkeeper', 'person']);

/** One incident's offside selection: the frame and the 3D scene side by side, and the panel. */
export function SelectionEditor({ incident, active = true }: { readonly incident: IncidentRecord; readonly active?: boolean }) {
  const state = useSelection(incident.id);
  const [bodyApproach, setBodyApproach] = useState<BodyApproach>('appearance');
  const bodyState = useBodies(incident.id, bodyApproach);
  const [showBodies, setShowBodies] = useState(true);
  const [showBodyOverlay, setShowBodyOverlay] = useState(false);
  const [highlightUncertain, setHighlightUncertain] = useState(false);
  const [showReprojection, setShowReprojection] = useState(false);
  const [chosen, setSelectedKey] = useState<string | null>(null);
  const [tool, setTool] = useState<Tool>('select');
  const [addTeam, setAddTeam] = useState<TeamId | null>(null);
  const [toMark, setToMark] = useState<PartToMark | null>(null);
  const [correcting, setCorrecting] = useState(false);
  const src = useLoadedImage(incidentFrameUrl(incident.id));
  const { width, height } = incident.frame_image;
  const unit = Math.max(width, height) / 1280;
  const status = state.status;
  const selection = status?.selection ?? null;
  const people = useMemo(() => peopleByKey(selection), [selection]);
  const members = useMemo(() => membersByKey(selection), [selection]);
  const bodyRecord = bodyState.status?.record ?? null;
  // Only bodies of the current detections and calibration go in the 3D
  // scene: the world scene leaves stale ones out and places those people by
  // their ground positions, so a stale mesh would stand where they no longer are.
  const bodiesCurrent = bodyState.status?.state === 'current';
  const bodies = useMemo(
    () => (showBodies && bodiesCurrent ? sceneBodies(bodyRecord, bodyState.meshes) : null),
    [showBodies, bodiesCurrent, bodyRecord, bodyState.meshes],
  );
  const confidenceThresholds = useMemo(() => thresholds(bodyRecord?.result.confidence), [bodyRecord]);
  // Everything in the backend's world frame: built again whenever the selection or the bodies change.
  const worldApproach = bodies !== null && bodies.size > 0 ? bodyApproach : null;
  const worldVersion = useMemo(() => ({ selection, bodyRecord }), [selection, bodyRecord]);
  const world = useWorldScene(incident.id, { approach: worldApproach }, worldVersion);
  const offside = useOffside(incident.id, selection !== null, worldVersion);
  const boundaryX = offside.result?.line?.world_x_m ?? null;
  const camera = world.scene?.camera ?? null;
  const marks = offside.status?.choices.parts.flatMap((p) => (p.image !== null ? [{ key: p.key, image: p.image }] : [])) ?? [];
  // A chosen object that is gone (removed, detected again) is not selected.
  const selectedKey =
    chosen !== null && selection !== null && (chosen === BALL_KEY ? selection.ball !== null : people.has(chosen))
      ? chosen
      : null;
  const selectedPerson = selectedKey !== null && selectedKey !== BALL_KEY ? (people.get(selectedKey) ?? null) : null;

  const choose = useCallback((key: string | null) => {
    setSelectedKey(key);
    setTool('select');
  }, []);

  // Keys: role of the selected person; Esc cancels a tool, then the selection.
  const latest = useRef({ selectedPerson, tool, busy: state.busy, change: state.change });
  useEffect(() => {
    latest.current = { selectedPerson, tool, busy: state.busy, change: state.change };
  });
  useEffect(() => {
    if (!active) return;
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT')) return;
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      const now = latest.current;
      if (event.key === 'Escape') {
        if (now.tool !== 'select') setTool('select');
        else setSelectedKey(null);
        return;
      }
      const key = event.key.toLowerCase();
      const person = now.selectedPerson;
      if (person && key in ROLE_KEYS && ELIGIBLE.has(person.class_name) && !now.busy) {
        event.preventDefault();
        void now.change(() => setOffsideRole(incident.id, person.key, ROLE_KEYS[key]));
      }
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [active, incident.id]);

  const pick = (point: { x: number; y: number }) => {
    if (selection === null) return;
    const image = [point.x, point.y] as const;
    if (tool === 'ball') {
      void state.change(() => setBall(incident.id, { image })).then((ok) => ok && choose(BALL_KEY));
    } else if (tool === 'add') {
      let added: string | null = null;
      void state
        .change(async () => {
          const next = await addPerson(incident.id, { image, team: addTeam });
          added = next.selection?.people.find((p) => !people.has(p.key))?.key ?? null;
          return next;
        })
        .then((ok) => ok && choose(added));
    } else if (tool === 'under') {
      void state.change(() => setBall(incident.id, { under_image: image })).then((ok) => ok && setTool('select'));
    } else if (tool === 'mark' && toMark !== null) {
      void state
        .change(() => setMeasuredPart(incident.id, toMark.key, { part: toMark.part, image }))
        .then((ok) => ok && setTool('select'));
    } else if (tool === 'boundary') {
      void state.change(() => setBoundary(incident.id, { image })).then((ok) => ok && setTool('select'));
    } else if (tool === 'place' && selectedPerson !== null) {
      void state.change(() => setPlacement(incident.id, selectedPerson.key, image)).then((ok) => ok && setTool('select'));
    } else {
      setSelectedKey(pickAt(selection, point, unit));
    }
  };

  const placing = tool !== 'select';
  const tools: readonly { tool: Tool; label: string }[] = [
    { tool: 'select', label: 'Select' },
    { tool: 'ball', label: selection?.ball ? 'Move the ball' : 'Put the ball' },
    { tool: 'add', label: 'Add a missed person' },
  ];

  if (status !== null && status.state === 'unavailable') {
    return (
      <section className="frame-panel selection__unavailable" aria-label="Offside selection">
        <p className="frame-tool__error" role="alert">
          {status.reason}
        </p>
        <p className="frame-panel__note">
          The selection is made from this incident’s detections (Player detection) and calibration (Calibration).
        </p>
        <button type="button" onClick={() => void state.reload()} disabled={state.busy}>
          Check again
        </button>
      </section>
    );
  }

  return (
    <div className="selection">
      <div className="selection__views">
        <div className={placing ? 'selection__frame selection__frame--placing' : 'selection__frame'}>
          <div className="selection__tools" role="group" aria-label="Tools">
            {tools.map((t) => (
              <button
                key={t.tool}
                type="button"
                aria-pressed={tool === t.tool}
                disabled={selection === null}
                onClick={() => setTool(t.tool)}
              >
                {t.label}
              </button>
            ))}
            {tool === 'add' ? (
              <label className="selection__add-team">
                in{' '}
                <select
                  aria-label="Team of the added person"
                  value={addTeam === null ? '' : String(addTeam)}
                  onChange={(e) => setAddTeam(e.target.value === '' ? null : (Number(e.target.value) as TeamId))}
                >
                  <option value="">no team</option>
                  <option value="0">Team {teamLetter(0)}</option>
                  <option value="1">Team {teamLetter(1)}</option>
                </select>
              </label>
            ) : null}
          </div>
          <FrameViewport
            src={src}
            width={width}
            height={height}
            alt={`Stored frame of ${incident.video.file_name}`}
            onPick={selection !== null ? pick : undefined}
            isClickable={
              selection !== null ? (point) => placing || pickAt(selection, point, unit) !== null : undefined
            }
            overlay={
              selection !== null ? (
                <>
                  <SelectionOverlay width={width} height={height} selection={selection} selectedKey={selectedKey} marks={marks} />
                  {correcting && camera !== null && boundaryX !== null ? (
                    <FramePlaneOverlay
                      camera={camera}
                      x={boundaryX}
                      pitchWidth={selection.dimensions.width}
                      width={width}
                      height={height}
                    />
                  ) : null}
                  {showReprojection && world.reprojection !== null ? (
                    <ReprojectionOverlay
                      reprojection={world.reprojection}
                      width={width}
                      height={height}
                      selectedKey={selectedKey}
                      interactive
                    />
                  ) : null}
                  {showBodyOverlay && bodyRecord !== null ? (
                    <BodyOverlay
                      record={bodyRecord}
                      width={width}
                      height={height}
                      selectedKey={selectedKey}
                      highlight={highlightUncertain}
                    />
                  ) : null}
                </>
              ) : undefined
            }
          />
          <p className="frame-panel__note" role="note">
            {TOOL_HINT[tool]}
          </p>
        </div>
        <div className="selection__scene">
          {selection !== null ? (
            <IncidentScene
              selection={selection}
              selectedKey={selectedKey}
              onPick={choose}
              aspect={width / height}
              active={active}
              bodies={bodies}
              highlightUncertain={highlightUncertain}
              thresholds={confidenceThresholds}
              world={world.scene}
              reprojection={world.reprojection}
              frameSrc={src}
              plane={offside.result?.line?.world_x_m ?? null}
            />
          ) : (
            <p className="frame-panel__note">{state.busy ? 'Placing the people…' : ''}</p>
          )}
          <p className="frame-panel__note">
            The same people and ball in 3D, in the world frame (metres, x along the pitch from the left goal line,
            y up), with the goals, the recording camera and the offside boundary (yellow). Drag to orbit, scroll to zoom. “Video camera” looks
            through the recording camera (its rotation, focal length and lens): fade the video in over it to compare,
            and turn on Reprojection to see each 3D joint against the player’s 2D landmark.
          </p>
        </div>
      </div>

      <aside className="frame-panel selection__panel" aria-label="Offside selection">
        <div className="frame-panel__row">
          <h2>Offside selection</h2>
          {state.busy ? <span role="status">Working…</span> : null}
        </div>
        {state.error ? (
          <p className="frame-tool__error" role="alert">
            {state.error}
          </p>
        ) : null}
        {selection === null || status === null ? (
          <p className="frame-panel__note">{state.busy ? 'Loading…' : ''}</p>
        ) : (
          <>
            <AttackSection incidentId={incident.id} attack={selection.attack} kits={selection.kits} state={state} />
            {selectedPerson !== null ? (
              <PersonInspector
                key={selectedPerson.key}
                incidentId={incident.id}
                person={selectedPerson}
                member={members.get(selectedPerson.key) ?? null}
                kits={selection.kits}
                state={state}
                tool={tool}
                onTool={setTool}
                onRemoved={() => setSelectedKey(null)}
              />
            ) : selectedKey === BALL_KEY && selection.ball !== null ? (
              <BallInspector
                key={selection.ball.height_m}
                incidentId={incident.id}
                ball={selection.ball}
                automatic={selection.automatic_ball}
                state={state}
                tool={tool}
                onTool={setTool}
              />
            ) : null}
            <MarginPanel offside={offside} people={people} selectedKey={selectedKey} onSelect={choose} />
            <OffsidePanel
              incidentId={incident.id}
              offside={offside}
              people={people}
              selectedKey={selectedKey}
              onSelect={choose}
              state={state}
            />
            <CorrectionsPanel
              incidentId={incident.id}
              status={offside.status}
              selectedKey={selectedKey}
              state={state}
              tool={tool}
              onTool={setTool}
              onSelect={choose}
              onMark={(target) => {
                setToMark(target);
                setTool('mark');
              }}
              onBodies={(bodies) => bodies !== 'none' && setBodyApproach(bodies)}
              open={correcting}
              onOpen={setCorrecting}
            />
            <RoleLists selection={selection} selectedKey={selectedKey} onSelect={choose} />
            {selection.line !== null ? (
              <p className="selection__note">
                Suggestions are measured from{' '}
                {selection.line.by === 'ball'
                  ? 'the ball'
                  : `${selection.line.by === 'only_opponent' ? 'the only opponent in view' : 'the second-last opponent'} (${selection.line.key})`}{' '}
                at x {selection.line.x_m.toFixed(1)} m, by where feet are, with a {selection.settings.margin_m} m
                margin. The offside boundary above is measured on the bodies instead.
              </p>
            ) : null}
            {selection.warnings.length > 0 || status.lost > 0 ? (
              <section className="selection__section" aria-label="Warnings">
                {status.lost > 0 ? (
                  <p className="detection__warning" role="note">
                    {status.lost} correction{status.lost === 1 ? '' : 's'} no longer match a detected person (detected
                    again) and were dropped.
                  </p>
                ) : null}
                {selection.warnings.map((w) => (
                  <p key={w} className="detection__warning" role="note">
                    {w}
                  </p>
                ))}
              </section>
            ) : null}
            <section className="selection__section" aria-label="Positions">
              <p className="selection__note">
                {status.inputs?.placement === 'ground_positions'
                  ? 'People stand where their feet are (ground positions of this frame).'
                  : 'People stand at the bottoms of their boxes.'}
              </p>
              <div className="selection__actions">
                {status.inputs?.placement === 'boxes' ? (
                  <button type="button" disabled={state.busy} onClick={() => void state.findGround()}>
                    Find where they stand (feet)
                  </button>
                ) : null}
                <button type="button" disabled={state.busy} onClick={() => void state.reload()}>
                  Reload
                </button>
                {status.corrected_at !== null ? (
                  <button
                    type="button"
                    disabled={state.busy}
                    onClick={() => {
                      if (window.confirm('Drop every correction of this selection and go back to the system’s?')) {
                        void state.change(() => resetSelection(incident.id));
                      }
                    }}
                  >
                    Reset all corrections
                  </button>
                ) : null}
              </div>
            </section>
            <ReprojectionPanel
              reprojection={world.reprojection}
              selectedKey={selectedKey}
              onSelect={choose}
              showOverlay={showReprojection}
              onShowOverlay={setShowReprojection}
            />
            <BodyPanel
              state={bodyState}
              selectedKey={selectedKey}
              showBodies={showBodies}
              onShowBodies={setShowBodies}
              showOverlay={showBodyOverlay}
              onShowOverlay={setShowBodyOverlay}
              highlight={highlightUncertain}
              onHighlight={setHighlightUncertain}
              approach={bodyApproach}
              onApproach={setBodyApproach}
            />
          </>
        )}
      </aside>
    </div>
  );
}

/** Choose who and what the offside workflow uses, on the frame and in 3D. */
export function SelectionView({ active = true }: { readonly active?: boolean }) {
  const [incident, setIncident] = useState<IncidentRecord | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const generation = useRef(0);

  const open = useCallback(async (incidentId: string) => {
    generation.current += 1;
    const mine = generation.current;
    setLoading(true);
    setError(null);
    try {
      const record = await getIncident(incidentId);
      if (mine === generation.current) setIncident(record);
    } catch (err) {
      if (mine === generation.current) setError(message(err));
    } finally {
      if (mine === generation.current) setLoading(false);
    }
  }, []);

  return (
    <section className="frame-tool" aria-label="Offside selection">
      <header className="frame-tool__header">
        <h1>Offside selection</h1>
        <p className="frame-tool__hint">
          Choose the attacking team and direction, the passer, the attacking players, the potentially relevant
          defenders and the ball. The system suggests them; correct anything on the frame or in the 3D scene.
        </p>
        {error ? (
          <p className="frame-tool__error" role="alert">
            {error}
          </p>
        ) : null}
      </header>
      {loading ? <p role="status">Opening the incident…</p> : null}
      <div className="selection-layout">
        {incident !== null ? (
          <SelectionEditor key={incident.id} incident={incident} active={active} />
        ) : (
          <p className="frame-panel__note">{loading ? '' : 'Choose a stored incident.'}</p>
        )}
        <details className="selection-layout__incidents" open={incident === null}>
          <summary>Incidents</summary>
          <IncidentList active={active} selectedId={incident?.id ?? null} onOpen={(id) => void open(id)} />
        </details>
      </div>
    </section>
  );
}
