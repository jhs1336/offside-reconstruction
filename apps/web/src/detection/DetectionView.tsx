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
  resetRole,
  runDetection,
  setRole,
  warmUpDetection,
  type Detection,
  type DetectionRecord,
  type DetectionStatus,
  type PersonRole,
} from './detection-api';
import {
  CLASS_COLOUR,
  CLASS_LABEL,
  CLASS_ORDER,
  countByClass,
  isShown,
  kitGroupLabel,
  personAt,
  RULE_LABEL,
  runnerUp,
  thresholdFor,
} from './detection';
import { DetectionOverlay, type DetectionLayers } from './DetectionOverlay';
import { RoleMenu } from './RoleMenu';
import { TeamChoice } from '../teams/TeamChoice';
import { TeamSummary } from '../teams/TeamSummary';
import { membersByKey, NO_TEAM_COLOUR, REASON_LABEL, TEAM_COLOUR, teamLetter } from '../teams/teams-api';
import { useFrameTeams } from '../teams/use-teams';
import { GroundOverlay } from '../ground/GroundOverlay';
import { GroundSummary } from '../ground/GroundSummary';
import { useFrameGround } from '../ground/use-ground-positions';
import '../ground/ground.css';
import { PoseOverlay } from '../pose/PoseOverlay';
import { countByStatus, STATUS_LABEL } from '../pose/pose-api';
import { useFrameLandmarks } from '../pose/use-pose-landmarks';
import '../pose/pose.css';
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
  /** The role menu: which person, and where the click was in the frame area. */
  const [menu, setMenu] = useState<{ id: string; x: number; y: number; w: number; h: number } | null>(null);
  const [saving, setSaving] = useState(false);
  const [colourByTeam, setColourByTeam] = useState(true);
  const area = useRef<HTMLDivElement>(null);
  const lastClick = useRef({ x: 0, y: 0, w: 0, h: 0 });
  const src = useLoadedImage(incidentFrameUrl(incident.id));
  const { width, height } = incident.frame_image;
  const teams = useFrameTeams(incident.id, record);
  const ground = useFrameGround(incident.id, record === null ? null : `${record.created_at}|${record.corrected_at ?? ''}`);
  const [showGround, setShowGround] = useState(true);
  const pose = useFrameLandmarks(incident.id, record === null ? null : `${record.created_at}|${record.corrected_at ?? ''}`);
  const [showPose, setShowPose] = useState(true);
  const [showUnseen, setShowUnseen] = useState(false);
  const [poseModel, setPoseModel] = useState<string>('');

  const run = useCallback(async () => {
    setRunning(true);
    setError(null);
    try {
      setRecord(await runDetection(incident.id));
      setSelectedId(null);
      setMenu(null);
    } catch (err) {
      setError(message(err));
    } finally {
      setRunning(false);
    }
  }, [incident.id]);

  const changeRole = useCallback(
    async (detectionId: string, role: PersonRole | null) => {
      setSaving(true);
      setError(null);
      try {
        setRecord(
          role === null ? await resetRole(incident.id, detectionId) : await setRole(incident.id, detectionId, role),
        );
        setMenu(null);
      } catch (err) {
        setError(message(err));
      } finally {
        setSaving(false);
      }
    },
    [incident.id],
  );
  const closeMenu = useCallback(() => setMenu(null), []);

  const result = record?.result ?? null;
  const detector = result?.detector ?? null;
  const teamResult = teams.record?.result ?? null;
  const members = useMemo(() => membersByKey(teamResult), [teamResult]);
  const byTeam = colourByTeam && teamResult !== null;
  const teamColour = useCallback(
    (d: Detection) => {
      const team = members.get(d.id)?.team;
      return team === 0 || team === 1 ? TEAM_COLOUR[team] : NO_TEAM_COLOUR;
    },
    [members],
  );
  const teamSuffix = useCallback(
    (d: Detection) => {
      const m = members.get(d.id);
      return m && m.team !== null ? ` · ${teamLetter(m.team)}${m.uncertain ? '?' : ''}` : '';
    },
    [members],
  );
  const uncertainIds = useMemo(
    () => new Set([...members.values()].filter((m) => m.uncertain).map((m) => m.key)),
    [members],
  );
  const hasMeasured = detector?.thresholds != null;
  const useMeasured = measured && hasMeasured;
  const [shown, faint] = useMemo(() => {
    if (result === null) return [[], []];
    const on = result.detections.filter((d) => isShown(d, result.detector, useMeasured, minimum));
    const off = result.detections.filter((d) => !isShown(d, result.detector, useMeasured, minimum));
    return [on, off];
  }, [result, useMeasured, minimum]);
  const counts = countByClass(shown);
  const shownIds = useMemo(() => new Set(shown.map((d) => d.id)), [shown]);
  const menuDetection = menu === null ? null : (result?.detections.find((d) => d.id === menu.id) ?? null);
  // A faint person picked from the frame is drawn while its menu is open.
  const drawnShown = menuDetection && !shownIds.has(menuDetection.id) ? [...shown, menuDetection] : shown;

  const pick = (point: { x: number; y: number }) => {
    if (result === null) return;
    const hit = personAt(result.detections, point, shownIds);
    setSelectedId(hit?.id ?? null);
    setMenu(hit === null ? null : { id: hit.id, ...lastClick.current });
  };
  const classes = CLASS_ORDER.filter((c) => detector?.classes.includes(c) || counts.has(c));
  const groundRecord = ground.status?.record ?? null;
  const groundPositions = useMemo(
    () => (groundRecord?.result.positions ?? []).filter((p) => shownIds.has(p.id)).map((p) => ({ key: p.id, label: p.id, position: p })),
    [groundRecord, shownIds],
  );
  const poseRecord = pose.status?.record ?? null;
  const posePeople = useMemo(
    () => (poseRecord?.result.people ?? []).filter((p) => shownIds.has(p.id)),
    [poseRecord, shownIds],
  );
  const poseCounts = countByStatus(posePeople);

  return (
    <div className="detection">
      <div className="detection__frame">
        <div
          ref={area}
          className="detection__frame-area"
          onPointerUpCapture={(event) => {
            const rect = area.current?.getBoundingClientRect();
            if (rect) {
              lastClick.current = {
                x: event.clientX - rect.left,
                y: event.clientY - rect.top,
                w: rect.width,
                h: rect.height,
              };
            }
          }}
        >
          <FrameViewport
            src={src}
            width={width}
            height={height}
            alt={`Stored frame of ${incident.video.file_name}`}
            onPick={result !== null ? pick : undefined}
            isClickable={result !== null ? (point) => personAt(result.detections, point, shownIds) !== null : undefined}
            overlay={
              result !== null ? (
                <>
                <DetectionOverlay
                  width={width}
                  height={height}
                  shown={drawnShown}
                  faint={showBelow ? faint.filter((d) => d.id !== menuDetection?.id) : []}
                  layers={layers}
                  selectedId={selectedId}
                  colourOf={byTeam ? teamColour : undefined}
                  suffixOf={teamResult !== null ? teamSuffix : undefined}
                  dashed={byTeam ? uncertainIds : undefined}
                />
                {showPose && poseRecord !== null && posePeople.length > 0 ? (
                  <PoseOverlay
                    width={width}
                    height={height}
                    landmarks={poseRecord.result.model.landmarks}
                    people={posePeople}
                    threshold={poseRecord.result.model.confidence_threshold}
                    showUnseen={showUnseen}
                    selected={selectedId}
                  />
                ) : null}
                {showGround && groundPositions.length > 0 ? (
                  <GroundOverlay width={width} height={height} positions={groundPositions} selected={selectedId} />
                ) : null}
                </>
              ) : undefined
            }
          />
          {menu !== null && menuDetection !== null ? (
            <RoleMenu
              detection={menuDetection}
              x={menu.x}
              y={menu.y}
              areaWidth={menu.w}
              areaHeight={menu.h}
              shown={shownIds.has(menuDetection.id)}
              busy={saving}
              onChoose={(role) => void changeRole(menuDetection.id, role)}
              onReset={() => void changeRole(menuDetection.id, null)}
              onClose={closeMenu}
              extra={
                teamResult !== null ? (
                  <div className="role-menu__team">
                    <p className="role-menu__note">Team</p>
                    <TeamChoice
                      member={members.get(menuDetection.id) ?? null}
                      kits={teamResult.teams}
                      busy={teams.busy}
                      label={`Team of ${menuDetection.id}`}
                      onChoose={(team) => void teams.setTeam(menuDetection.id, team).then(closeMenu)}
                      onReset={() => void teams.resetTeam(menuDetection.id).then(closeMenu)}
                    />
                  </div>
                ) : undefined
              }
            />
          ) : null}
        </div>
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
            <p className="frame-panel__note" role="note" aria-label="Correcting roles">
              Click a person on the frame to change their role or team.
            </p>
            {result.kit_check ? (
              <p className="frame-panel__note" role="note" aria-label="Kit check">
                Roles were checked against the kits in the frame: {result.kit_check.changed} of{' '}
                {result.kit_check.people} changed from the network’s label;{' '}
                {result.kit_check.kit_groups} team kit{result.kit_check.kit_groups === 1 ? '' : 's'} found.
                {result.kit_check.positions
                  ? ' Pitch positions from this frame’s calibration told goalkeepers from referees.'
                  : ' Calibrate this frame and detect again to tell goalkeepers from referees by where they stand.'}
              </p>
            ) : null}
            <section className="detection__teams" aria-label="Teams">
              <h3>Teams</h3>
              {teams.error ? (
                <p className="frame-tool__error" role="alert">
                  {teams.error}
                </p>
              ) : null}
              {teamResult === null ? (
                <p className="frame-panel__note">{teams.busy ? 'Finding the teams…' : 'No teams yet.'}</p>
              ) : (
                <TeamSummary result={teamResult} />
              )}
            </section>
            <section className="detection__teams" aria-label="Ground positions">
              <div className="frame-panel__row">
                <h3>Ground positions</h3>
                <button type="button" onClick={() => void ground.run()} disabled={ground.busy}>
                  {ground.busy ? 'Finding feet…' : groundRecord === null ? 'Find where they stand' : 'Find again'}
                </button>
              </div>
              {ground.error ? (
                <p className="frame-tool__error" role="alert">
                  {ground.error}
                </p>
              ) : null}
              {groundRecord === null ? (
                <p className="frame-panel__note">
                  Each person is put on the pitch from their feet (body keypoints) through this frame’s
                  calibration, not from the bottom of their box. Needs a calibration.
                </p>
              ) : (
                <>
                  {ground.status?.state === 'stale' ? (
                    <p className="detection__warning" role="note">
                      The detections or the calibration changed since; find them again.
                    </p>
                  ) : null}
                  {groundRecord.result.warnings.map((w) => (
                    <p key={w} className="detection__warning" role="note">
                      {w}
                    </p>
                  ))}
                  <GroundSummary positions={groundPositions} />
                  <p className="frame-panel__note">
                    Through the calibration’s {groundRecord.result.projection.kind}. One frame cannot tell a lifted
                    foot from a planted one; track the people for that.
                  </p>
                </>
              )}
            </section>
            <section className="detection__teams" aria-label="Body landmarks">
              <div className="frame-panel__row">
                <h3>Body landmarks</h3>
                <button type="button" onClick={() => void pose.run(poseModel || undefined)} disabled={pose.busy}>
                  {pose.busy ? 'Finding landmarks…' : poseRecord === null ? 'Find landmarks' : 'Find again'}
                </button>
              </div>
              {pose.models.length > 0 ? (
                <label className="frame-panel__note">
                  Model{' '}
                  <select value={poseModel} onChange={(e) => setPoseModel(e.target.value)} aria-label="Pose model">
                    {pose.models.map((m) => (
                      <option key={m.name} value={m.default ? '' : m.name}>
                        {m.name}
                        {m.default ? ' (default)' : ''}
                        {m.missing.length > 0 ? ` – no ${m.missing.join(', ')}` : ''}
                        {m.installed ? '' : ' – downloads first'}
                      </option>
                    ))}
                  </select>
                </label>
              ) : null}
              {pose.error ? (
                <p className="frame-tool__error" role="alert">
                  {pose.error}
                </p>
              ) : null}
              {poseRecord === null ? (
                <p className="frame-panel__note">
                  Head, neck, shoulders, elbows, wrists, hips, knees, ankles and feet of every detected person,
                  each checked against the person’s mask. A 3D reconstruction must project back onto them.
                </p>
              ) : (
                <>
                  {pose.status?.state === 'stale' ? (
                    <p className="detection__warning" role="note">
                      The detections changed since; find the landmarks again.
                    </p>
                  ) : null}
                  <ul className="pose-summary__counts" aria-label="Landmark checks">
                    {(['clear', 'crowded', 'sparse', 'doubtful'] as const).map((s) => (
                      <li key={s}>
                        {poseCounts[s]} {STATUS_LABEL[s]}
                      </li>
                    ))}
                  </ul>
                  <p className="frame-panel__note">
                    {poseRecord.result.model.name} on {poseRecord.result.model.device}, {poseRecord.result.elapsed_s.toFixed(2)} s.
                    Seen: confidence ≥ {poseRecord.result.model.confidence_threshold.toFixed(2)}.
                  </p>
                </>
              )}
            </section>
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
              <label>
                <input
                  type="checkbox"
                  checked={colourByTeam}
                  disabled={teamResult === null}
                  onChange={(e) => setColourByTeam(e.target.checked)}
                />{' '}
                Colour by team (close calls dashed)
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={showGround}
                  disabled={groundRecord === null}
                  onChange={(e) => setShowGround(e.target.checked)}
                />{' '}
                Ground positions
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={showPose}
                  disabled={poseRecord === null}
                  onChange={(e) => setShowPose(e.target.checked)}
                />{' '}
                Body landmarks
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={showUnseen}
                  disabled={poseRecord === null}
                  onChange={(e) => setShowUnseen(e.target.checked)}
                />{' '}
                Unsure landmarks (faint)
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
                  <th scope="col" title="The frame's main kit groups (the teams); – for a kit in neither">
                    Kit
                  </th>
                  <th scope="col" title="The player's team from clothing colour (? a close call, ✎ set by you)">
                    Team
                  </th>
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
                      {d.source === 'corrected' && d.automatic_class ? (
                        <span className="frame-panel__note" title="Set by you">
                          {' '}
                          (set by you; was {d.automatic_class})
                        </span>
                      ) : d.network_class ? (
                        <span className="frame-panel__note" title="Changed by the kit check">
                          {' '}
                          (network: {d.network_class}
                          {d.role_rule ? `; ${RULE_LABEL[d.role_rule]}` : ''})
                        </span>
                      ) : null}
                      {d.merged_duplicates ? (
                        <span className="frame-panel__note" title="Duplicate detections of this person merged into it">
                          {' '}
                          (+{d.merged_duplicates} merged)
                        </span>
                      ) : null}
                    </td>
                    <td>{kitGroupLabel(d.kit_group)}</td>
                    <td>
                      {(() => {
                        const m = members.get(d.id);
                        if (!m) return '–';
                        const title =
                          m.team === null && m.reason
                            ? REASON_LABEL[m.reason]
                            : m.margin !== null
                              ? `margin ${m.margin.toFixed(2)}`
                              : undefined;
                        return (
                          <span title={title}>
                            {teamLetter(m.team)}
                            {m.uncertain ? <span className="team-uncertain">?</span> : null}
                            {m.source === 'corrected' ? ' ✎' : ''}
                          </span>
                        );
                      })()}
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
