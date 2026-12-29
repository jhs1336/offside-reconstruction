/**
 * One incident being worked on: its data, how far it has got, who is
 * looked at, the tool in hand and the display choices. Every part of the
 * screen reads this one object.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { BodyApproach, BodyPeople } from '../../bodies/bodies-api';
import { setMeasuredBodies } from '../../offside/offside-api';
import { dropPreview, projectOf } from '../../projects/projects-api';
import type { AttackerMargin, EligiblePart, OpponentPosition, PastAnswer } from '../../offside/offside-api';
import { cameraSide, scenePitch, sceneFigures, worldBodies } from '../../scene/incident-scene';
import { systemBoundary } from '../../scene/offside-scene';
import { BALL_KEY } from '../../selection/selection';
import type { OffsideSelection, ScenePerson } from '../../selection/selection-api';
import type { TeamId } from '../../teams/teams-api';
import { messageOf, sentence } from '../format';
import { useKept } from '../keep';
import { badgeOf, paintOf, plainName, sidesOf, teamsOf } from '../people';
import { footprint, groundMap, type P2, type Target } from '../pitch';
import { go, type StepId } from '../route';
import { FIRST_LAYOUT, type Layout } from './Panes';
import type { MapPerson } from './PitchMap';
import type { PictureHandle } from './Picture';
import { useSilhouettes, planeOf, type PlacedBody } from './silhouettes';
import { better, stageIn, type Better } from './plan';
import { openUpTo, stateOf, stepIndex, STEPS } from './steps';
import { othersOf } from './distances';
import type { FlightKind } from './flight-path';
import { useAhead } from './use-ahead';
import { useFlight } from './use-flight';
import { useFollow } from './use-follow';
import { bodySeconds, useIncident } from './use-incident';
import { getQuality } from './quality';
import { usePitch } from './use-pitch';
import { useRead } from './use-read';
import { useReferees } from './use-referees';
import { useWorkspace } from './use-workspace';
import { VIEWS, type View } from './views';
import type { Line3d } from './World';

/** How many bodies there will be. */
const bodiesOf = (selection: OffsideSelection | null, who: BodyPeople) =>
  (who === 'all' ? selection?.people.filter((p) => p.origin === 'detection') : selection?.members.filter((m) => m.role !== null))?.length ?? 0;

export const LINE_COLOURS = [['Amber', '#ffb224'], ['Red', '#ff5c4d'], ['Cyan', '#3dd3e8'], ['White', '#ffffff']] as const;
export interface Display {
  readonly plane: boolean;
  readonly distance: boolean;
  /** The distances of the other attackers near the line too. */
  readonly others: boolean;
  readonly numbers: boolean;
  readonly grass: boolean;
  readonly lineColour: string;
  readonly unsure: boolean;
  /** Players drawn in kit, rather than as the bare reconstructed bodies. */
  readonly kit: boolean;
  /** The 3D view buttons without their names. */
  readonly smallViews: boolean;
  /** What the Bodies step draws over the footage. */
  readonly overlay: 'bodies' | 'skeletons' | 'none';
  readonly left: boolean;
  readonly right: boolean;
}
export const FIRST_DISPLAY: Display = {
  plane: true, distance: true, others: true, numbers: true, grass: true, lineColour: LINE_COLOURS[0][1], unsure: false, kit: true, smallViews: false, overlay: 'skeletons', left: true, right: true,
};
/** What the next click (or drag) on the footage does. */
export type Tool =
  /** `is`: the line or corner it is for, chosen before it is placed; without one, the app works out which. */
  | { readonly id: 'line' | 'corner'; readonly is?: string }
  | { readonly id: 'colour' | 'add' | 'ball' | 'under' | 'boundary' }
  | { readonly id: 'place'; readonly key: string }
  | { readonly id: 'part'; readonly key: string; readonly part: EligiblePart };

export function useWork(id: string, routeStep: StepId | null) {
  const saved = useWorkspace(id);
  const { change: keepSaved } = saved;
  const data = useIncident(id, saved.reload);
  const { selection, calibration, incident } = data;
  const result = data.scene.scene?.offside?.result ?? null;
  const inputs = data.scene.scene?.offside?.inputs ?? null;

  // --- how far it has got ---------------------------------------------------
  const { value: kept, change: keepProgress } = saved;
  const loaded = saved.ready && calibration !== undefined && data.detections !== undefined && data.people.status !== null && data.bodies.loaded;
  const progress = {
    calibrated: !!calibration,
    detected: !!data.detections && selection !== null,
    attack: selection?.attack.team != null && selection.attack.direction !== null,
    bodies: data.bodies.made.length > 0,
    skippedBodies: kept.skippedBodies,
  };
  const open = openUpTo(progress, kept.confirmed);
  const wanted = routeStep === null ? (open === 5 ? 5 : Math.min(open, 4)) : stepIndex(routeStep);
  const at = Math.min(wanted, loaded ? open : routeStep === null ? 0 : wanted);
  const step = STEPS[at];
  const staleFrom = data.bodies.stale !== null ? stepIndex('bodies') : null;
  const goTo = useCallback((i: number) => go({ screen: 'incident', id, step: STEPS[i].id }), [id]);
  // The address says which step is really open.
  useEffect(() => {
    if (loaded && routeStep !== step.id) go({ screen: 'incident', id, step: step.id }, true);
  }, [loaded, routeStep, step.id, id]);
  const goOn = () => {
    keepProgress((k) => ({ ...k, confirmed: Math.max(k.confirmed, at + 1) }));
    goTo(at + 1);
  };

  // --- what runs behind the user ----------------------------------------------
  /** No bodies of these people and this pitch yet: whatever helps them is made without asking. A finished incident is left as it is until the user says so. */
  const unfinished = loaded && data.bodies.current.length === 0;
  const status = data.people.status;
  const [fitting, setFitting] = useState(true);
  /** It is known where everyone stands, or that it cannot be. */
  const placedAll = status?.inputs?.placement !== 'boxes' || data.noFeet;
  const follow = useFollow({
    incidentId: id,
    videoId: data.video.status === 'ready' ? (data.video.video?.id ?? null) : null,
    pts: data.video.timeline?.pts ?? null,
    frame: incident?.timing.frame_index ?? null,
    version: JSON.stringify([status?.inputs, status?.corrected_at, data.detections?.created_at, data.bodies.madeAt]),
    calibration: calibration?.updated_at ?? null,
    // The pitch comes first where the two would run at once: the user is looking at it.
    checkMoment: unfinished && at >= stepIndex('pitch') && !fitting,
    followPlay: unfinished && at >= stepIndex('players') && !!calibration && selection !== null && data.job === null && !data.people.busy && placedAll,
    ready: saved.ready,
    held: kept.held,
    keepHeld: (held) => keepProgress((k) => ({ ...k, held })),
    onChange: () => void data.people.reload(),
  });
  const { plan } = follow;

  /** Referees this frame alone took for players, once the seconds around are known. */
  const { changeRole } = data;
  const referees = useReferees({
    id,
    detections: data.detections ?? null,
    tracks: follow.tracks,
    kitsMade: status?.inputs?.teams_created_at ?? null,
    automatic: unfinished,
    busy: data.job !== null || data.people.busy,
    done: kept.referees,
    remember: useCallback((keys: readonly string[]) => keepProgress((k) => ({ ...k, referees: [...k.referees, ...keys] })), [keepProgress]),
    changeRole,
  });

  // --- the pitch ------------------------------------------------------------
  const pitch = usePitch(incident, calibration, step.id === 'pitch', data.automaticReady, data.onCalibrated, { ...follow.alone, can: follow.can });
  if (fitting !== pitch.fitting) setFitting(pitch.fitting);
  const { width, height } = incident?.frame_image ?? { width: 1280, height: 720 };
  /** Between the frame and the ground: as tried in the Pitch step, as saved after it. */
  const map = useMemo(
    () => (step.id === 'pitch' ? (pitch.fit?.map ?? null) : calibration ? groundMap(calibration.homography_pitch_to_image, calibration.homography_image_to_pitch, calibration.lens_k, width, height) : null),
    [step.id, pitch.fit, calibration, width, height],
  );
  const dimensions = (step.id === 'pitch' ? pitch.fit?.dimensions : null) ?? selection?.dimensions ?? pitch.dimensions;
  const seen = useMemo(() => (map === null || dimensions === null ? [] : footprint(map, dimensions)), [map, dimensions]);
  const side = step.id === 'pitch' || selection?.camera == null || dimensions === null ? pitch.side : cameraSide(selection.camera.position_m[2], scenePitch(dimensions));

  // --- people, their names and colours ---------------------------------------
  const { names } = kept;
  const rename = useCallback((key: string, name: string) => keepSaved((k) => ({ ...k, names: { ...k.names, [key]: name } })), [keepSaved]);
  const kitsKey = JSON.stringify(selection?.kits ?? []);
  const teams = useMemo(() => teamsOf(JSON.parse(kitsKey), names), [kitsKey, names]);
  const byKey = useMemo(() => new Map((selection?.people ?? []).map((p) => [p.key, p])), [selection]);
  const nameOf = useCallback(
    (key: string | null) => {
      if (key === null) return 'nobody';
      if (key === BALL_KEY) return 'the ball';
      const p = byKey.get(key);
      return names[key]?.trim() || (p ? plainName(p) : 'someone');
    },
    [names, byKey],
  );
  const early = at < stepIndex('teams');
  const paint = useCallback((p: ScenePerson) => paintOf(p, early ? null : teams), [early, teams]);
  const opponents = useMemo(() => new Map<string, OpponentPosition>((inputs?.opponents ?? []).map((o) => [o.key, o])), [inputs]);
  const margins = useMemo(() => new Map<string, AttackerMargin>((result?.attackers ?? []).map((a) => [a.key, a])), [result]);
  const opponentKeys = useMemo(() => new Set(opponents.keys()), [opponents]);
  const sides = useMemo(() => (selection === null ? null : sidesOf(selection, opponentKeys)), [selection, opponentKeys]);

  // --- who is looked at -------------------------------------------------------
  const [chosen, setChosen] = useState<string | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const [lit, setLit] = useState<string | null>(null);
  const [lastAttacker, setLastAttacker] = useState<string | null>(null);
  /** Whom the pass was for, by the user or likely enough to be looked at first. */
  const receiver = selection?.receiver != null && (selection.receiver.source === 'corrected' || selection.receiver.sure) ? selection.receiver.key : null;
  /** The attacker the offside picture is about: the one picked, else whom the pass was for, else the one chosen in the selection, else the most forward. */
  const attacker = (chosen !== null ? margins.get(chosen) : undefined) ?? (lastAttacker !== null ? margins.get(lastAttacker) : undefined) ?? (receiver !== null ? margins.get(receiver) : undefined) ?? result?.attackers.find((a) => a.selected) ?? result?.attackers[0] ?? null;
  const exists = chosen !== null && (chosen === BALL_KEY ? selection?.ball != null : byKey.has(chosen));
  const first = step.id === 'offside' ? null : (receiver ?? selection?.members.find((m) => m.role === 'attacker')?.key ?? selection?.people[0]?.key ?? null);
  const current = exists ? chosen : (attacker?.key ?? first);
  const pick = useCallback((key: string) => setChosen(key), []);
  if (attacker !== null && chosen === attacker.key && lastAttacker !== chosen) setLastAttacker(chosen);

  const [tool, setTool] = useState<Tool | null>(null);
  /** What there is to confirm is open. With a tool in the hand it makes way, and comes back after it. */
  const [asking, setAskingOnly] = useState(false);
  const setAsking = useCallback((on: boolean) => {
    if (on) setTool(null);
    setAskingOnly(on);
  }, []);
  /** The Pitch step's footage without what is drawn on it, to see the paint underneath. */
  const [linesHidden, setLinesHidden] = useState(false);
  const [onStep, setOnStep] = useState(step.id);
  if (onStep !== step.id) {
    setOnStep(step.id);
    setTool(null);
    setAskingOnly(false);
    setHover(null);
    setLit(null);
    setLinesHidden(false);
  }

  // --- display ------------------------------------------------------------------
  const [display, keepDisplay] = useKept<Display>('display', FIRST_DISPLAY);
  const show = useCallback((part: Partial<Display>) => keepDisplay((d) => ({ ...d, ...part })), [keepDisplay]);
  const others = useMemo(() => (display.others ? othersOf(result?.attackers ?? [], attacker, hover) : []), [display.others, result, attacker, hover]);
  const [layout, keepLayout] = useKept<Layout>('layout', FIRST_LAYOUT);
  const setLayout = useCallback((part: Partial<Layout>) => keepLayout((l) => ({ ...l, ...part })), [keepLayout]);
  const [view, setViewOnly] = useState<{ readonly id: View; readonly turn: number }>({ id: 'behind', turn: 0 });
  const setView = useCallback((v: View) => setViewOnly((before) => ({ id: v, turn: before.turn + 1 })), []);
  const building = data.job?.id === 'bodies';
  // Bodies wait until the play has been followed: who is in the air decides where their body goes, and both need the graphics card.
  const [queued, setQueued] = useState<{ readonly approach: BodyApproach; readonly who: BodyPeople; readonly frames: number; readonly ifNeeded: boolean } | null>(null);
  const [bodyFrames, keepBodyFrames] = useKept('bodyFrames', 0);
  /** Why there cannot be any here (null: there can). */
  const noBodies = selection === null || progress.bodies ? null
    : selection.camera === null ? 'No camera could be worked out from the pitch, and bodies are placed through it.'
      : bodiesOf(selection, 'all') === 0 ? 'Bodies are made from the outlines of the people the app found, and everyone here was added by you.' : null;
  // At the Bodies step the rebuild starts by itself, once: whoever calls it off, or stops it, starts it when they like.
  const [begun, setBegun] = useState(false);
  const none = loaded && selection !== null && !progress.bodies && !kept.skippedBodies && !kept.held && noBodies === null && data.job === null;
  if (none && queued === null && !begun && step.id === 'bodies') {
    setBegun(true);
    setQueued({ approach: data.bodies.method, who: 'all', frames: bodyFrames, ifNeeded: false });
  }
  // Its work is done ahead: beside following the ball, or after that while there is no hurry. By then it is known who is in the air. Whoever is corrected later is made again in the rebuild.
  const besideBall = follow.running?.part === 'ball' && (queued === null || (queued.approach === 'hybrid' && queued.frames === 0));
  const spare = follow.settled && follow.left.length === 0 && queued === null && at < stepIndex('bodies');
  const early3d = none && (besideBall || spare) && at >= stepIndex('players') && bodyFrames === 0 && data.bodies.method === 'hybrid' && placedAll && !referees.pending && !data.people.busy;
  const ahead = useAhead({
    incidentId: id,
    due: early3d ? JSON.stringify([status?.inputs?.detections_created_at, status?.inputs?.calibration_updated_at]) : null,
    usual: bodySeconds('hybrid', bodiesOf(selection, 'all'), 0),
    onMade: data.people.reload,
  });
  const due = queued !== null && follow.settled && !referees.pending && data.job === null && !data.people.busy ? queued : null;
  const { build } = data;
  const bodiesState = stageIn(plan, 'bodies')?.state;
  const anyMade = progress.bodies;
  useEffect(() => {
    if (due === null) return;
    setQueued(null);
    if (due.ifNeeded && bodiesState === 'done') return;
    // The first bodies of this incident are flown into when they are there, and so is its line.
    keepProgress((k) => ({ ...k, skippedBodies: false, flights: anyMade ? k.flights : ['bodies', 'offside'] }));
    void build(due.approach, due.who, bodiesOf(selection, due.who), due.approach === 'hybrid' ? due.frames : 0, ahead.ready);
  }, [due, bodiesState, anyMade, build, selection, keepProgress, ahead.ready]);
  /** What came of going back to an earlier answer last. */
  const [returned, setReturned] = useState<{ readonly lost: number; readonly error: string | null } | null>(null);
  const { goBack } = data;
  const returnTo = async (past: PastAnswer) => {
    setReturned(null);
    try {
      const { changed, lost } = await goBack(past.number);
      setReturned({ lost, error: null });
      // Another pitch, or other people, and the bodies are out of date: that answer had its own.
      if (past.approach !== null && changed.some((part) => part === 'pitch' || part === 'people')) {
        setQueued({ approach: past.approach, who: data.bodyRecord?.people ?? 'all', frames: bodyFrames, ifNeeded: true });
      }
    } catch (err) {
      setReturned({ lost: 0, error: messageOf(err) });
    }
  };
  // Everything was made again behind the parts that are followed here.
  const refreshing = data.job?.id === 'refresh';
  const wasRefreshing = useRef(false);
  const { readAgain } = follow;
  const latestRead = useRef(readAgain);
  useEffect(() => {
    latestRead.current = readAgain;
  });
  useEffect(() => {
    if (wasRefreshing.current && !refreshing) void latestRead.current();
    wasRefreshing.current = refreshing;
  }, [refreshing]);
  const has3d = data.scene.scene !== null && (progress.bodies || kept.skippedBodies) && at >= stepIndex('teams') && !(building && data.bodies.made.length === 0);

  // --- the bodies and the plane, as the camera sees them ----------------------------
  const scene = data.scene.scene;
  const world = scene?.world ?? null;
  const meshes = data.scene.meshes;
  const line = result?.line ?? null;
  const flights = useFlight({
    step: step.id,
    due: kept.flights,
    ready: has3d && !building && !data.scene.busy && !data.people.busy && data.bodies.stale === null && world?.camera != null
      && (scene?.bodies === null ? kept.skippedBodies : meshes !== null) && (step.id !== 'offside' || (attacker !== null && line !== null)),
    flown: useCallback((kind: FlightKind) => keepProgress((k) => ({ ...k, flights: k.flights.filter((f) => f !== kind && kind !== 'offside') })), [keepProgress]),
  });
  /** The first bodies are shown by flying to them: until then the footage stays as it was. */
  const heldBack = flights.awaited && world?.camera != null && data.bodies.stale === null;
  const shown: Layout['show'] = !has3d || (heldBack && step.id === 'bodies') ? 'footage' : layout.show;
  const ownLine = systemBoundary(scene?.offside ?? null);
  /** The same object while the line is the same, so that the 3D does not redraw for nothing. */
  const line3d = useMemo<Line3d | null>(() => {
    if (line === null) return null;
    const [x, y, z] = line.point_m;
    return { x: line.world_x_m, own: ownLine, at: line.set_by === 'user' ? null : [x, line.set_by === 'ball' ? y + 0.2 : 1.9, z] };
  }, [line, ownLine]);
  const placed = useMemo<readonly PlacedBody[] | null>(() => {
    if (scene === null || meshes === null) return null;
    const who = new Map(scene.selection.people.map((p) => [p.key, p]));
    return sceneFigures(scene.selection, null, worldBodies(scene.world, meshes), scene.world).flatMap((f) =>
      f.body === null ? [] : [{ key: f.key, geometry: f.body, offset: f.bodyOffset, colour: paintOf(who.get(f.key)!, teams).fill }],
    );
  }, [scene, meshes, teams]);
  /** There are bodies to look at: made, not being made again, and not out of date. */
  const hasBodies = data.bodies.current.length > 0 && !building;
  const drawBodies = step.id === 'bodies' || step.id === 'offside';
  const silhouettes = useSilhouettes(world?.camera ?? null, drawBodies ? placed : null, line?.world_x_m ?? null);
  const playZ = attacker?.leading.point.world_m[2] ?? line?.point_m[2] ?? null;
  const plane = useMemo(
    () => (world?.camera && line !== null ? planeOf(world.camera, line.world_x_m, world.dimensions.width, playZ === null ? world.dimensions.width / 2 : Math.round(playZ)) : null),
    [world, line, playZ],
  );

  const mapPeople = useMemo<readonly MapPerson[]>(
    () => (selection?.people ?? []).map((p) => ({ key: p.key, name: nameOf(p.key), badge: badgeOf(p), at: p.pitch_m as P2, paint: paint(p) })),
    [selection, nameOf, paint],
  );

  /** The touch found near the chosen frame, unless the user has said theirs is right. */
  const suggestedMoment = kept.momentKept ? null : (plan?.suggested_moment ?? null);
  const best = better(plan);
  const improvement: Better | null =
    best?.id === 'pitch' ? best
      // What is missing is being made already, or cannot be.
      : unfinished || queued !== null || building || !follow.settled || (best?.id !== 'bodies' && !follow.can) ? null : best;
  /** Steps with something worth a look, and what. */
  const looks: Partial<Record<StepId, string>> = {
    moment: suggestedMoment ? (stageIn(plan, 'moment')?.reason ?? undefined) : undefined,
    pitch: calibration && stageIn(plan, 'pitch')?.state === 'improvable' ? (stageIn(plan, 'pitch')?.reason ?? undefined) : undefined,
  };

  // --- how good the reconstruction is ---------------------------------------------
  const offside = scene?.offside ?? null;
  const about = attacker?.key ?? null;
  const settledAnswer = offside !== null && !data.scene.busy && !data.people.busy && data.bodies.stale === null;
  /** Judged again with every answer; what could be confirmed is for whoever is looked at. */
  const judging = useMemo(() => ({ offside, about, plan }), [offside, about, plan]);
  const { value: quality } = useRead(judging, settledAnswer && plan !== null && (step.id === 'teams' || step.id === 'offside') ? (signal) => getQuality(id, about, signal) : null);

  const skipBodies = (skip: boolean) => {
    if (skip) {
      setQueued(null);
      void ahead.stop();
    }
    keepProgress((k) => ({ ...k, confirmed: skip ? 5 : k.confirmed, skippedBodies: skip, flights: skip && k.confirmed < 5 ? ['offside'] : k.flights }));
    if (skip) goTo(5);
  };

  return {
    ...data,
    error: data.error ?? saved.error,
    /** Why the last name, or step gone on to, could not be saved yet. */
    unsaved: saved.unsaved,
    /** Have everything the user did saved now. */
    saveNow: saved.flush,
    follow, plan, suggestedMoment, improvement, looks, unfinished, referees,
    /** The backend's sentences, with everyone's and both teams' names in place of its own. */
    say: (text: string) =>
      sentence(text.replace(/\b(det|man)_\d+\b/g, (key) => nameOf(key)).replace(/\bTeam ([AB])\b/g, (_, t: string) => teams.nameOf(t === 'A' ? 0 : 1)).replace(/\(system: /g, '(found: ')),
    /** The ± then no longer allows for the other frame: worked out again once the backend knows. */
    keepMoment: () => {
      keepProgress((k) => ({ ...k, momentKept: true }));
      void saved.flush().then(data.scene.reload);
    },
    /** Make whatever is missing or out of date, in order, then the bodies if that changed what they rest on. */
    improve: () => {
      if (improvement?.id === 'pitch') goTo(stepIndex('pitch'));
      else {
        follow.start();
        setQueued({ approach: data.bodies.method, who: data.bodyRecord?.people ?? 'all', frames: bodyFrames, ifNeeded: true });
      }
    },
    step, at, open, loaded, progress, staleFrom,
    stateOf: (i: number) => stateOf(i, open, staleFrom),
    goTo, goOn,
    quality,
    pitch, map, seen, side, dimensions, width, height,
    noBodies,
    ahead,
    /** Measure everyone where they stand. Bodies that are out of date are left out of it until they are made again. */
    goWithoutBodies: () => void (async () => {
      if (progress.bodies && !(await data.people.change(() => setMeasuredBodies(id, 'none')))) return;
      // Quick bodies made outside the app: everyone would be measured on them, for no verdict.
      if (data.quickOnes) await dropPreview(await projectOf(id)).then(data.people.reload).catch(() => undefined);
      skipBodies(true);
    })(),
    names, rename, nameOf, teams, paint, byKey, sides, opponents, margins,
    teamName: (team: TeamId | null) => (team === null ? 'Nobody' : teams.nameOf(team)),
    current, person: current === null ? null : (byKey.get(current) ?? null), attacker, others, pick, hover, setHover, lit, setLit,
    tool, setTool,
    asking: asking && tool === null,
    setAsking,
    linesHidden,
    hideLines: (hide: boolean) => {
      // What is picked stays in sight: to hide everything, nothing is.
      if (hide) pitch.pick(null);
      setLinesHidden(hide);
    },
    /** A line or corner of the pitch in the hand: the next drag or click on the footage places it. */
    take: ({ kind, id: is }: Target) => {
      pitch.pick(pitch.drawn.find((d) => d.is === is)?.n ?? null);
      setTool({ id: kind === 'line' ? 'line' : 'corner', is });
    },
    display, show, layout, setLayout, view, setView, views: VIEWS, has3d, shown, building, hasBodies,
    ...flights, heldBack,
    /** Into the 3D once more. It ends in the view that is open, or beside the pitch if that is where it starts. */
    fly: () => {
      setView(view.id === 'camera' ? 'behind' : view.id);
      flights.fly();
    },
    scene3d: scene, meshes, offside, inputs, result, line, line3d, silhouettes, plane, mapPeople,
    /** Rebuild the bodies, as soon as nothing they rest on is still being made. */
    rebuild: (approach: BodyApproach, who: BodyPeople = 'all') => setQueued({ approach, who, frames: bodyFrames, ifNeeded: false }),
    queued: queued !== null,
    returnTo, returned,
    /** Something is being made or changed: nothing that changes everything can start. */
    settling: data.job !== null || queued !== null || data.people.busy || follow.running !== null,
    /** Seconds the rebuild that is lined up usually takes. */
    queuedUsual: queued === null ? null : bodySeconds(queued.approach, bodiesOf(selection, queued.who), queued.approach === 'hybrid' ? queued.frames : 0, ahead.ready),
    /** Stop something that runs, and what was to come after it. */
    stop: (what: string) => {
      if (what === data.job?.id) return void data.stopJob();
      if (what === 'ahead') return void ahead.stop();
      setQueued(null);
      // Looked at for the pitch alone: following the play has not begun.
      void follow.stop(!pitch.lookingAround);
    },
    cancelRebuild: () => setQueued(null),
    /** Frames either side the bodies are fitted over too. */
    bodyFrames,
    setBodyFrames: (n: number) => keepBodyFrames(() => n),
    picture: useRef<PictureHandle | null>(null),
  };
}
export type Work = ReturnType<typeof useWork>;
export interface WorkProps {
  readonly work: Work;
}
