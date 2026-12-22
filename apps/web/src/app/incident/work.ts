/**
 * One incident being worked on: its data, how far it has got, who is
 * looked at, the tool in hand and the display choices. Every part of the
 * screen reads this one object.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { BodyApproach, BodyPeople } from '../../bodies/bodies-api';
import type { AttackerMargin, EligiblePart, OpponentPosition } from '../../offside/offside-api';
import { cameraSide, scenePitch, sceneFigures, worldBodies } from '../../scene/incident-scene';
import { systemBoundary } from '../../scene/offside-scene';
import { BALL_KEY } from '../../selection/selection';
import type { ScenePerson } from '../../selection/selection-api';
import type { TeamId } from '../../teams/teams-api';
import { useKept } from '../keep';
import { badgeOf, paintOf, plainName, sidesOf, teamsOf } from '../people';
import { footprint, groundMap, type P2 } from '../pitch';
import { go, type StepId } from '../route';
import { FIRST_LAYOUT, type Layout } from './Panes';
import type { MapPerson } from './PitchMap';
import type { PictureHandle } from './Picture';
import { useSilhouettes, planeOf, type PlacedBody } from './silhouettes';
import { openUpTo, stateOf, stepIndex, STEPS } from './steps';
import { useIncident } from './use-incident';
import { usePitch } from './use-pitch';
import { VIEWS, type View } from './views';

export const LINE_COLOURS = [['Amber', '#ffb224'], ['Red', '#ff5c4d'], ['Cyan', '#3dd3e8'], ['White', '#ffffff']] as const;
export interface Display {
  readonly plane: boolean;
  readonly distance: boolean;
  readonly numbers: boolean;
  readonly grass: boolean;
  readonly lineColour: string;
  readonly unsure: boolean;
  /** The 3D view buttons without their names. */
  readonly smallViews: boolean;
  /** Bodies over the footage, rather than skeletons. */
  readonly bodies: boolean;
  readonly left: boolean;
  readonly right: boolean;
}
export const FIRST_DISPLAY: Display = {
  plane: true, distance: true, numbers: true, grass: true, lineColour: LINE_COLOURS[0][1], unsure: false, smallViews: false, bodies: true, left: true, right: true,
};
/** What the next click (or drag) on the footage does. */
export type Tool =
  | { readonly id: 'line' | 'corner' | 'colour' | 'add' | 'ball' | 'under' | 'boundary' }
  | { readonly id: 'place'; readonly key: string }
  | { readonly id: 'part'; readonly key: string; readonly part: EligiblePart };

export function useWork(id: string, routeStep: StepId | null) {
  const data = useIncident(id);
  const { selection, calibration, incident } = data;
  const result = data.scene.scene?.offside?.result ?? null;
  const inputs = data.scene.scene?.offside?.inputs ?? null;

  // --- how far it has got ---------------------------------------------------
  const [kept, keepProgress] = useKept(`progress.${id}`, { confirmed: 1, skippedBodies: false });
  const loaded = calibration !== undefined && data.detections !== undefined && data.people.status !== null && data.bodies.loaded;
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

  // --- the pitch ------------------------------------------------------------
  const pitch = usePitch(incident, calibration, step.id === 'pitch', data.automaticReady, data.onCalibrated);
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
  const [names, keepNames] = useKept<Readonly<Record<string, string>>>(`names.${id}`, {});
  const rename = useCallback((key: string, name: string) => keepNames((n) => ({ ...n, [key]: name })), [keepNames]);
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
  /** The attacker the offside picture is about: the one picked, else the one chosen in the selection, else the most forward. */
  const attacker = (chosen !== null ? margins.get(chosen) : undefined) ?? (lastAttacker !== null ? margins.get(lastAttacker) : undefined) ?? result?.attackers.find((a) => a.selected) ?? result?.attackers[0] ?? null;
  const exists = chosen !== null && (chosen === BALL_KEY ? selection?.ball != null : byKey.has(chosen));
  const first = step.id === 'offside' ? null : (selection?.members.find((m) => m.role === 'attacker')?.key ?? selection?.people[0]?.key ?? null);
  const current = exists ? chosen : (attacker?.key ?? first);
  const pick = useCallback((key: string) => setChosen(key), []);
  if (attacker !== null && chosen === attacker.key && lastAttacker !== chosen) setLastAttacker(chosen);

  const [tool, setTool] = useState<Tool | null>(null);
  const [onStep, setOnStep] = useState(step.id);
  if (onStep !== step.id) {
    setOnStep(step.id);
    setTool(null);
    setHover(null);
    setLit(null);
  }

  // --- display ------------------------------------------------------------------
  const [display, keepDisplay] = useKept<Display>('display', FIRST_DISPLAY);
  const show = useCallback((part: Partial<Display>) => keepDisplay((d) => ({ ...d, ...part })), [keepDisplay]);
  const [layout, keepLayout] = useKept<Layout>('layout', FIRST_LAYOUT);
  const setLayout = useCallback((part: Partial<Layout>) => keepLayout((l) => ({ ...l, ...part })), [keepLayout]);
  const [view, setViewOnly] = useState<{ readonly id: View; readonly turn: number }>({ id: 'behind', turn: 0 });
  const setView = useCallback((v: View) => setViewOnly((before) => ({ id: v, turn: before.turn + 1 })), []);
  const building = data.job?.id === 'bodies';
  const has3d = data.scene.scene !== null && (progress.bodies || kept.skippedBodies) && at >= stepIndex('teams') && !(building && data.bodies.made.length === 0);
  const shown: Layout['show'] = has3d ? layout.show : 'footage';

  // --- the bodies and the plane, as the camera sees them ----------------------------
  const scene = data.scene.scene;
  const world = scene?.world ?? null;
  const meshes = data.scene.meshes;
  const line = result?.line ?? null;
  const ownLine = systemBoundary(scene?.offside ?? null);
  /** The same object while the line is the same, so that the 3D does not redraw for nothing. */
  const line3d = useMemo(() => (line === null ? null : { x: line.world_x_m, own: ownLine }), [line, ownLine]);
  const placed = useMemo<readonly PlacedBody[] | null>(() => {
    if (scene === null || meshes === null) return null;
    const who = new Map(scene.selection.people.map((p) => [p.key, p]));
    return sceneFigures(scene.selection, null, worldBodies(scene.world, meshes), scene.world).flatMap((f) =>
      f.body === null ? [] : [{ key: f.key, geometry: f.body, offset: f.bodyOffset, colour: paintOf(who.get(f.key)!, teams).fill }],
    );
  }, [scene, meshes, teams]);
  /** There are bodies to look at: made, not being made again, and not out of date. */
  const hasBodies = progress.bodies && !building && data.bodies.stale === null;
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

  return {
    ...data,
    step, at, open, loaded, progress, staleFrom,
    stateOf: (i: number) => stateOf(i, open, staleFrom),
    goTo, goOn,
    pitch, map, seen, side, dimensions, width, height,
    skipBodies: (skip: boolean) => {
      keepProgress((k) => ({ confirmed: skip ? 5 : k.confirmed, skippedBodies: skip }));
      if (skip) goTo(5);
    },
    names, rename, nameOf, teams, paint, byKey, sides, opponents, margins,
    teamName: (team: TeamId | null) => (team === null ? 'Nobody' : teams.nameOf(team)),
    current, person: current === null ? null : (byKey.get(current) ?? null), attacker, pick, hover, setHover, lit, setLit,
    tool, setTool,
    display, show, layout, setLayout, view, setView, views: VIEWS, has3d, shown, building, hasBodies,
    scene3d: scene, meshes, offside: scene?.offside ?? null, inputs, result, line, line3d, silhouettes, plane, mapPeople,
    rebuild: (approach: BodyApproach, who: BodyPeople = 'all') => {
      keepProgress((k) => ({ ...k, skippedBodies: false }));
      const count = who === 'all' ? (selection?.people.filter((p) => p.origin === 'detection').length ?? 0) : (selection?.members.filter((m) => m.role !== null).length ?? 0);
      return data.build(approach, who, count);
    },
    picture: useRef<PictureHandle | null>(null),
  };
}
export type Work = ReturnType<typeof useWork>;
export interface WorkProps {
  readonly work: Work;
}
