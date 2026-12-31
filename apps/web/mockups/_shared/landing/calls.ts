/**
 * The real calls the landing pages show, each saved from the app as it was
 * answered there (media/, not in git): the scene, everyone's body, the kits'
 * colours and the frame.
 */
import { useEffect, useMemo, useState } from 'react';
import { teamsOf, type Teams } from '../../../src/app/people';
import type { Line3d } from '../../../src/app/incident/World';
import type { PlacedBody } from '../../../src/app/incident/silhouettes';
import { paintOf } from '../../../src/app/people';
import { parseGlb, type BodyGeometry } from '../../../src/bodies/glb';
import type { AttackerMargin, OffsideLine } from '../../../src/offside/offside-api';
import { sceneFigures, worldBodies } from '../../../src/scene/incident-scene';
import type { TeamKit } from '../../../src/teams/teams-api';
import type { FinalScene } from '../../../src/world/scene-api';

/** 112 cm beyond; 87 cm behind; 60 cm beyond, towards the other goal; 20 cm beyond with ±28 cm, so too close. */
export type CallId = 'beyond' | 'behind' | 'shot' | 'close';
interface Saved {
  readonly kits: readonly TeamKit[];
  readonly scene: FinalScene;
}
const SCENES = import.meta.glob<Saved>('./media/*/call.json', { import: 'default' });
const BODIES = import.meta.glob<string>('./media/*/bodies.glb', { query: '?url', import: 'default', eager: true });
const FRAMES = import.meta.glob<string>('./media/*/frame.jpg', { query: '?url', import: 'default', eager: true });
const LEADS = import.meta.glob<string>('./media/*/lead.mp4', { query: '?url', import: 'default', eager: true });
const SHOTS = import.meta.glob<string>('./media/app/*.jpg', { query: '?url', import: 'default', eager: true });

export const frameOf = (id: CallId) => FRAMES[`./media/${id}/frame.jpg`] ?? '';
/** The two seconds before the frame, ending on it (not there for `beyond`). */
export const leadOf = (id: CallId) => LEADS[`./media/${id}/lead.mp4`] ?? '';
/** A screenshot of the app: `moment`, `pitch`, `players`, `teams`, `bodies`, `offside`, `matchday`. */
export const appShot = (name: string) => SHOTS[`./media/app/app-${name}.jpg`] ?? '';

export interface Call {
  readonly id: CallId;
  readonly frame: string;
  readonly scene: FinalScene;
  readonly teams: Teams;
  readonly line: OffsideLine;
  readonly line3d: Line3d;
  /** Furthest forward first. */
  readonly attackers: readonly AttackerMargin[];
}
export interface Bodies {
  readonly meshes: ReadonlyMap<string, BodyGeometry>;
  readonly placed: readonly PlacedBody[];
}

const calls = new Map<CallId, Promise<Call>>();
const bodies = new Map<CallId, Promise<Bodies>>();
export function loadCall(id: CallId): Promise<Call> {
  const made = calls.get(id) ?? SCENES[`./media/${id}/call.json`]().then(({ kits, scene }): Call => {
    const { line, attackers } = scene.offside!.result!;
    const [x, y, z] = line!.point_m;
    return {
      id, frame: frameOf(id), scene, teams: teamsOf(kits), line: line!, attackers,
      line3d: { x: line!.world_x_m, own: null, at: [x, line!.set_by === 'ball' ? y + 0.2 : 1.9, z] },
    };
  });
  calls.set(id, made);
  return made;
}
function loadBodies(id: CallId): Promise<Bodies> {
  const made = bodies.get(id) ?? Promise.all([loadCall(id), fetch(BODIES[`./media/${id}/bodies.glb`]).then((r) => r.arrayBuffer()).then(parseGlb)]).then(([call, meshes]) => {
    const who = new Map(call.scene.selection.people.map((p) => [p.key, p]));
    const placed = sceneFigures(call.scene.selection, null, worldBodies(call.scene.world, meshes), call.scene.world)
      .flatMap((f) => (f.body === null ? [] : [{ key: f.key, geometry: f.body, offset: f.bodyOffset, colour: paintOf(who.get(f.key)!, call.teams).fill }]));
    return { meshes, placed };
  });
  bodies.set(id, made);
  return made;
}

/** Null until it is there, or while `wanted` is false. Another call's is never given in its place. */
export function useLoaded<T>(id: CallId, load: (id: CallId) => Promise<T>, wanted = true): T | null {
  const [got, setGot] = useState<{ readonly id: CallId; readonly value: T } | null>(null);
  useEffect(() => {
    if (!wanted) return;
    let on = true;
    void load(id).then((value) => { if (on) setGot({ id, value }); });
    return () => { on = false; };
  }, [id, load, wanted]);
  return got?.id === id ? got.value : null;
}
export const useCall = (id: CallId, wanted = true) => useLoaded(id, loadCall, wanted);
export const useBodies = (id: CallId, wanted = true) => useLoaded(id, loadBodies, wanted);

/** The two teams' colours, the same in every call: read from the shirts, they differ a little from frame to frame. */
export const GOLD = { fill: '#dcb84f', ink: '#1f1700' } as const;
export const BLUE = { fill: '#4766ec', ink: '#ffffff' } as const;
export function useKits(call: Call | null, attack: { readonly fill: string; readonly ink: string } = GOLD, defence: { readonly fill: string; readonly ink: string } = BLUE): Teams | null {
  return useMemo(() => {
    if (call === null) return null;
    const looks = ([0, 1] as const).map((t) => ({ name: call.teams.looks[t].name, ...(t === call.scene.selection.attack.team ? attack : defence) }));
    return { looks: [looks[0], looks[1]], nameOf: call.teams.nameOf };
  }, [call, attack, defence]);
}
