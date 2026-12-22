/**
 * The one incident every mockup shows, read from a saved scene of the real
 * pipeline (media/, not in git), with names a person would use.
 */
import { useEffect, useState } from 'react';
import { parseGlb, type BodyGeometry } from '../../src/bodies/glb';
import { chanceText, SOURCE_LABEL } from '../../src/offside/margins';
import type { AttackerMargin } from '../../src/offside/offside-api';
import { scenePitch } from '../../src/scene/incident-scene';
import type { FinalScene } from '../../src/world/scene-api';
import saved from './media/scene.json';

export const scene = (saved as unknown as { scene: FinalScene }).scene;
export const pitch = scenePitch(scene.selection.dimensions);
const result = scene.offside!.result!;
export const line = result.line!;
/** World x of the boundary; the goal line being attacked is x = 0. */
export const lineX = line.world_x_m;

export type Kit = 'blue' | 'gold' | 'keeper';
export interface Person {
  readonly key: string;
  readonly name: string;
  readonly kit: Kit;
  /** What they are to this offside question, if anything. */
  readonly role: string | null;
  readonly box: { readonly x: number; readonly y: number; readonly w: number; readonly h: number };
  /** Where they stand on the pitch: metres from the goal line, metres across. */
  readonly x: number;
  readonly z: number;
}

const NAMES: Readonly<Record<string, readonly [string, string | null]>> = {
  det_010: ['Attacker A', 'Furthest forward'],
  det_002: ['Attacker B', null],
  det_001: ['Attacker C', null],
  det_004: ['Passer', 'Plays the ball'],
  det_006: ['Defender 1', 'Second-last opponent'],
  det_005: ['Defender 2', null],
  det_003: ['Defender 3', null],
  det_008: ['Defender 4', null],
  det_000: ['Defender 5', null],
  det_007: ['Defender 6', null],
  det_009: ['Goalkeeper', 'Last opponent'],
};

export const people: readonly Person[] = scene.selection.people.map((p): Person => {
  const [name, role] = NAMES[p.key] ?? [p.key, null];
  const placed = scene.world.objects.find((o) => o.key === p.key)?.position_m;
  const b = p.box!;
  return {
    key: p.key,
    name,
    role,
    kit: p.class_name === 'goalkeeper' ? 'keeper' : p.team === 0 ? 'blue' : 'gold',
    box: { x: b.x_min, y: b.y_min, w: b.x_max - b.x_min, h: b.y_max - b.y_min },
    x: placed?.[0] ?? 0,
    z: placed?.[2] ?? 0,
  };
}).sort((a, b) => a.name.localeCompare(b.name));
export const personOf = (key: string) => people.find((p) => p.key === key)!;
export const ball = {
  x: scene.selection.ball!.world_m![0],
  z: scene.selection.ball!.world_m![2],
  image: scene.selection.ball!.image as readonly [number, number],
};

export type Verdict = 'offside' | 'onside' | 'unclear';
export interface Attacker {
  readonly key: string;
  readonly name: string;
  /** Whole centimetres past the boundary (negative: behind it). */
  readonly cm: number;
  readonly rangeCm: number;
  readonly verdict: Verdict;
  readonly chance: string;
  readonly part: string;
  /** The deciding body point, world metres. */
  readonly point: readonly [number, number, number];
  readonly parts: readonly { readonly name: string; readonly cm: number }[];
  /** What the uncertainty is made of: 95% ranges, largest first. */
  readonly sources: readonly { readonly name: string; readonly cm: number }[];
}

const VERDICT = { offside_position: 'offside', onside_position: 'onside', indeterminate: 'unclear' } as const;
const attackerOf = (a: AttackerMargin): Attacker => ({
  key: a.key,
  name: personOf(a.key).name,
  cm: Math.round(a.margin_m * 100),
  rangeCm: Math.ceil(a.uncertainty.range_m * 100),
  verdict: VERDICT[a.classification],
  chance: a.chance_beyond === null ? 'unknown' : chanceText(a.chance_beyond),
  part: a.leading.point.part,
  point: a.leading.point.world_m,
  parts: a.parts.map((p) => ({ name: p.point.part, cm: Math.round(p.margin_m * 100) })),
  sources: a.uncertainty.components
    .map((c) => ({ name: SOURCE_LABEL[c.source], cm: Math.round(c.sigma_m * 196) }))
    .sort((p, q) => q.cm - p.cm),
});
/** Most forward first. */
export const attackers: readonly Attacker[] = result.attackers.map(attackerOf);
export const attackerByKey = (key: string) => attackers.find((a) => a.key === key) ?? attackers[0];

export const VERDICT_TEXT: Readonly<Record<Verdict, string>> = {
  offside: 'Offside position',
  onside: 'Onside position',
  unclear: 'Too close to tell',
};
/** 112 cm, 5.8 m: centimetres while they mean something. */
export const distance = (cm: number) => (Math.abs(cm) >= 300 ? `${(Math.abs(cm) / 100).toFixed(1)} m` : `${Math.abs(cm)} cm`);
export const sideOf = (cm: number) => (cm > 0 ? 'beyond the line' : 'behind the line');
export const signed = (cm: number) => `${cm > 0 ? '+' : '−'}${distance(cm)}`;
export const LINE_TEXT = `${lineX.toFixed(2)} m from the goal line, at Defender 1’s ${(line.reason.match(/\((.*?)\)/)?.[1] ?? 'foot')}`;
export const DISCLAIMER = 'An estimate from one camera, not a referee’s decision.';

/** From the line to the ball's nearest edge, as the offside calculation measures it. */
export const ballGap = line.attack_x_m - line.ball_attack_x_m!;

/** The part of the plane drawn upright, round the attacker (metres across the pitch): its ends show it is a pane, not a zone. */
export const paneAt = (key: string) => {
  const z = attackerByKey(key).point[2];
  return { from: z - 6.2, to: z + 6.2, height: 2.44 };
};
/** The plane from touchline to touchline. */
export const WHOLE_PLANE = { from: 0, to: pitch.width, height: 2.44 };

export type StepId = 'moment' | 'pitch' | 'players' | 'teams' | 'bodies' | 'offside';
export interface Step {
  readonly id: StepId;
  readonly name: string;
  /** The same step as a question, for the guided version. */
  readonly question: string;
  readonly summary: string;
  readonly facts: readonly (readonly [string, string])[];
  readonly action: string;
}
const count = (kit: Kit) => people.filter((p) => p.kit === kit).length;
const world = scene.world.camera!;
export const steps: readonly Step[] = [
  {
    id: 'moment',
    name: 'Moment',
    question: 'When was the ball played?',
    summary: 'Frame 757, chosen by hand',
    facts: [['Video', scene.incident.video_file_name], ['Time', '0:30.28'], ['Frame', '757'], ['Chosen', 'By hand']],
    action: 'Change the frame',
  },
  {
    id: 'pitch',
    name: 'Pitch',
    question: 'Do the drawn lines sit on the real ones?',
    summary: 'Lines found, camera placed',
    facts: [
      ['Pitch size', `${pitch.length} × ${pitch.width.toFixed(1)} m`],
      ['Camera height', `${world.position_m[1].toFixed(1)} m`],
      ['Field of view', `${world.fov_deg[0].toFixed(0)}° across`],
    ],
    action: 'Adjust the lines',
  },
  {
    id: 'players',
    name: 'Players',
    question: 'Is everyone found, and the ball?',
    summary: `${people.length} people and the ball`,
    facts: [['Players', `${people.length - 1}`], ['Goalkeepers', '1'], ['Ball', 'On the ground']],
    action: 'Add or remove someone',
  },
  {
    id: 'teams',
    name: 'Teams',
    question: 'Is everyone on the right team?',
    summary: `${count('gold')} attacking, ${count('blue') + 1} defending`,
    facts: [
      ['Attacking', `Gold, ${count('gold')} in view`],
      ['Defending', `Blue, ${count('blue')} and the goalkeeper`],
      ['Direction', 'Towards the left goal'],
    ],
    action: 'Change a team',
  },
  {
    id: 'bodies',
    name: 'Bodies',
    question: 'Do the bodies match the players?',
    summary: `${people.length} of ${people.length} rebuilt in 3D`,
    facts: [['Rebuilt', `${people.length} of ${people.length}`], ['Method', 'Hybrid'], ['Typical mismatch', '1.3 px']],
    action: 'Compare methods',
  },
  {
    id: 'offside',
    name: 'Offside',
    question: 'Was anyone in an offside position?',
    summary: 'Attacker A, 112 cm beyond',
    facts: [['Line', `${lineX.toFixed(2)} m from goal`], ['Set by', 'Defender 1'], ['Ball', `${ballGap.toFixed(1)} m behind the line`]],
    action: 'Correct something',
  },
];

const FRAMES = import.meta.glob<string>('./media/frame-*.jpg', { eager: true, query: '?url', import: 'default' });
export const CHOSEN_FRAME = scene.incident.frame_index;
/** The frames around the chosen one: number, picture. */
export const frames = Object.entries(FRAMES)
  .map(([path, url]) => ({ n: Number(path.match(/(\d+)\.jpg$/)![1]), url }))
  .sort((a, b) => a.n - b.n);
export const frameUrl = (n: number) => frames.find((f) => f.n === n)?.url ?? '';
export const frameTime = (n: number) => `${Math.floor(n / 1500)}:${((n % 1500) / 25).toFixed(2).padStart(5, '0')}`;

let loading: Promise<Map<string, BodyGeometry>> | null = null;
const loadBodies = () =>
  (loading ??= fetch(new URL('./media/bodies.glb', import.meta.url))
    .then((r) => r.arrayBuffer())
    .then(parseGlb));

export function useBodies(): ReadonlyMap<string, BodyGeometry> | null {
  const [bodies, setBodies] = useState<ReadonlyMap<string, BodyGeometry> | null>(null);
  useEffect(() => {
    let on = true;
    void loadBodies().then((b) => on && setBodies(b));
    return () => {
      on = false;
    };
  }, []);
  return bodies;
}

/** What every mockup lets you do: pick a step, an attacker, a frame, a 3D view. */
export function useMock(initialView: View = 'behind', initialAttacker = 'det_010') {
  const [step, setStep] = useState<StepId>('offside');
  const [selected, setSelected] = useState(initialAttacker);
  const [frame, setFrame] = useState(CHOSEN_FRAME);
  const [view, setView] = useState<View>(initialView);
  return {
    step,
    setStep: (id: StepId) => {
      setStep(id);
      setFrame(CHOSEN_FRAME);
    },
    selected,
    setSelected,
    frame,
    setFrame,
    view,
    setView,
    attacker: attackerByKey(selected),
    current: steps.find((s) => s.id === step)!,
  };
}

export type View = 'camera' | 'behind' | 'line' | 'side' | 'top';
export const VIEWS: readonly { readonly id: View; readonly name: string }[] = [
  { id: 'camera', name: 'TV camera' },
  { id: 'behind', name: 'Pitchside' },
  { id: 'line', name: 'Along the line' },
  { id: 'side', name: 'Side on' },
  { id: 'top', name: 'Above' },
];
