/**
 * The flight from the footage into the 3D: where the camera is at every
 * moment of it. It starts as the recording camera, exactly, with the frame
 * where it lies on the screen, flies in, goes round the play, and ends in
 * the view the 3D is left in. Pure numbers, so that it can be tested
 * without WebGL; `FlyRig.tsx` draws it.
 */
import { orbitUp } from '../../scene/virtual-camera';
import type { WorldCamera } from '../../world/world-api';
import type { P2 } from '../pitch';
import { bothOf, fovOn, poseOf, standBack, type Pose, type Stage } from './views';

export type FlightKind = 'bodies' | 'offside';
type P3 = readonly [number, number, number];
/** On the canvas, in CSS pixels from its top-left corner. */
export interface Rect {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}
interface Size {
  readonly width: number;
  readonly height: number;
}

/** One place of the camera, as numbers that can all be blended: it moves round what it looks at, never through it. */
export interface Shot {
  readonly target: P3;
  /** Radians round the target (0: from +z), and up from the grass. */
  readonly azimuth: number;
  readonly elevation: number;
  readonly distance: number;
  /** Focal length, and where straight ahead is, in canvas pixels. */
  readonly focal: number;
  readonly centre: P2;
  /** How far up leans along x and z. */
  readonly lean: P2;
}

const DEG = Math.PI / 180;
/** Slow at both ends, with no jolt in between: speed and acceleration both start and end at nothing. */
export const ease = (t: number): number => {
  const x = Math.min(1, Math.max(0, t));
  return x * x * x * (x * (6 * x - 15) + 10);
};

/** Each move's start and length (s). They overlap, so that the camera never comes to a stop on the way. */
type Moves = readonly (readonly [number, number])[];
export interface Timing {
  readonly moves: Moves;
  readonly total: number;
  /** The photograph gives way to the 3D, from the play outwards. */
  readonly photo: readonly [number, number];
  /** The offside plane is drawn, touchline to touchline and then up. */
  readonly plane: readonly [number, number];
}
export const TIMING: Readonly<Record<FlightKind, Timing>> = {
  bodies: { moves: [[0.3, 3.4], [2.6, 3.2], [5, 3]], total: 8, photo: [1.4, 4], plane: [0, 0] },
  offside: { moves: [[0.3, 3.4], [4.4, 2.6], [6.3, 2.8]], total: 9.1, photo: [1.3, 3.6], plane: [3, 4.5] },
};

/** From where, looking at what. */
function round(position: P3, target: P3): Pick<Shot, 'target' | 'azimuth' | 'elevation' | 'distance'> {
  const [x, y, z] = [position[0] - target[0], position[1] - target[1], position[2] - target[2]];
  const distance = Math.hypot(x, y, z);
  return { target, azimuth: Math.atan2(x, z), elevation: Math.asin(y / distance), distance };
}
const focalOf = (pose: Pick<Pose, 'fov' | 'aspect'>, size: Size) => size.height / 2 / Math.tan((fovOn(pose as Pose, size) * DEG) / 2);
const middleOf = (r: Rect): P2 => [r.x + r.width / 2, r.y + r.height / 2];

/** The recording camera, with its frame lying in `frame`. `focus`: what it is about to fly to. */
export function recordingShot(camera: WorldCamera, frame: Rect, focus: P2): Shot {
  const [cx, cy, cz] = camera.position_m;
  const [fx, fy, fz] = camera.forward;
  // Round the point straight ahead that is as far as the play: it hardly moves when the camera turns to that.
  const far = Math.max(8, (focus[0] - cx) * fx + (0 - cy) * fy + (focus[1] - cz) * fz);
  const up = orbitUp(camera);
  const k = frame.width / camera.image_width;
  const [px, py] = camera.principal_point_px ?? [camera.image_width / 2, camera.image_height / 2];
  return {
    ...round(camera.position_m, [cx + far * fx, cy + far * fy, cz + far * fz]),
    focal: camera.focal_px * k,
    centre: [frame.x + px * k, frame.y + py * k],
    lean: [up[0] / up[1], up[2] / up[1]],
  };
}
/** A view of the 3D, as it is drawn in `rect`. */
export function poseShot(pose: Pose, rect: Rect): Shot {
  return { ...round(pose.position, pose.target), focal: focalOf(pose, rect), centre: middleOf(rect), lean: [0, 0] };
}
/** The same way, from as far back as it takes to have every point on the canvas. */
function seeing(shot: Shot, points: readonly P3[], canvas: Size): Shot {
  if (points.length === 0) return shot;
  // Nearer the middle than in a view that is left standing: the camera swings a little past it on its way.
  const [f, [x, y]] = [shot.focal / 0.85, shot.centre];
  const { position, target } = standBack(positionOf(shot), shot.target, points, { left: x / f, right: (canvas.width - x) / f, up: y / f, down: (canvas.height - y) / f });
  return { ...shot, ...round(position, target) };
}
const within = (canvas: Size): Rect => ({ x: 0, y: 0, ...canvas });

/** Ways round the play by the goal's side: degrees round from the touchline's view, and up. The first that is clear is taken. */
export const WAYS = [[52, 8], [36, 8], [52, 12], [36, 12], [58, 17], [30, 24]] as const;
/** Whoever is looked at with the few nearest to them: their middle, and how far they reach from it. */
export function groupOf({ focus, people }: Stage): { readonly middle: P2; readonly reach: number } {
  const far = (p: P2) => Math.hypot(p[0] - focus[0], p[1] - focus[1]);
  const near = [focus, ...people.filter((p) => far(p) > 0.8 && far(p) < 14).sort((a, b) => far(a) - far(b)).slice(0, 5)];
  const middle: P2 = [near.reduce((s, p) => s + p[0], 0) / near.length, near.reduce((s, p) => s + p[1], 0) / near.length];
  return { middle, reach: Math.max(...near.map((p) => Math.hypot(p[0] - middle[0], p[1] - middle[1]))) };
}
/** What is shown on the way in, between the footage and the view it ends in. */
export function shotsBetween(kind: FlightKind, stage: Stage, canvas: Size, way: readonly [number, number]): readonly Shot[] {
  const { side, upfield, focus } = stage;
  const full = within(canvas);
  // A little above the middle: more grass in front of them, less of the dark over them.
  const centre: P2 = [canvas.width / 2, canvas.height * 0.45];
  const from = (degrees: number) => Math.atan2(-upfield * Math.sin(degrees * DEG), side * Math.cos(degrees * DEG));
  const about = (target: P3, degrees: number, elevation: number, distance: number, fov: number): Shot => ({
    target, azimuth: from(degrees), elevation: elevation * DEG, distance, focal: focalOf({ fov, aspect: 1.35 }, canvas), centre, lean: [0, 0],
  });
  if (kind === 'offside') {
    const middle: P3 = [(focus[0] + 2 * stage.lineX) / 3, 0.9, focus[1]];
    return [poseShot(poseOf('line', stage), full), seeing(about(middle, way[0] - 6, way[1] + 6, 17, 29), bothOf(stage), canvas)];
  }
  // In over the TV camera's shoulder first, and only then down among them.
  const { middle: [x, z], reach } = groupOf(stage);
  return [about([x, 0.9, z], -8, 13, 27, 23), about([x, 0.85, z], way[0], way[1], Math.min(19, Math.max(11, 6 + 1.25 * reach)), 33)];
}

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
/** The same direction, by the shortest way round from another. */
const near = (angle: number, other: number) => angle - 2 * Math.PI * Math.round((angle - other) / (2 * Math.PI));

/** Where the camera is after `t` seconds: each move takes it on from where the ones before were going. */
export function shotAt(shots: readonly Shot[], moves: Moves, t: number): Shot {
  let now = shots[0];
  let before = shots[0];
  for (let i = 1; i < shots.length; i += 1) {
    const e = ease((t - moves[i - 1][0]) / moves[i - 1][1]);
    const next = { ...shots[i], azimuth: near(shots[i].azimuth, before.azimuth) };
    const by = (a: number, from: number, to: number) => a + (to - from) * e;
    const times = (a: number, from: number, to: number) => a * (to / from) ** e;
    now = {
      target: [0, 1, 2].map((j) => by(now.target[j], before.target[j], next.target[j])) as unknown as P3,
      azimuth: by(now.azimuth, before.azimuth, next.azimuth),
      elevation: by(now.elevation, before.elevation, next.elevation),
      distance: times(now.distance, before.distance, next.distance),
      focal: times(now.focal, before.focal, next.focal),
      centre: [by(now.centre[0], before.centre[0], next.centre[0]), by(now.centre[1], before.centre[1], next.centre[1])],
      lean: [by(now.lean[0], before.lean[0], next.lean[0]), by(now.lean[1], before.lean[1], next.lean[1])],
    };
    before = next;
  }
  return now;
}

export function positionOf({ target, azimuth, elevation, distance }: Shot): P3 {
  const flat = distance * Math.cos(elevation);
  return [target[0] + flat * Math.sin(azimuth), target[1] + distance * Math.sin(elevation), target[2] + flat * Math.cos(azimuth)];
}

/** No nearer than this to anybody, or to a goal, unless it is well over their heads (m). */
const CLEAR = 2.6;
const HEAD = 3.3;
/** The first way round on which the camera runs into nobody. */
export function clearWay(kind: FlightKind, start: Shot, end: Shot, stage: Stage, canvas: Size, obstacles: readonly P2[]): readonly [number, number] {
  const { moves, total } = TIMING[kind];
  const room = (way: readonly [number, number]) => {
    const shots = [start, ...shotsBetween(kind, stage, canvas, way), end];
    let least = Infinity;
    for (let t = moves[0][0]; t <= total; t += 0.1) {
      const [x, y, z] = positionOf(shotAt(shots, moves, t));
      if (y < HEAD) for (const o of obstacles) least = Math.min(least, Math.hypot(o[0] - x, o[1] - z));
    }
    return least;
  };
  return WAYS.find((way) => room(way) >= CLEAR) ?? WAYS[WAYS.length - 1];
}

/** The part of the canvas still covered after `t` seconds: all of it, then only the 3D's own place. */
export function coveredAt(kind: FlightKind, t: number, canvas: Size, end: Rect): Rect {
  const { moves } = TIMING[kind];
  const [start, length] = moves[moves.length - 1];
  const e = ease((t - start) / length);
  return { x: mix(0, end.x, e), y: mix(0, end.y, e), width: mix(canvas.width, end.width, e), height: mix(canvas.height, end.height, e) };
}
/** The whole frame, as large as it goes in the canvas: where it starts when the footage is not on screen. */
export function fitted(camera: Pick<WorldCamera, 'image_width' | 'image_height'>, canvas: Size): Rect {
  const k = Math.min(canvas.width / camera.image_width, canvas.height / camera.image_height);
  const [width, height] = [camera.image_width * k, camera.image_height * k];
  return { x: (canvas.width - width) / 2, y: (canvas.height - height) / 2, width, height };
}
