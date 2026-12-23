/**
 * Going closer in the 3D. A double-click goes to what is under the pointer,
 * whole: a player, the ball, or a spot of the pitch. Once more on the same
 * one goes to the very spot of them, a foot or a shoulder. Pure numbers, so
 * that it can be tested without WebGL; `Rig.tsx` moves the camera.
 */
import { Vector3, type Ray } from 'three';
import type { SceneBallFigure, SceneFigure } from '../../scene/incident-scene';
import { BALL_KEY } from '../../selection/selection';
import type { P2 } from '../pitch';
import { axesOf, dot, type P3 } from './views';

/** Somebody, or the ball, as drawn: their middle, and the box round them. */
export interface Thing {
  readonly key: string;
  readonly middle: P3;
  readonly low: P3;
  readonly high: P3;
}
/** What the camera goes to. */
export interface Subject {
  /** Null: a spot of the pitch. */
  readonly key: string | null;
  /** The very spot of them, rather than all of them. */
  readonly close: boolean;
  /** What it then turns round. */
  readonly target: P3;
  /** At least this much round the target is in the picture (m), and all of these. */
  readonly half: number;
  readonly points: readonly P3[];
}
/** How much can be seen above and beside straight ahead, per metre away. */
export interface Sight {
  readonly up: number;
  readonly side: number;
}

const BALL = 0.11;
export function thingsOf(figures: readonly SceneFigure[], ball: SceneBallFigure | null): readonly Thing[] {
  const things = figures.map(({ key, position: [x, y, z], body, bodyOffset }): Thing => {
    if (body === null) return { key, middle: [x, y + 0.93, z], low: [x - 0.35, y, z - 0.35], high: [x + 0.35, y + 1.86, z + 0.35] };
    const low = [Infinity, Infinity, Infinity];
    const high = [-Infinity, -Infinity, -Infinity];
    body.positions.forEach((v, i) => {
      const a = i % 3;
      if (v < low[a]) low[a] = v;
      if (v > high[a]) high[a] = v;
    });
    const at = (p: readonly number[]) => [0, 1, 2].map((a) => p[a] + bodyOffset[a]) as unknown as P3;
    return { key, middle: at([0, 1, 2].map((a) => (low[a] + high[a]) / 2)), low: at(low), high: at(high) };
  });
  if (ball !== null) {
    const [x, y, z] = ball.position;
    things.push({ key: BALL_KEY, middle: [x, y, z], low: [x - BALL, y - BALL, z - BALL], high: [x + BALL, y + BALL, z + BALL] });
  }
  return things;
}

/** Air round somebody (m), and how much round the ball shows who is at it. */
const AIR = 0.35;
const ROUND_BALL = 1;
/** Half of what is seen of the very spot of somebody, and at least of the pitch (m). */
const PART = 0.42;
const GRASS = 2.2;
/** The offside line is kept in the picture when it is this near (m): to all of somebody, and to a spot of them. */
const LINE_NEAR = 2.5;
const LINE_CLOSE = 1;
const withLine = ([x, y, z]: P3, lineX: number | null, near: number): readonly P3[] => (lineX !== null && Math.abs(lineX - x) < near ? [[lineX, y, z]] : []);

/** All of somebody, or the ball with who is at it. */
export function whole({ key, middle, low, high }: Thing, lineX: number | null): Subject {
  const line = withLine(middle, lineX, LINE_NEAR);
  if (key === BALL_KEY) return { key, close: false, target: middle, half: ROUND_BALL, points: line };
  const corners = [low[0] - AIR, high[0] + AIR].flatMap((x) => [low[1] - AIR, high[1] + AIR].flatMap((y) => [low[2] - AIR, high[2] + AIR].map((z): P3 => [x, y, z])));
  return { key, close: false, target: middle, half: 0, points: [...corners, ...line] };
}

/** Clicking this near (m) to somebody, or to the ball, is meant for them: limbs are thin, and the ball is a few pixels. */
const MEANT = { person: 0.4, ball: 0.3 };
/** The light, and with it the pitch, ends about this far from the play (m). */
const LIT = 60;
/**
 * What a double-click along `ray` goes to. `hit`: whose body it meets, and
 * where. `before`: where the camera already is. `seen`: half of what the
 * picture shows, per metre away. Null: there is nothing there.
 */
export function subjectAt(ray: Ray, hit: { readonly key: string; readonly point: P3 } | null, things: readonly Thing[], before: Subject | null, seen: number, middle: P2, lineX: number | null): Subject | null {
  const from = ray.origin.toArray();
  const showing = (p: P3) => Math.hypot(p[0] - from[0], p[1] - from[1], p[2] - from[2]) * seen;
  if (hit !== null && before?.key === hit.key) {
    return { key: hit.key, close: true, target: hit.point, half: Math.min(PART, showing(hit.point)), points: withLine(hit.point, lineX, LINE_CLOSE) };
  }
  // Not further along than the grass: whoever is beyond that is not what is seen there.
  const down = ray.direction.y < 0 ? -ray.origin.y / ray.direction.y : Infinity;
  const on = new Vector3();
  const missed = (t: Thing) => {
    const [x, , z] = t.middle;
    const ends = t.key === BALL_KEY ? [t.middle[1], t.middle[1]] : [t.low[1], t.high[1]];
    const off = Math.sqrt(ray.distanceSqToSegment(new Vector3(x, ends[0], z), new Vector3(x, ends[1], z), on));
    return on.distanceTo(ray.origin) > down + 0.5 ? Infinity : off / (t.key === BALL_KEY ? MEANT.ball : MEANT.person);
  };
  const meant = hit !== null
    ? things.find((t) => t.key === hit.key)
    // Beside whoever is already looked at, it is the grass there that is meant.
    : things.filter((t) => t.key !== before?.key && missed(t) < 1).sort((a, b) => missed(a) - missed(b))[0];
  if (meant) return whole(meant, lineX);
  if (down === Infinity) return null;
  const spot: P3 = [from[0] + down * ray.direction.x, 0, from[2] + down * ray.direction.z];
  if (Math.hypot(spot[0] - middle[0], spot[2] - middle[1]) > LIT) return null;
  const now = showing(spot);
  return { key: null, close: false, target: spot, half: Math.min(now, Math.max(GRASS, now / 2.5)), points: [] };
}

/** Points stay this far inside the picture's edge (share of the way to it). */
const INSIDE = 0.88;
/** How far back, that way, everything that has to be in the picture is. */
export function farEnough(back: P3, { target, half, points }: Subject, { up, side }: Sight): number {
  const [across, over] = axesOf(back);
  const needed = points.map((p) => {
    const from: P3 = [p[0] - target[0], p[1] - target[1], p[2] - target[2]];
    return dot(from, back) + Math.max(Math.abs(dot(from, across)) / side, Math.abs(dot(from, over)) / up) / INSIDE;
  });
  return Math.max(half / Math.min(up, side), ...needed);
}

/** Half of how wide somebody is, to whoever looks past them (m). */
const WIDE = 0.3;
/** How often somebody is between the camera and them, at the knee, the hip and the head. */
function inTheWay(eye: P3, { key, target: [x, y, z], points }: Subject, things: readonly Thing[]): number {
  const ys = [y, ...points.map((p) => p[1])];
  const [low, high] = [Math.min(...ys), Math.max(...ys)];
  let n = 0;
  for (const share of [0.3, 0.5, 0.75]) {
    const to: P3 = [x, low + (high - low) * share, z];
    const [dx, dz] = [to[0] - eye[0], to[2] - eye[2]];
    for (const t of things) {
      if (t.key === key || t.key === BALL_KEY) continue;
      const u = Math.max(0, ((t.middle[0] - eye[0]) * dx + (t.middle[2] - eye[2]) * dz) / (dx * dx + dz * dz || 1));
      const off = Math.hypot(eye[0] + u * dx - t.middle[0], eye[2] + u * dz - t.middle[2]);
      const height = eye[1] + u * (to[1] - eye[1]);
      if (u < 0.98 && off < WIDE && height > t.low[1] && height < t.high[1]) n += 1;
    }
  }
  return n;
}

/** Degrees to swing round somebody in the way, the least first. */
const SWINGS = [0, 12, -12, 24, -24, 36, -36];
/**
 * Where the camera goes to see it from the way `back` points. `things`: go a
 * little round whoever is in the way (null: keep exactly that way).
 */
export function placeOn(subject: Subject, back: P3, sight: Sight, things: readonly Thing[] | null): P3 {
  const from = (degrees: number): P3 => {
    const [s, c] = [Math.sin((degrees * Math.PI) / 180), Math.cos((degrees * Math.PI) / 180)];
    const way: P3 = [back[0] * c + back[2] * s, back[1], back[2] * c - back[0] * s];
    const far = farEnough(way, subject, sight);
    return subject.target.map((v, i) => v + way[i] * far) as unknown as P3;
  };
  // Of the very spot of somebody, the pointer could see it: that way is clear.
  if (things === null || subject.close || subject.key === null) return from(0);
  let [best, least] = [from(0), Infinity];
  for (const degrees of SWINGS) {
    const eye = from(degrees);
    const n = inTheWay(eye, subject, things);
    if (n < least) [best, least] = [eye, n];
    if (n === 0) break;
  }
  return best;
}
