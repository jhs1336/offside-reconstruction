/**
 * The final scene in the 3D viewer, kept pure so it can be tested without
 * WebGL: the offside plane drawn into the video frame, what the inspector
 * says about an object, and the marks of the scene's checklist.
 */
import type { Vector3 } from '../selection/selection-api';
import { BALL_KEY, membersByKey, ROLE_LABEL } from '../selection/selection';
import type { ComponentState, FinalScene, SceneCheck } from '../world/scene-api';
import type { WorldCamera } from '../world/world-api';
import { framePixel } from './virtual-camera';

type Pixel = [number, number];

export interface FramePlane {
  /** The plane's rectangle (pitch to `height`, touchline to touchline), in frame pixels: a polygon. */
  readonly outline: readonly Pixel[];
  /** Its line on the pitch, in frame pixels. */
  readonly ground: readonly Pixel[];
}

/** Points along each edge, so the lens bends the lines as it bends the pitch's. */
const SAMPLES = 32;

/**
 * The vertical plane at world x drawn into the video frame through the
 * recording camera (lens included), from one touchline to the other and
 * from the pitch to `height` metres. Null when none of it is in front of
 * the camera.
 */
export function planeInFrame(camera: WorldCamera, x: number, pitchWidth: number, height: number): FramePlane | null {
  const along = (y: number) => {
    const out: Pixel[] = [];
    for (let i = 0; i <= SAMPLES; i += 1) {
      const p = framePixel(camera, [x, y, (pitchWidth * i) / SAMPLES]);
      if (p !== null) out.push(p);
    }
    return out;
  };
  const ground = along(0);
  const top = along(height);
  if (ground.length < 2) return null;
  return { outline: [...ground, ...top.reverse()], ground };
}

export const STATE_MARK: Record<ComponentState, string> = { ok: '✓', partial: '◐', missing: '✕' };
export const STATE_LABEL: Record<ComponentState, string> = { ok: 'in the scene', partial: 'partly', missing: 'missing' };

/** The checks that concern an object. */
export function checksOf(scene: FinalScene, key: string): SceneCheck[] {
  return scene.checks.filter((c) => c.keys.includes(key));
}

const m = (v: number, digits = 2) => `${v.toFixed(digits)} m`;
const xyz = ([x, y, z]: Vector3) => `x ${x.toFixed(2)} · y ${y.toFixed(2)} · z ${z.toFixed(2)} m`;

const METHOD_WORDS: Record<string, string> = {
  feet: 'its feet in the frame',
  mask: 'its mask',
  hips: 'its hips',
  box: 'the bottom of its box',
  temporal: 'its track (in the air)',
  clicked: 'your click',
  body: 'its reconstructed body',
  ground_plane: 'its ray meeting the pitch',
  ray_at_height: 'its ray at its height',
};

/** What the inspector lists for one object of the scene: label, value. */
export function objectFacts(scene: FinalScene, key: string): [string, string][] {
  const o = scene.world.objects.find((w) => w.key === key);
  if (o === undefined) return [];
  const facts: [string, string][] = [];
  if (key === BALL_KEY) {
    const r = o.ball ?? null;
    facts.push(['Position', xyz(o.position_m)]);
    facts.push(['Height', `${m(o.height_m)}${r?.sigma_m ? ` ± ${r.sigma_m.toFixed(2)}` : ''}`]);
    if (r !== null) {
      facts.push(['State', r.state === 'airborne' ? 'in the air' : r.state === 'ground' ? 'on the ground' : 'unclear']);
      facts.push(['Read from', r.method.replace(/_/g, ' ')]);
      if (r.trajectory) facts.push(['Speed', `${r.trajectory.speed_m_s.toFixed(1)} m/s (${r.trajectory.model})`]);
    }
    return facts;
  }
  const person = scene.selection.people.find((p) => p.key === key);
  const role = membersByKey(scene.selection).get(key)?.role ?? null;
  facts.push(['Class', `${person?.class_name ?? o.class_name ?? 'person'}${o.team !== null ? ` · team ${'AB'[o.team] ?? o.team}` : ''}`]);
  if (role !== null) facts.push(['Role', ROLE_LABEL[role]]);
  facts.push(['Feet', xyz(o.position_m)]);
  if (o.ground) {
    const aloft = o.ground.airborne === true;
    facts.push(['On the pitch', `x ${o.ground.pitch_m[0].toFixed(2)} · z ${o.ground.pitch_m[1].toFixed(2)} m${aloft ? ' (under them: in the air)' : ''}`]);
  }
  facts.push(['Placed by', METHOD_WORDS[o.method] ?? o.method]);
  if (o.facing_deg !== null) facts.push(['Facing', `${o.facing_deg.toFixed(0)}° (0° towards +x)`]);
  if (o.uncertainty_m !== null) facts.push(['Uncertainty', `± ${m(o.uncertainty_m)}`]);
  if (o.body) {
    facts.push(['Body', `${o.body.approach}, ${m(o.body.stature_m)} tall${o.body.quality != null ? `, quality ${Math.round(o.body.quality * 100)}%` : ''}`]);
    if (o.alignment.offset_m !== null) facts.push(['Body vs feet seen', m(o.alignment.offset_m)]);
  }
  const check = scene.reprojection?.people.find((p) => p.key === key);
  if (check) facts.push(['In the frame', `${check.verdict}${check.median_px !== null ? `, ${check.median_px.toFixed(1)} px median` : ''}`]);
  return facts;
}
