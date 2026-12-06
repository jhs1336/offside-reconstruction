/**
 * Pure helpers for the offside selection: role names and colours, what is
 * under a click on the frame, the selected people by role, and how each
 * person is drawn. The frame overlay and the 3D scene both draw from these,
 * so one person looks the same in both.
 */
import { CLASS_COLOUR } from '../detection/detection';
import { NO_TEAM_COLOUR, TEAM_COLOUR, teamLetter, type TeamId, type TeamMember } from '../teams/teams-api';
import type { BallReconstruction } from '../world/world-api';
import type {
  AttackDirection,
  OffsideRole,
  OffsideSelection,
  PlacementMethod,
  Point2,
  ScenePerson,
  SelectionMember,
} from './selection-api';

/** What can be selected: a person's key, or the ball. */
export const BALL_KEY = 'ball';

export const ROLE_ORDER: readonly OffsideRole[] = ['passer', 'attacker', 'defender'];

export const ROLE_LABEL: Record<OffsideRole, string> = {
  passer: 'Passer',
  attacker: 'Attacker',
  defender: 'Defender',
};

export const ROLE_PLURAL: Record<OffsideRole, string> = {
  passer: 'Passer',
  attacker: 'Attacking players',
  defender: 'Potentially relevant defenders',
};

/** Short tags drawn beside a person on the frame and in the scene. */
export const ROLE_TAG: Record<OffsideRole, string> = {
  passer: 'PASS',
  attacker: 'ATT',
  defender: 'DEF',
};

/** Distinct from the team colours (amber, cyan) and the confidence colours. */
export const ROLE_COLOUR: Record<OffsideRole, string> = {
  passer: '#ffffff',
  attacker: '#ff3d71',
  defender: '#9d7bff',
};

export const BALL_COLOUR = '#ffffff';

/** Keyboard shortcuts for a selected person's role (`n`: none). */
export const ROLE_KEYS: Readonly<Record<string, OffsideRole | null>> = {
  p: 'passer',
  a: 'attacker',
  d: 'defender',
  n: null,
};

export const DIRECTION_LABEL: Record<AttackDirection, string> = {
  left: '← Left goal',
  right: 'Right goal →',
};

export const METHOD_TEXT: Record<PlacementMethod, string> = {
  feet: 'from the feet',
  temporal: 'along the track',
  mask: 'from the mask',
  hips: 'from the hips',
  box: 'from the box bottom',
  clicked: 'clicked by you',
};

/** A person's colour: their team's, else their role's (goalkeeper, referee). */
export function personColour(person: ScenePerson): string {
  if (person.team === 0 || person.team === 1) return TEAM_COLOUR[person.team];
  if (person.class_name === 'goalkeeper' || person.class_name === 'referee') return CLASS_COLOUR[person.class_name];
  return NO_TEAM_COLOUR;
}

/** "det_004 · A" or "man_000 · –". */
export function personLabel(person: ScenePerson): string {
  return `${person.key} · ${teamLetter(person.team)}`;
}

export function membersByKey(selection: OffsideSelection | null): Map<string, SelectionMember> {
  return new Map((selection?.members ?? []).map((m) => [m.key, m]));
}

export function peopleByKey(selection: OffsideSelection | null): Map<string, ScenePerson> {
  return new Map((selection?.people ?? []).map((p) => [p.key, p]));
}

/** The selected people of each role, nearest the attacked goal first. */
export function byRole(selection: OffsideSelection): Record<OffsideRole, SelectionMember[]> {
  const out: Record<OffsideRole, SelectionMember[]> = { passer: [], attacker: [], defender: [] };
  for (const m of selection.members) if (m.role !== null) out[m.role].push(m);
  for (const role of ROLE_ORDER) out[role].sort((a, b) => (a.depth_m ?? Infinity) - (b.depth_m ?? Infinity));
  return out;
}

/** The person as the teams component wants them, to show and correct their team. */
export function teamMemberOf(person: ScenePerson): TeamMember {
  return {
    key: person.key,
    class_name: person.class_name,
    team: person.team,
    source: person.team_source,
    automatic_team: person.automatic_team,
    reason: null,
    margin: null,
    uncertain: person.team_uncertain,
    distances: null,
    fitted: false,
    colour: null,
  };
}

const MANUAL_RADIUS_PX = 14;
const BALL_RADIUS_PX = 14;

/**
 * What a click on the frame (source pixels) picks: the ball when the click
 * is on it, else the person whose box holds it (the smallest box, the one
 * in front), else a person added by hand near their clicked feet. `scale`
 * widens the small targets on big frames.
 */
export function pickAt(selection: OffsideSelection, point: { x: number; y: number }, scale = 1): string | null {
  const near = (p: Point2, radius: number) => Math.hypot(p[0] - point.x, p[1] - point.y) <= radius * scale;
  if (selection.ball && near(selection.ball.image, BALL_RADIUS_PX)) return BALL_KEY;
  const slack = 2 * scale;
  const boxed = selection.people
    .filter(
      (p) =>
        p.box !== null &&
        point.x >= p.box.x_min - slack &&
        point.x <= p.box.x_max + slack &&
        point.y >= p.box.y_min - slack &&
        point.y <= p.box.y_max + slack,
    )
    .sort((a, b) => area(a) - area(b));
  if (boxed.length > 0) return boxed[0].key;
  const manual = selection.people
    .filter((p) => p.box === null && near(p.image, MANUAL_RADIUS_PX))
    .sort((a, b) => dist(a.image, point) - dist(b.image, point));
  return manual[0]?.key ?? null;
}

const area = (p: ScenePerson) => (p.box ? (p.box.x_max - p.box.x_min) * (p.box.y_max - p.box.y_min) : 0);
const dist = (a: Point2, b: { x: number; y: number }) => Math.hypot(a[0] - b.x, a[1] - b.y);

/** A team as a name, e.g. "Team A". */
export function teamName(team: TeamId | null): string {
  return team === null ? 'no team' : `Team ${teamLetter(team)}`;
}

/** "12.3 m from the goal line" or "" without a direction. */
export function formatDepth(depth: number | null): string {
  return depth === null ? '' : `${depth.toFixed(1)} m from the goal line`;
}

/** "x 52.3, z 31.0 m". */
export function formatPitchPoint(p: Point2): string {
  return `x ${p[0].toFixed(1)}, z ${p[1].toFixed(1)} m`;
}

/** A height with its one-sigma error, when it has one. */
export function metres(h: number, sigma: number | null): string {
  return sigma !== null && sigma > 0 ? `${h.toFixed(2)} ± ${sigma.toFixed(2)} m` : `${h.toFixed(2)} m`;
}

/** What the ball's height is and where it came from, in words. */
export function ballHeightText(r: BallReconstruction): string {
  const n = r.trajectory?.observations ?? 0;
  if (r.method === 'manual') return `Height set by you: ${r.height_m.toFixed(2)} m.`;
  if (r.method === 'manual_point_under') {
    return `Over the pitch point you clicked: ${r.height_m.toFixed(2)} m up.`;
  }
  if (r.state === 'airborne' && r.method === 'contact') {
    return `In the air, ${metres(r.height_m, r.sigma_m)} up: over the player it touches at this frame (no path to read).`;
  }
  if (r.state === 'airborne') {
    return `In the air, ${metres(r.height_m, r.sigma_m)} up: its path through ${n} detections in the neighbouring frames flies.`;
  }
  if (r.state === 'ground' && n === 0) return 'On the pitch: at the feet of the player it touches.';
  if (r.state === 'ground') return `On the pitch: its path through ${n} detections in the neighbouring frames rolls there.`;
  return 'Assumed on the pitch: nothing measured its height.';
}
