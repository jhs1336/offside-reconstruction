import type { PlayerPose, Vec3 } from './Player';
import type { PitchDimensions } from './pitch-dimensions';

/**
 * Hand-authored mock scene content used until the scene is loaded from the
 * versioned scene schema. IDs are stable within this scene only; they play
 * the role of tracking IDs and are not real-world player identities.
 */

export type TeamId = 'home' | 'away';
export type PlayerRole = 'GK' | 'DF' | 'MF' | 'FW';

export const TEAM_IDS: readonly TeamId[] = ['home', 'away'];
export const TEAM_NAMES: Readonly<Record<TeamId, string>> = {
  home: 'Home',
  away: 'Away',
};

export interface MockPlayer {
  /** Stable scene ID, e.g. "home-01". */
  readonly id: string;
  /** Short display label, e.g. "H01". */
  readonly label: string;
  readonly team: TeamId;
  readonly role: PlayerRole;
  /** Ground-contact point in world metres (Y = 0 on the pitch). */
  readonly position: Vec3;
  readonly rotation: Vec3;
  readonly pose: PlayerPose;
}

// Pose sign conventions are documented in Player.tsx.
const READY: PlayerPose = {
  leftShoulder: [-0.2, 0, 0.15],
  rightShoulder: [-0.2, 0, -0.15],
  leftElbow: [-0.6, 0, 0],
  rightElbow: [-0.6, 0, 0],
  leftHip: [-0.2, 0, 0.05],
  rightHip: [-0.2, 0, -0.05],
  leftKnee: [0.35, 0, 0],
  rightKnee: [0.35, 0, 0],
};

// Opposite arm and leg swing together: left leg forward, right arm forward.
const JOGGING: PlayerPose = {
  leftShoulder: [0.4, 0, 0.1],
  rightShoulder: [-0.5, 0, -0.1],
  leftElbow: [-1.2, 0, 0],
  rightElbow: [-1.2, 0, 0],
  leftHip: [-0.4, 0, 0],
  rightHip: [0.3, 0, 0],
  leftKnee: [0.3, 0, 0],
  rightKnee: [0.9, 0, 0],
};

/** 4-3-3: offsets in metres from the team's own goal line and the centre line of the width. */
const FORMATION: ReadonlyArray<readonly [PlayerRole, number, number, PlayerPose]> = [
  ['GK', 4, 0, READY],
  ['DF', 18, -20, READY],
  ['DF', 18, -7, READY],
  ['DF', 18, 7, READY],
  ['DF', 18, 20, READY],
  ['MF', 34, -12, JOGGING],
  ['MF', 34, 0, JOGGING],
  ['MF', 34, 12, JOGGING],
  ['FW', 50, -18, JOGGING],
  ['FW', 50, 0, JOGGING],
  ['FW', 50, 18, JOGGING],
];

function buildTeam(team: TeamId, d: PitchDimensions): MockPlayer[] {
  // Home defends the X = 0 goal and attacks +X; away is mirrored.
  const baseX = team === 'home' ? 0 : d.length;
  const attackSign = team === 'home' ? 1 : -1;
  const facing: Vec3 = [0, (attackSign * Math.PI) / 2, 0];
  const prefix = team === 'home' ? 'H' : 'A';
  const centreZ = d.width / 2;

  return FORMATION.map(([role, dx, dz, pose], i) => {
    const number = String(i + 1).padStart(2, '0');
    return {
      id: `${team}-${number}`,
      label: `${prefix}${number}`,
      team,
      role,
      position: [baseX + attackSign * dx, 0, centreZ + dz],
      rotation: facing,
      pose,
    };
  });
}

/** Both mock teams: 11 home players followed by 11 away players. */
export function buildMockPlayers(d: PitchDimensions): MockPlayer[] {
  return [...buildTeam('home', d), ...buildTeam('away', d)];
}

/** Mock ball resting on the centre spot (ball centre one radius above ground). */
export function mockBallPosition(d: PitchDimensions): Vec3 {
  return [d.length / 2, 0.11, d.width / 2];
}
