/** An offside answer of the backend's, for tests: two opponents, two attackers, one of them too close to call. */
import type {
  AttackerMargin, OffsideInputs, OffsideResult, OffsideStatus, OpponentPosition,
} from '../offside/offside-api';

export const opponent = (key: string, rank: number, goalDistance: number, over: Partial<OpponentPosition> = {}): OpponentPosition => ({
  key, team: 1, goalkeeper: false, reason: 'in Team B, the defending team', geometry: 'mesh', points: 12139,
  goal_side: { world_m: [105 - goalDistance, 0.4, 30], attack_x_m: 105 - goalDistance, part: 'left foot', confidence: 'high' },
  attack_x_m: 105 - goalDistance, goal_distance_m: goalDistance, beyond_goal_line: false,
  feet_attack_x_m: 104.7 - goalDistance, sigma_m: 0.2, sigma_position_m: 0.16, sigma_pose_m: 0.12, rank, notes: [], ...over,
});

/** The backend's answer for `count` opponents out of view (`corrected`: the user said so). */
export function offsideInputs(count: number, corrected: boolean): OffsideInputs {
  const second = count === 1 ? 'det_002' : 'det_003';
  const distance = count === 1 ? 16.6 : 19.7;
  return {
    schema_version: 1, moment: { frame_index: 30, time_s: 1.2 }, approach: 'hybrid', align: 'image',
    attack: {
      team: 0, team_source: 'automatic', direction: 'right', direction_source: 'automatic', goal_line_x_m: 105, sign: 1,
      length_m: 105, goal_line_known: true,
    },
    opponents: [opponent('det_002', 1, 16.6), opponent('det_003', 2, 19.7)],
    off_pitch: [],
    hidden: {
      count, source: corrected ? 'corrected' : 'automatic', automatic_count: 1,
      reason: 'no goalkeeper is in view and the goal is out of the frame', goal_in_view: false,
    },
    second_last: {
      status: corrected ? 'identified' : 'assumed', key: second, attack_x_m: 105 - distance, goal_distance_m: distance,
      sigma_m: 0.2, close: [], reason: 'why',
    },
    ball: {
      world_m: [61, 1.92, 30], height_m: 1.92, height_sigma_m: 0.2, height_doubt_m: null, at_foot_of: null, radius_m: 0.11, state: 'airborne', method: 'trajectory',
      source: 'automatic', centre_attack_x_m: 61, attack_x_m: 61.11, sigma_m: 0.2, goal_distance_m: 43.89,
      on_ground_attack_x_m: 64.8, ahead_of_second_last_m: 61.11 - (105 - distance), notes: ['In the air, 1.92 m up.'],
    },
    goal_side_in_view: 0.3, warnings: [],
  };
}

export const attackerMargin = (key: string, margin: number, over: Partial<AttackerMargin> = {}): AttackerMargin => {
  const at = (part: string, m: number, up: number) =>
    ({ margin_m: m, point: { world_m: [88.4 + m, up, 30], attack_x_m: 88.4 + m, part, confidence: 'high' } }) as const;
  return {
    key, team: 0, goalkeeper: false, reason: 'in Team A, the attacking team', selected: false, geometry: 'mesh', points: 12139,
    margin_m: margin, leading: at('head', margin, 1.7), parts: [at('head', margin, 1.7), at('left foot', margin - 0.2, 0.1)],
    arm_beyond_m: 0.31, feet_margin_m: margin - 0.3, sigma_position_m: 0.05, sigma_pose_m: 0.05,
    uncertainty: {
      sigma_m: 0.0765, range_m: 0.15, rate_m_s: 5,
      components: [
        { source: 'pose_estimation', sigma_m: 0.06, basis: 'partly', detail: 'why pose' },
        { source: 'pitch_calibration', sigma_m: 0.047, basis: 'measured', detail: 'why calibration' },
      ],
    },
    chance_beyond: 0.85, classification: 'indeterminate', explanation: 'It could be on either side.', notes: [], ...over,
  };
};

export const RESULT: OffsideResult = {
  schema_version: 1,
  line: {
    attack_x_m: 88.4, world_x_m: 88.4, goal_distance_m: 16.6, set_by: 'second_last_opponent', key: 'det_002',
    point_m: [88.4, 0.4, 30], ball_attack_x_m: 61.11, second_last_attack_x_m: 88.4, complete: true, reason: 'At det_002.',
  },
  attackers: [
    attackerMargin('det_001', 0.08),
    attackerMargin('det_000', -28.4, { classification: 'onside_position', chance_beyond: 0, arm_beyond_m: null }),
  ],
  off_pitch: [],
  cautions: ['The boundary assumes one more opponent out of view.'],
};

export const offsideStatus = (over: Partial<OffsideStatus> = {}): OffsideStatus => ({
  state: 'ready', reason: null, inputs: offsideInputs(1, false), result: RESULT, corrections: [],
  choices: { second_last: null, bodies: null, parts: [], boundary_x_m: null }, automatic: null, available_bodies: ['hybrid', 'appearance'],
  ...over,
});

/** The same with the boundary moved 0.4 m by the user, and the system's own beside it. */
export const correctedStatus = (): OffsideStatus =>
  offsideStatus({
    result: {
      ...RESULT,
      line: { ...RESULT.line!, set_by: 'user', key: null, attack_x_m: 88.8, world_x_m: 88.8, goal_distance_m: 16.2, moved_m: 0.4, reason: 'You placed it.' },
      attackers: [attackerMargin('det_001', -0.32, { classification: 'onside_position' }), RESULT.attackers[1]],
    },
    corrections: [{ kind: 'boundary', key: null, text: 'The boundary is at x 88.80 m.' }],
    choices: { second_last: null, bodies: null, parts: [], boundary_x_m: 88.8 },
    automatic: { inputs: offsideInputs(1, false), result: RESULT, notes: [] },
  });
