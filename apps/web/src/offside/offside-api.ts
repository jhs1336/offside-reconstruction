import { requestJson } from '../video/api';
import type { AttackDirection, Source, Vector3 } from '../selection/selection-api';
import type { TeamId } from '../teams/teams-api';
import type { BodyApproach } from '../bodies/bodies-api';

/**
 * What the offside boundary is worked out from, as the backend calculates it
 * (`backend.vision.offside`). Positions along the pitch are `attack_x_m`:
 * metres growing towards the goal attacked, whichever end that is.
 */

export interface OffsideAttack {
  readonly team: TeamId;
  readonly team_source: Source;
  readonly direction: AttackDirection;
  readonly direction_source: Source;
  readonly goal_line_x_m: number;
  readonly sign: 1 | -1;
  readonly length_m: number;
  readonly goal_line_known: boolean;
}

export interface EligiblePoint {
  readonly world_m: Vector3;
  readonly attack_x_m: number;
  readonly part: string;
  readonly confidence: 'high' | 'medium' | 'low' | null;
}

export interface OpponentPosition {
  readonly key: string;
  readonly team: TeamId | null;
  readonly goalkeeper: boolean;
  readonly reason: string;
  /** `mesh`: the body's surface without the arms; `joints`: its landmarks; `ground`: only where they stand. */
  readonly geometry: 'mesh' | 'joints' | 'ground';
  readonly points: number;
  readonly goal_side: EligiblePoint;
  readonly attack_x_m: number;
  readonly goal_distance_m: number;
  readonly beyond_goal_line: boolean;
  readonly feet_attack_x_m: number;
  readonly sigma_m: number;
  readonly rank: number;
  readonly notes: readonly string[];
}

export interface HiddenOpponents {
  readonly count: number;
  readonly source: Source;
  readonly automatic_count: number;
  readonly reason: string;
  readonly goal_in_view: boolean | null;
}

export interface SecondLastOpponent {
  readonly status: 'identified' | 'assumed' | 'missing';
  readonly key: string | null;
  readonly attack_x_m: number | null;
  readonly goal_distance_m: number | null;
  readonly sigma_m: number | null;
  readonly close: readonly string[];
  readonly reason: string;
}

export interface OffsideBall {
  readonly world_m: Vector3;
  readonly height_m: number;
  readonly height_sigma_m: number | null;
  readonly radius_m: number;
  readonly state: 'ground' | 'airborne' | 'unknown' | null;
  readonly method: string | null;
  readonly source: Source;
  readonly centre_attack_x_m: number;
  readonly attack_x_m: number;
  readonly sigma_m: number | null;
  readonly goal_distance_m: number;
  readonly on_ground_attack_x_m: number | null;
  /** Positive: the ball is nearer the goal line than the second-last opponent. */
  readonly ahead_of_second_last_m: number | null;
  readonly notes: readonly string[];
}

export interface OffsideInputs {
  readonly schema_version: 1;
  readonly moment: { readonly frame_index: number | null; readonly time_s: number };
  readonly approach: BodyApproach | null;
  readonly align: 'image' | 'ground';
  readonly attack: OffsideAttack | null;
  /** Nearest the attacked goal line first. */
  readonly opponents: readonly OpponentPosition[];
  /** People in the defending team left out for standing off the pitch. */
  readonly off_pitch: readonly string[];
  readonly hidden: HiddenOpponents | null;
  readonly second_last: SecondLastOpponent | null;
  readonly ball: OffsideBall | null;
  readonly goal_side_in_view: number | null;
  readonly warnings: readonly string[];
}

export interface OffsideStatus {
  readonly state: 'ready' | 'unavailable';
  readonly reason: string | null;
  readonly inputs: OffsideInputs | null;
}

/** Measured on the best current bodies (hybrid, then appearance, then geometric). */
export function getOffside(incidentId: string, signal?: AbortSignal): Promise<OffsideStatus> {
  return requestJson<OffsideStatus>(`/api/incidents/${encodeURIComponent(incidentId)}/offside`, { signal });
}
