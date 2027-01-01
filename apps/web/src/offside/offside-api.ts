import { requestJson } from '../video/api';
import type { AttackDirection, Point2, SelectionStatus, Source, Vector3 } from '../selection/selection-api';
import type { TeamId } from '../teams/teams-api';
import type { BodyApproach } from '../bodies/bodies-api';

/**
 * The offside boundary, what it is worked out from and the attackers'
 * margins to it, as the backend calculates them (`backend.vision.offside`). Positions along the pitch are `attack_x_m`:
 * metres growing towards the goal attacked, whichever end that is. With the
 * user's corrections in it, the system's own estimate comes beside it.
 */

/** The parts of a body that count, from the head down. */
export const ELIGIBLE_PARTS = [
  'head', 'neck', 'shoulder', 'torso', 'hip', 'left thigh', 'right thigh', 'left shin', 'right shin', 'left foot', 'right foot',
] as const;
export type EligiblePart = (typeof ELIGIBLE_PARTS)[number];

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
  /** `chosen`: the scene's point of a part the user chose; `marked`: put on the frame by the user. */
  readonly origin?: 'reconstructed' | 'chosen' | 'marked';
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
  readonly sigma_position_m: number;
  readonly sigma_pose_m: number;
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
  /** `chosen`: named by the user. */
  readonly status: 'identified' | 'assumed' | 'missing' | 'chosen';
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
  /** Called on the ground, which has no error of its own: how far its height may still be off (one sigma). */
  readonly height_doubt_m: number | null;
  /** Whose foot its height was checked against. */
  readonly at_foot_of: string | null;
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
  /** Opponents the user said do not count. */
  readonly not_counted?: readonly string[];
  readonly hidden: HiddenOpponents | null;
  readonly second_last: SecondLastOpponent | null;
  readonly ball: OffsideBall | null;
  readonly goal_side_in_view: number | null;
  readonly warnings: readonly string[];
}

/** The boundary: a vertical plane at the ball or the second-last opponent, whichever is nearer the goal line. */
export interface OffsideLine {
  readonly attack_x_m: number;
  /** Where the plane is along the pitch in the world frame. */
  readonly world_x_m: number;
  readonly goal_distance_m: number;
  readonly set_by: 'ball' | 'second_last_opponent' | 'user';
  readonly key: string | null;
  readonly point_m: Vector3;
  readonly ball_attack_x_m: number | null;
  readonly second_last_attack_x_m: number | null;
  /** False: one of the two is not known, and the boundary may be nearer the goal line. */
  readonly complete: boolean;
  readonly reason: string;
  /** How far the user moved it from the calculated one, towards the goal line (m). */
  readonly moved_m?: number | null;
}

export type ErrorSource =
  | 'pitch_calibration'
  | 'camera_model'
  | 'player_localization'
  | 'pose_estimation'
  | 'ball_localization'
  | 'contact_time';

export interface ErrorComponent {
  readonly source: ErrorSource;
  readonly sigma_m: number;
  readonly basis: 'measured' | 'partly' | 'assumed';
  readonly detail: string;
}

export interface MarginUncertainty {
  readonly sigma_m: number;
  /** Half-width of the 95% range. */
  readonly range_m: number;
  /** Largest first. */
  readonly components: readonly ErrorComponent[];
  /** How fast the margin changes (m/s). */
  readonly rate_m_s: number | null;
}

export interface PartMargin {
  readonly point: EligiblePoint;
  readonly margin_m: number;
}

export type Classification = 'offside_position' | 'onside_position' | 'indeterminate';

/** Something the answer rests on that is not settled, and that its uncertainty does not count. */
export interface Doubt {
  readonly code:
    | 'pitch_unchecked' | 'pitch_poor' | 'pitch_thin' | 'pitch_failed' | 'pitch_low' | 'pitch_apart' | 'no_ball_height'
    | 'attack_guessed' | 'attack_contested' | 'attack_passer' | 'attack_contradicted'
    | 'team' | 'unseen' | 'unseen_more' | 'missing_person' | 'no_ball' | 'faint_ball' | 'no_second_last' | 'own_half' | 'too_coarse' | 'preview';
  /** Whom it is about, or `ball`. */
  readonly key: string | null;
  /** Which verdicts are not given while it is open: all of them, an offside position, or none. */
  readonly withholds: 'all' | 'beyond' | 'none';
  /** `too_coarse`: the error that makes it so, most of all. */
  readonly source?: ErrorSource | null;
  /** In words, naming people by their keys. */
  readonly text: string;
}

export interface AttackerMargin {
  readonly key: string;
  readonly team: TeamId | null;
  readonly goalkeeper: boolean;
  readonly reason: string;
  /** Chosen as an attacker in the selection. */
  readonly selected: boolean;
  readonly geometry: 'mesh' | 'joints' | 'ground';
  readonly points: number;
  /** Positive: beyond the boundary. */
  readonly margin_m: number;
  readonly leading: PartMargin;
  /** Each part's most forward point, the most forward part first. */
  readonly parts: readonly PartMargin[];
  /** How much further an arm reaches (it does not count). */
  readonly arm_beyond_m: number | null;
  readonly feet_margin_m: number;
  readonly sigma_position_m: number;
  readonly sigma_pose_m: number;
  readonly uncertainty: MarginUncertainty;
  readonly chance_beyond: number | null;
  readonly classification: Classification;
  readonly explanation: string;
  /** What keeps them from having a verdict, whatever the margin. Empty: the margin alone decided. */
  readonly doubts?: readonly Doubt[];
  readonly notes: readonly string[];
}

export interface OffsideResult {
  readonly schema_version: 1;
  readonly line: OffsideLine | null;
  /** Most forward first. */
  readonly attackers: readonly AttackerMargin[];
  readonly off_pitch: readonly string[];
  readonly cautions: readonly string[];
  /** What is not settled for everyone alike, also what withholds nothing. */
  readonly doubts?: readonly Doubt[];
}

/** Something the user set that the estimate rests on, in words. */
export interface AppliedCorrection {
  readonly kind: string;
  /** The person it is about, or `ball`. */
  readonly key: string | null;
  readonly text: string;
}

/** What everyone is measured on: a reconstruction, or where they stand. */
export type MeasuredBodies = BodyApproach | 'none';

/** The user's corrections of the calculation itself. */
export interface OffsideChoices {
  readonly second_last: string | null;
  /** Opponents who count for the line, or do not, by the user. */
  readonly counted?: Readonly<Record<string, boolean>>;
  readonly bodies: MeasuredBodies | null;
  readonly parts: readonly { readonly key: string; readonly part: EligiblePart; readonly image: Point2 | null }[];
  readonly boundary_x_m: number | null;
}

export interface OffsideEstimate {
  readonly inputs: OffsideInputs;
  readonly result: OffsideResult | null;
  /** What it took from the user because the system could not tell. */
  readonly notes: readonly string[];
}

export interface OffsideStatus {
  readonly state: 'ready' | 'unavailable';
  readonly reason: string | null;
  /** The estimate in effect, with the user's corrections. */
  readonly inputs: OffsideInputs | null;
  /** Null while the attack is not chosen. */
  readonly result: OffsideResult | null;
  /** The corrections in it; none: it is the system's own. */
  readonly corrections: readonly AppliedCorrection[];
  readonly choices: OffsideChoices;
  /** The system's own estimate, without any of them; null when there are none. */
  readonly automatic: OffsideEstimate | null;
  /** The current reconstructions people can be measured on. */
  readonly available_bodies: readonly BodyApproach[];
}

/** An answer the incident had, in short, with what was changed before it. */
export interface PastAnswer {
  readonly number: number;
  readonly made_at: string;
  /** In words, naming people by their keys. Empty for the first, or when it is not known. */
  readonly changes: readonly string[];
  /** The answer as everything is saved now. */
  readonly current: boolean;
  /** It came of going back to the answer given at this time. */
  readonly back_to: string | null;
  /** What was set by hand for it, against now. `unknown`: from before that was kept, so it can only be looked at. */
  readonly corrected: 'same' | 'other' | 'unknown';
  readonly approach: BodyApproach | null;
  readonly line_goal_distance_m: number | null;
  readonly line_set_by: string | null;
  readonly line_key: string | null;
  readonly margins: readonly {
    readonly key: string;
    readonly margin_m: number;
    readonly range_m: number;
    readonly classification: Classification;
    readonly chance_beyond: number | null;
    /** Without a verdict because something was not settled, not because it was too close. */
    readonly unsettled?: boolean;
  }[];
  readonly corrections: readonly AppliedCorrection[];
}
/** What going back to one changed of what is set by hand, and how many corrections were about people not found any more. */
export interface ReturnedAnswer {
  readonly changed: readonly ('pitch' | 'people' | 'teams' | 'selection')[];
  readonly lost: number;
}
/** Set everything by hand as it was for an earlier answer. The one there is now stays among them. Its number is another one on another backend: when it was given is not. */
export const returnTo = (incidentId: string, { number, made_at }: Pick<PastAnswer, 'number' | 'made_at'>) =>
  requestJson<ReturnedAnswer>(`/api/incidents/${encodeURIComponent(incidentId)}/offside/history/${number}/return?made_at=${encodeURIComponent(made_at)}`, { method: 'POST' });

/** Every answer the incident has had, the newest first. */
export const getHistory = (incidentId: string, signal?: AbortSignal) =>
  requestJson<readonly PastAnswer[]>(`/api/incidents/${encodeURIComponent(incidentId)}/offside/history`, { signal });

/** Measured on the bodies the user chose for it, else the best current ones (hybrid, then appearance, then geometric). */
export function getOffside(incidentId: string, signal?: AbortSignal): Promise<OffsideStatus> {
  return requestJson<OffsideStatus>(`/api/incidents/${encodeURIComponent(incidentId)}/offside`, { signal });
}

// --- correcting the calculation: each answers with the new selection -------------

const correction = (incidentId: string, what: string) => `/api/incidents/${encodeURIComponent(incidentId)}/offside/${what}`;
const put = (body: unknown): RequestInit => ({
  method: 'PUT',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});
const remove: RequestInit = { method: 'DELETE' };

/** Name the second-last opponent (null: back to the calculated one). */
export function setSecondLast(incidentId: string, key: string | null): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(correction(incidentId, 'second-last'), key === null ? remove : put({ key }));
}

/** Whether an opponent counts for the line (null: by where they stand). */
export function setCounts(incidentId: string, key: string, counts: boolean | null): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(correction(incidentId, `opponents/${encodeURIComponent(key)}`), counts === null ? remove : put({ counts }));
}

/** What everyone is measured on (null: the system's choice). */
export function setMeasuredBodies(incidentId: string, bodies: MeasuredBodies | null): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(correction(incidentId, 'bodies'), bodies === null ? remove : put({ bodies }));
}

/** The body part a person is measured at, and its most forward point when marked on the frame (null: automatic). */
export function setMeasuredPart(
  incidentId: string,
  key: string,
  choice: { readonly part: EligiblePart; readonly image?: Point2 } | null,
): Promise<SelectionStatus> {
  const url = correction(incidentId, `parts/${encodeURIComponent(key)}`);
  return requestJson<SelectionStatus>(url, choice === null ? remove : put(choice));
}

/** Where the boundary is: a world x, or a point of the pitch in the image it goes through (null: as calculated). */
export function setBoundary(
  incidentId: string,
  place: { readonly x_m: number } | { readonly image: Point2 } | null,
): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(correction(incidentId, 'boundary'), place === null ? remove : put(place));
}
