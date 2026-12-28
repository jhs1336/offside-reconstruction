/**
 * Client for the offside selection (the backend's `selection`): the people
 * and ball of the incident frame on the pitch, and which of them the
 * offside workflow uses — the attacking team and direction, the passer,
 * the attacking players, the potentially relevant defenders and the ball —
 * suggested by the system and corrected by the user.
 *
 * Every person has one key (the detection's ID, or `man_000` for one
 * added by hand) used by the frame overlay and the 3D scene alike. Image
 * points are source pixels; pitch points are metres (`x` along the length
 * from the left goal line, `z` across from the top touchline); world
 * points add the height `y`, so a pitch point (x, z) is world (x, 0, z).
 */
import type { BoundingBox, DetectionClass } from '../detection/detection-api';
import type { TeamId, TeamKit } from '../teams/teams-api';
import type { BallReconstruction } from '../world/world-api';
import { requestJson } from '../video/api';

export type OffsideRole = 'attacker' | 'defender' | 'passer';
/** The goal attacked: `left` at x = 0, `right` at x = length. */
export type AttackDirection = 'left' | 'right';
export type Source = 'automatic' | 'corrected';
/** With its own button, or by going on from the step that asks. */
export type ConfirmedHow = 'said';
/** The drawn lines sit on the painted ones; nobody in the picture was missed; someone is a player, in the team they have. */
export type Confirmable = 'pitch' | 'everyone' | 'person';
export type PlacementMethod = 'feet' | 'temporal' | 'mask' | 'hips' | 'box' | 'clicked';
export type Point2 = readonly [number, number];
export type Vector3 = readonly [number, number, number];

export interface ScenePerson {
  readonly key: string;
  readonly origin: 'detection' | 'manual';
  readonly class_name: DetectionClass;
  readonly score: number | null;
  readonly box: BoundingBox | null;
  readonly team: TeamId | null;
  readonly team_source: Source;
  readonly automatic_team: TeamId | null;
  readonly team_uncertain: boolean;
  /** `tracks`: a close call in this frame alone, settled by the frames around it. */
  readonly team_from?: 'frame' | 'tracks';
  /** The user confirmed that they are a player, in this team. */
  readonly confirmed?: ConfirmedHow | null;
  /** Where the person meets the pitch, in the image. */
  readonly image: Point2;
  readonly pitch_m: Point2;
  readonly method: PlacementMethod;
  readonly placement_source: Source;
  /** The system's pitch position, when the user clicked another. */
  readonly automatic_pitch_m: Point2 | null;
  readonly uncertainty_m: number | null;
  /** In the air at this frame, from their track (null: no track, or one frame cannot tell). */
  readonly airborne?: boolean | null;
  readonly airborne_height_m?: number | null;
}

export interface SceneBall {
  /** `track`: the ball track's point, when the detector found no ball in the frame; `scan`: where the search that suggested the frame saw it, when neither has it. */
  readonly origin: 'detection' | 'track' | 'scan' | 'clicked';
  /** Barely seen in this frame. */
  readonly faint?: boolean;
  readonly detection_id: string | null;
  readonly score: number | null;
  /** The ball's centre in the image. */
  readonly image: Point2;
  /** Its centre's height above the pitch (its radius on the ground). */
  readonly height_m: number;
  readonly pitch_m: Point2;
  readonly world_m: Vector3;
  readonly source: Source;
  /** Its apparent diameter (px), when detected. */
  readonly size_px?: number | null;
  /** How its height was read, and the evidence (null: the calibration has no full camera). */
  readonly reconstruction?: BallReconstruction | null;
}

export interface AttackChoice {
  readonly team: TeamId | null;
  readonly team_source: Source;
  readonly automatic_team: TeamId | null;
  readonly team_reason: string | null;
  readonly direction: AttackDirection | null;
  readonly direction_source: Source;
  readonly automatic_direction: AttackDirection | null;
  readonly direction_reason: string | null;
  /** Players of both teams about as near the ball: the first is taken to play it. */
  readonly contested?: readonly string[];
}

export interface SelectionMember {
  readonly key: string;
  readonly role: OffsideRole | null;
  readonly source: Source;
  readonly automatic_role: OffsideRole | null;
  /** Why the system gave its role (or none). */
  readonly reason: string | null;
  /** Distance from the attacked goal line (m); smaller is nearer the goal. */
  readonly depth_m: number | null;
}

/** Whom the pass was for: a suggestion, which changes nothing in the calculation. */
export interface ReceiverSuggestion {
  /** The one in effect: the user's, else the system's (null: it cannot say). */
  readonly key: string | null;
  readonly source: Source;
  readonly automatic_key: string | null;
  readonly probability: number | null;
  /** Likely enough to be looked at first. */
  readonly sure: boolean;
  /** Likeliest first. */
  readonly chances: readonly { readonly key: string; readonly probability: number; readonly angle_deg: number; readonly miss_m: number; readonly reason: string }[];
  readonly nobody: number | null;
  /** Who had the ball next; `kept`: the passer again. */
  readonly outcome: 'received' | 'opponent' | 'kept' | 'unseen';
  readonly reached: string | null;
  readonly watched_s: number | null;
}

export interface SuggestionLine {
  readonly by: 'second_last_opponent' | 'only_opponent' | 'ball';
  readonly key: string | null;
  readonly x_m: number;
  readonly depth_m: number;
}

export interface SceneCamera {
  readonly position_m: Vector3;
  /** World axes to camera axes (OpenCV: x right, y down, z forward), by rows. */
  readonly rotation_world_to_camera: readonly [Vector3, Vector3, Vector3];
  readonly focal_px: number;
  readonly image_width: number;
  readonly image_height: number;
}

/** The backend's pitch size (snake case). */
export interface PitchSize {
  readonly length: number;
  readonly width: number;
  readonly penalty_area_depth: number;
  readonly penalty_area_width: number;
  readonly goal_area_depth: number;
  readonly goal_area_width: number;
  readonly goal_width: number;
  readonly penalty_spot_distance: number;
  readonly centre_circle_radius: number;
}

export interface SelectionSettings {
  readonly passer_radius_m: number;
  readonly margin_m: number;
  readonly keeper_zone_m: number;
}

/**
 * What the calibration knows of the pitch's size: a length or width is known
 * when measured or entered for the video, otherwise assumed. Positions near
 * `anchor_end`'s goal line (the end the frame shows) are exact even when the
 * length is not known; the halfway line and far end are then assumed.
 */
export interface PitchKnowledge {
  readonly length_known: boolean;
  readonly width_known: boolean;
  readonly anchor_end: 'left' | 'right' | null;
}

/** The end of the pitch whose markings are sure when the length is not known; null when it is known. */
export function assumedFrom(pitch: PitchKnowledge | null | undefined): 'left' | 'right' | 'unknown' | null {
  if (pitch === null || pitch === undefined || pitch.length_known) return null;
  return pitch.anchor_end ?? 'unknown';
}

export interface OffsideSelection {
  readonly schema_version: 1;
  readonly dimensions: PitchSize;
  /** Null or missing for calibrations from before this was kept (treated as known). */
  readonly pitch?: PitchKnowledge | null;
  readonly camera: SceneCamera | null;
  readonly kits: readonly TeamKit[];
  readonly people: readonly ScenePerson[];
  readonly ball: SceneBall | null;
  /** The ball the system found, when the user put it elsewhere. */
  readonly automatic_ball: SceneBall | null;
  readonly attack: AttackChoice;
  readonly members: readonly SelectionMember[];
  /** Null or missing: who passes, or the play around the frame, is not known. */
  readonly receiver?: ReceiverSuggestion | null;
  readonly line: SuggestionLine | null;
  /** Opponents out of the frame, as the user said; null or missing: not said. */
  readonly opponents_out_of_view?: number | null;
  readonly settings: SelectionSettings;
  readonly warnings: readonly string[];
}

export interface SelectionInputs {
  readonly detections_created_at: string;
  readonly detections_corrected_at: string | null;
  readonly teams_created_at: string | null;
  readonly calibration_updated_at: string;
  /** `boxes`: no ground positions of these detections and this calibration. */
  readonly placement: 'ground_positions' | 'boxes';
  readonly ground_positions_created_at: string | null;
}

/** Someone who seems to have no label, by the frames around this one or a closer look at it: nobody until the user adds them. */
export interface MissingPerson {
  readonly id: string;
  /** `closer`: found when this frame was looked at larger; `faint`: found in it, but not surely enough to be shown; `hidden`: only in the frames before and after, or taken for whoever they stand behind. */
  readonly kind: 'closer' | 'faint' | 'hidden';
  /** Whom a role brings in, with an outline and a body (null: only the frames around show them). */
  readonly detection_id: string | null;
  readonly class_name: DetectionClass;
  readonly box: BoundingBox;
  readonly image: Point2;
  readonly pitch_m: Point2;
  readonly uncertainty_m: number;
  readonly team: TeamId | null;
  readonly chance: number;
  readonly before_frames: number;
  readonly after_frames: number;
}

/** `unavailable`: `reason` says what is missing (detections, a calibration). */
export interface SelectionStatus {
  readonly state: 'ready' | 'unavailable';
  readonly reason: string | null;
  readonly inputs: SelectionInputs | null;
  /** When the user last changed the selection; null: never. */
  readonly corrected_at: string | null;
  /** Corrections whose person was not found again after detecting again. */
  readonly lost: number;
  /** What the user confirmed, besides people. */
  readonly confirmed?: Readonly<Partial<Record<'pitch' | 'everyone', ConfirmedHow>>>;
  /** Who seems to be missing from the frame, the surest first. */
  readonly missing?: readonly MissingPerson[];
  readonly selection: OffsideSelection | null;
}

const base = (incidentId: string) => `/api/incidents/${encodeURIComponent(incidentId)}/selection`;
const member = (incidentId: string, key: string) => `${base(incidentId)}/members/${encodeURIComponent(key)}`;
const send = (method: 'PUT' | 'POST', body: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});
const remove: RequestInit = { method: 'DELETE' };

export function getSelection(incidentId: string, signal?: AbortSignal): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(base(incidentId), { signal });
}

/** Drop every correction: back to the system's selection. */
export function resetSelection(incidentId: string): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(base(incidentId), remove);
}

/** What was found is right (`key`: whom, for a person). It lapses when that changes. */
export function confirmFound(incidentId: string, what: Confirmable, key: string | null = null): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/confirmed`, send('PUT', { what, key }));
}

export function takeBack(incidentId: string, what: Confirmable, key: string | null = null): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/confirmed/${what}${key === null ? '' : `?key=${encodeURIComponent(key)}`}`, remove);
}

export function setAttackTeam(incidentId: string, team: TeamId): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/attack/team`, send('PUT', { team }));
}

export function resetAttackTeam(incidentId: string): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/attack/team`, remove);
}

export function setAttackDirection(incidentId: string, direction: AttackDirection): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/attack/direction`, send('PUT', { direction }));
}

export function resetAttackDirection(incidentId: string): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/attack/direction`, remove);
}

/** How many opponents are out of the frame, nearer the goal than everyone in view (2: two or more). */
export function setOpponentsOutOfView(incidentId: string, count: number): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/opponents-out-of-view`, send('PUT', { count }));
}

export function resetOpponentsOutOfView(incidentId: string): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/opponents-out-of-view`, remove);
}

/** A person's offside role by hand (`null`: not selected). */
export function setOffsideRole(incidentId: string, key: string, role: OffsideRole | null): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${member(incidentId, key)}/role`, send('PUT', { role }));
}

export function resetOffsideRole(incidentId: string, key: string): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${member(incidentId, key)}/role`, remove);
}

/** Whom the pass was for (null: back to the suggestion). */
export function setReceiver(incidentId: string, key: string | null): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/receiver`, key === null ? remove : send('PUT', { key }));
}

/** Where a person stands, clicked in the image. */
export function setPlacement(incidentId: string, key: string, image: Point2): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${member(incidentId, key)}/placement`, send('PUT', { image }));
}

export function resetPlacement(incidentId: string, key: string): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${member(incidentId, key)}/placement`, remove);
}

/**
 * The ball's centre in the image, its height, or the pitch point under it
 * clicked in the image; a missing one is kept (a height replaces a point
 * under it, and the other way round).
 */
export function setBall(
  incidentId: string,
  change: { readonly image?: Point2; readonly height_m?: number; readonly under_image?: Point2 },
): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/ball`, send('PUT', change));
}

/** Back to the system's height for the ball (its place is kept). */
export function resetBallHeight(incidentId: string): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/ball/height`, remove);
}

/** Back to the detected ball (or none). */
export function resetBall(incidentId: string): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/ball`, remove);
}

/** A person the detector missed, standing where the user clicked their feet. */
export function addPerson(
  incidentId: string,
  person: { readonly image: Point2; readonly team: TeamId | null; readonly role?: OffsideRole | null },
): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/people`, send('POST', person));
}

/** Add someone `hidden` where the frames around have them; `team`: when the user says which. */
export function addMissing(incidentId: string, missingId: string, team: TeamId | null = null): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/missing/${encodeURIComponent(missingId)}`, send('POST', { team }));
}

/** The user looked: nobody is there. */
export function nobodyThere(incidentId: string, missingId: string): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/missing/${encodeURIComponent(missingId)}`, remove);
}

export function setPersonTeam(incidentId: string, key: string, team: TeamId | null): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/people/${encodeURIComponent(key)}/team`, send('PUT', { team }));
}

export function removePerson(incidentId: string, key: string): Promise<SelectionStatus> {
  return requestJson<SelectionStatus>(`${base(incidentId)}/people/${encodeURIComponent(key)}`, remove);
}
