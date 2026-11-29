/**
 * Client for team classification (the backend's `teams`): which team each
 * detected player of the incident frame, and each tracked person, is on,
 * found by clustering clothing colours into two kits, and corrected by
 * hand. Team numbers name a kit within one classification only: team A of
 * the incident frame and team A of the tracks need not be the same team.
 */
import type { BoundingBox, DetectionClass } from '../detection/detection-api';
import { requestJson } from '../video/api';

export type TeamId = 0 | 1;

export type NoTeamReason = 'not_player' | 'goalkeeper' | 'no_colour' | 'outlier' | 'too_few';

export interface TeamKit {
  readonly team: TeamId;
  readonly label: string;
  /** The kit's colour ("#rrggbb"): the median of its members' shirt colours. */
  readonly colour: string | null;
  readonly members: number;
  readonly fitted: number;
}

/** Part of a track with one automatic team (video frame indices). */
export interface TeamSegment {
  readonly first_frame: number;
  readonly last_frame: number;
  readonly team: TeamId;
}

export interface TeamMember {
  /** The detection's ID, or the track's ID as text. */
  readonly key: string;
  readonly class_name: DetectionClass;
  readonly team: TeamId | null;
  readonly source: 'automatic' | 'corrected';
  /** The team the kits alone give. */
  readonly automatic_team: TeamId | null;
  readonly reason: NoTeamReason | null;
  /** 0 (equally near both kits) to 1 (on its own kit). */
  readonly margin: number | null;
  /** The automatic team is a close call. */
  readonly uncertain: boolean;
  readonly distances: readonly [number, number] | null;
  readonly fitted: boolean;
  /** The member's shirt colour. */
  readonly colour: string | null;
  readonly box?: BoundingBox | null;
  readonly observations?: number | null;
  readonly confidence?: number | null;
  /**
   * A track's automatic team along it. More than one segment: the colours
   * changed team part-way, most likely an identity switch of the tracker.
   */
  readonly segments?: readonly TeamSegment[] | null;
}

export interface TeamClassification {
  readonly schema_version: 1;
  readonly created_at: string;
  readonly method: {
    readonly features: string;
    readonly clustering: string;
    readonly masked: number;
  };
  readonly teams: readonly TeamKit[];
  readonly members: readonly TeamMember[];
  readonly separation: number | null;
  readonly one_kit: boolean;
  readonly warnings: readonly string[];
  readonly elapsed_s: number;
}

export interface FrameTeamRecord {
  readonly schema_version: 1;
  readonly incident_id: string;
  readonly created_at: string;
  readonly detections_created_at: string;
  readonly detections_corrected_at: string | null;
  readonly pixel_sha256: string;
  readonly corrected_at: string | null;
  readonly result: TeamClassification;
}

/** `stale`: the detections changed since; classify again (corrections carry over). */
export interface FrameTeamStatus {
  readonly state: 'none' | 'current' | 'stale';
  readonly record: FrameTeamRecord | null;
}

export interface TrackTeamRecord {
  readonly schema_version: 1;
  readonly incident_id: string;
  readonly created_at: string;
  /** The tracking run these teams are of. */
  readonly tracks_created_at: string;
  readonly corrected_at: string | null;
  readonly result: TeamClassification;
}

const frameUrl = (incidentId: string) => `/api/incidents/${encodeURIComponent(incidentId)}/teams`;
const trackUrl = (incidentId: string) => `/api/incidents/${encodeURIComponent(incidentId)}/player-tracks/teams`;
const json = (body: unknown): RequestInit => ({
  method: 'PUT',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});

export function getFrameTeams(incidentId: string, signal?: AbortSignal): Promise<FrameTeamStatus> {
  return requestJson<FrameTeamStatus>(frameUrl(incidentId), { signal });
}

/** Classify the saved detections of the incident frame; the result is saved. */
export function classifyFrameTeams(incidentId: string): Promise<FrameTeamRecord> {
  return requestJson<FrameTeamRecord>(frameUrl(incidentId), { method: 'POST' });
}

/** Set a detected person's team by hand; `null`: in neither team. */
export function setMemberTeam(incidentId: string, detectionId: string, team: TeamId | null): Promise<FrameTeamRecord> {
  return requestJson<FrameTeamRecord>(`${frameUrl(incidentId)}/members/${encodeURIComponent(detectionId)}`, json({ team }));
}

export function resetMemberTeam(incidentId: string, detectionId: string): Promise<FrameTeamRecord> {
  return requestJson<FrameTeamRecord>(`${frameUrl(incidentId)}/members/${encodeURIComponent(detectionId)}`, {
    method: 'DELETE',
  });
}

export function getTrackTeams(incidentId: string, signal?: AbortSignal): Promise<TrackTeamRecord> {
  return requestJson<TrackTeamRecord>(trackUrl(incidentId), { signal });
}

export function setTrackTeam(incidentId: string, trackId: number, team: TeamId | null): Promise<TrackTeamRecord> {
  return requestJson<TrackTeamRecord>(`${trackUrl(incidentId)}/tracks/${trackId}`, json({ team }));
}

export function resetTrackTeam(incidentId: string, trackId: number): Promise<TrackTeamRecord> {
  return requestJson<TrackTeamRecord>(`${trackUrl(incidentId)}/tracks/${trackId}`, { method: 'DELETE' });
}

/**
 * Colours that draw a team on the frame. Kit colours are shown as swatches,
 * but are no good for boxes: a navy or black kit vanishes on a dark shirt.
 */
export const TEAM_COLOUR: Record<TeamId, string> = { 0: '#ffb000', 1: '#00c2ff' };
export const NO_TEAM_COLOUR = '#9aa0a6';

export function teamLetter(team: TeamId | null | undefined): string {
  return team === null || team === undefined ? '–' : team === 0 ? 'A' : 'B';
}

export const REASON_LABEL: Record<NoTeamReason, string> = {
  not_player: 'not a player',
  goalkeeper: 'goalkeeper: own kit',
  no_colour: 'kit not visible',
  outlier: 'kit matches neither team',
  too_few: 'too few players to find the kits',
};

/**
 * A track's team in one frame: the hand-set team in every frame, else the
 * automatic team of the segment the frame is in (or the last one before it).
 */
export function teamAtFrame(member: TeamMember, frameIndex: number): TeamId | null {
  const segments = member.segments ?? [];
  if (member.source === 'corrected' || segments.length === 0) return member.team;
  let current = segments[0];
  for (const s of segments) {
    if (s.first_frame <= frameIndex) current = s;
    else break;
  }
  return current.team;
}

/** Whether a track's automatic team changes along it. */
export function changesTeam(member: TeamMember | undefined): boolean {
  return (member?.segments?.length ?? 0) > 1;
}

/** Members by key. */
export function membersByKey(result: TeamClassification | null | undefined): Map<string, TeamMember> {
  return new Map((result?.members ?? []).map((m) => [m.key, m]));
}
