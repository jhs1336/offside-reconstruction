/** What the developer tools' own parts share: the panel, what is drawn, and what they have read of the open incident. */
import { useSyncExternalStore } from 'react';
import type { AutomaticCalibration, ManualCalibration } from '../../calibration/calibration-api';
import type { DetectionRecord } from '../../detection/detection-api';
import type { FrameGroundRecord, TrackGroundRecord } from '../../ground/ground-api';
import type { FrameLandmarkRecord } from '../../pose/pose-api';
import type { FrameTeamRecord, TrackTeamRecord } from '../../teams/teams-api';
import type { BallTrackRecord } from '../../video/ball-track-api';
import type { CameraTrackRecord } from '../../video/camera-track-api';
import type { PickedPerson, PlayerTrackRecord } from '../../video/player-tracks-api';
import { keep, readKept } from '../keep';
import type { LayerId } from './layers';

export const INCIDENT_TABS = [
  ['step', 'This step'], ['layers', 'Layers'], ['tracks', 'Tracks'], ['stages', 'Stages'], ['files', 'Files'], ['state', 'State'],
] as const;
export const APP_TABS = [
  ['incidents', 'Incidents'], ['videos', 'Videos'], ['labels', 'Labels'], ['backend', 'Backend'], ['log', 'Log'], ['api', 'API'], ['browser', 'Browser data'], ['trash', 'Trash'],
] as const;
export type IncidentTab = (typeof INCIDENT_TABS)[number][0];
export type AppTab = (typeof APP_TABS)[number][0];
export type TabId = IncidentTab | AppTab;
export const isIncidentTab = (tab: TabId): tab is IncidentTab => INCIDENT_TABS.some(([id]) => id === tab);

/** What is saved about the open incident that the app itself does not keep whole. */
export interface Saved {
  /** The calibration worked out again (or as it is being tried), with everything it was checked against. */
  readonly check: AutomaticCalibration | ManualCalibration | null;
  readonly checking: boolean;
  readonly checkError: string | null;
  readonly detections: DetectionRecord | null;
  readonly teams: FrameTeamRecord | null;
  readonly landmarks: FrameLandmarkRecord | null;
  readonly ground: FrameGroundRecord | null;
  readonly camera: CameraTrackRecord | null;
  readonly tracks: PlayerTrackRecord | null;
  readonly trackTeams: TrackTeamRecord | null;
  readonly trackGround: TrackGroundRecord | null;
  readonly ball: BallTrackRecord | null;
}
export const NOTHING_SAVED: Saved = {
  check: null, checking: false, checkError: null, detections: null, teams: null, landmarks: null, ground: null, camera: null, tracks: null, trackTeams: null, trackGround: null, ball: null,
};

/** The panel, kept in the browser for next time. */
interface Panel {
  readonly tab: TabId;
  /** Its height in pixels, when it does not fill the window. */
  readonly height: number;
  /** Only its tabs are in sight. */
  readonly folded: boolean;
  /** Whether it fills the window, for each tab. */
  readonly full: Readonly<Partial<Record<TabId, boolean>>>;
  readonly layers: Readonly<Partial<Record<LayerId, boolean>>>;
}
export interface DevState extends Panel {
  /** Where in the panel the open incident's tabs are drawn: they are part of its own screen, so that they follow it. */
  readonly host: HTMLElement | null;
  readonly saved: Saved;
  /** The incident's file that is open, by its name. */
  readonly file: string | null;
  /** Scores a detection needs to be drawn: the detector's own for each class, or one for all. */
  readonly score: number | null;
  /** What a click on the footage does for these tools. */
  readonly picking: 'point' | 'track' | null;
  /** The spot clicked, in frame pixels. */
  readonly point: readonly [number, number] | null;
  readonly person: PickedPerson | null;
  /** The plane that can be slid along the pitch (m; null: at the offside line). */
  readonly planeX: number | null;
  /** The video over the 3D: how much of it, or only where the two differ. */
  readonly video: number;
  readonly difference: boolean;
  /** Which line colours the detectors would keep, being tried: the address of that picture. */
  readonly preview: string | null;
}

const KEPT = 'dev';
const PANEL: Panel = { tab: 'step', height: 340, folded: false, full: { labels: true }, layers: {} };
let state: DevState = {
  ...readKept(KEPT, PANEL),
  host: null, saved: NOTHING_SAVED, file: null, score: null, picking: null, point: null, person: null, planeX: null, video: 0.5, difference: false, preview: null,
};
const watching = new Set<() => void>();
const watch = (changed: () => void) => {
  watching.add(changed);
  return () => void watching.delete(changed);
};

export function setDev(to: Partial<DevState>): void {
  state = { ...state, ...to };
  if ('tab' in to || 'height' in to || 'folded' in to || 'full' in to || 'layers' in to) {
    const { tab, height, folded, full, layers } = state;
    keep(KEPT, { tab, height, folded, full, layers });
  }
  for (const changed of watching) changed();
}
export const getDev = () => state;
export function useDev<T>(part: (state: DevState) => T): T {
  return useSyncExternalStore(watch, () => part(state));
}
export const showLayer = (id: LayerId, on: boolean) => setDev({ layers: { ...state.layers, [id]: on } });
/** Opens the tab, and the panel if only its tabs were in sight. */
export const openTab = (tab: TabId) => setDev({ tab, folded: false });
