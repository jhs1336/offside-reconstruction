/** Reads what the tools show and the app does not keep whole, again whenever the app has changed it. */
import { useEffect, useMemo } from 'react';
import { getCalibration, solveAutomatic, solveIncidentCalibration, type CalibrationRecord } from '../../calibration/calibration-api';
import { getFrameGround, getTrackGround } from '../../ground/ground-api';
import { getFrameLandmarks } from '../../pose/pose-api';
import { getFrameTeams, getTrackTeams } from '../../teams/teams-api';
import { tracksVersion } from '../../video/player-tracks-api';
import type { Work } from '../incident/work';
import { stageIn } from '../incident/plan';
import { NOTHING_SAVED, setDev, useDev, type Saved } from './store';
import { useRead } from './use-read';

/** The saved calibration worked out once more, without saving it: what it was checked against is not kept with it. */
export async function checkAgain(id: string, r: CalibrationRecord, signal?: AbortSignal) {
  const points = r.points.map(({ landmark_id, u, v }) => ({ landmark_id, u, v }));
  const lines = (r.lines ?? []).map(({ line_id, u1, v1, u2, v2 }) => ({ line_id, u1, v1, u2, v2 }));
  return r.method === 'automatic' ? solveAutomatic(id, points, signal, r.automatic?.ends === 'swapped_by_user', lines) : solveIncidentCalibration(id, points, signal, lines);
}

export interface SavedReads {
  readonly saved: Saved;
  readonly again: { readonly landmarks: () => void; readonly ground: () => void; readonly teams: () => void; readonly trackTeams: () => void };
}
export function useSaved(work: Work | null): SavedReads {
  const id = work?.id ?? null;
  const layers = useDev((s) => s.layers);
  const tab = useDev((s) => s.tab);
  const step = tab === 'step' ? work?.step.id : null;
  const read = <T,>(wanted: boolean, version: unknown) => (wanted && id !== null && version ? `${id}|${JSON.stringify(version)}` as T : null);

  const calibration = work?.calibration ?? null;
  const tried = work?.pitch.tried ?? null;
  const wantsCheck = tried === null && (step === 'pitch' || ['detected', 'residuals', 'landmarks', 'grid', 'goals'].some((l) => layers[l as 'grid']));
  const check = useRead(read<string>(wantsCheck, calibration?.updated_at), async (signal) => checkAgain(id!, await getCalibration(id!, signal), signal));

  const d = work?.detections ?? null;
  const detected = d === null ? null : [d.created_at, d.corrected_at];
  const made = (stage: 'teams' | 'feet' | 'landmarks') => stageIn(work?.plan ?? null, stage)?.made_at ?? null;
  const landmarks = useRead(read<string>(step === 'players' || step === 'bodies' || !!layers.pose, detected && [detected, made('landmarks')]), (signal) => getFrameLandmarks(id!, signal));
  const ground = useRead(read<string>(step === 'players' || !!layers.feet, detected && [detected, calibration?.updated_at, made('feet')]), (signal) => getFrameGround(id!, signal));
  const teams = useRead(read<string>(step === 'teams' || step === 'players', detected && [detected, made('teams'), work?.people.status?.corrected_at]), (signal) => getFrameTeams(id!, signal));

  const jobs = work?.follow.jobs ?? null;
  const camera = jobs?.camera.status?.record ?? null;
  const tracks = jobs?.people.status?.record ?? null;
  const ball = jobs?.ball.status?.record ?? null;
  const version = tracksVersion(tracks);
  const trackTeams = useRead(read<string>(tab === 'tracks' || !!layers.trackTeams, version), (signal) => getTrackTeams(id!, signal));
  const trackGround = useRead(read<string>(tab === 'tracks' || !!layers.trackFeet, version && [version, camera?.created_at, stageIn(work?.plan ?? null, 'places')?.made_at]), (signal) => getTrackGround(id!, signal));

  const saved = useMemo<Saved>(() => ({
    check: tried ?? check.data, checking: wantsCheck && check.data === null && check.error === null, checkError: check.error,
    detections: d, teams: teams.data?.record ?? null, landmarks: landmarks.data?.record ?? null, ground: ground.data?.record ?? null,
    camera, tracks, trackTeams: trackTeams.data, trackGround: trackGround.data?.record ?? null, ball,
  }), [tried, check.data, check.error, wantsCheck, d, teams.data, landmarks.data, ground.data, camera, tracks, trackTeams.data, trackGround.data, ball]);
  useEffect(() => setDev({ saved }), [saved]);
  useEffect(() => () => setDev({ saved: NOTHING_SAVED, picking: null, point: null, person: null, planeX: null, preview: null }), []);
  return { saved, again: { landmarks: landmarks.again, ground: ground.again, teams: teams.again, trackTeams: trackTeams.again } };
}
