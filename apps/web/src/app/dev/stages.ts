/** Each part of an incident, and how it is made again from the developer tools. */
import { estimateTrackGround } from '../../ground/ground-api';
import { estimateFrameLandmarks } from '../../pose/pose-api';
import { classifyFrameTeams } from '../../teams/teams-api';
import type { StageId } from '../incident/plan';
import type { Work } from '../incident/work';
import type { StepId } from '../route';

export interface StageInfo {
  readonly label: string;
  /** The step it is looked at in. */
  readonly step: StepId;
  /** Null: somebody has to look at it before it is saved, in its step. */
  readonly make: ((work: Work) => Promise<unknown>) | null;
}
/** A job that follows something needs the video, which the app has open. */
const follow = (which: 'camera' | 'people' | 'ball') => async (work: Work) => {
  const video = work.video.video?.id;
  if (work.video.status !== 'ready' || video === undefined) throw new Error('The incident’s video is not open.');
  await work.follow.jobs[which].start({ video_id: video });
};
export const STAGE: Readonly<Record<StageId, StageInfo>> = {
  moment: { label: 'Moment', step: 'moment', make: null },
  pitch: { label: 'Pitch', step: 'pitch', make: null },
  people: { label: 'People and ball', step: 'players', make: (w) => w.detect() },
  teams: { label: 'Teams', step: 'teams', make: (w) => classifyFrameTeams(w.id) },
  feet: { label: 'Where people stand', step: 'players', make: (w) => w.people.findGround() },
  camera: { label: 'Camera through the shot', step: 'moment', make: follow('camera') },
  tracks: { label: 'Players through the frames', step: 'moment', make: follow('people') },
  places: { label: 'Where they ran', step: 'moment', make: (w) => estimateTrackGround(w.id) },
  ball: { label: 'Ball through the frames', step: 'moment', make: follow('ball') },
  landmarks: { label: 'Body landmarks', step: 'bodies', make: (w) => estimateFrameLandmarks(w.id) },
  bodies: { label: 'Bodies', step: 'bodies', make: async (w) => w.rebuild(w.bodies.method) },
};
/** These the app follows by itself once they are started; after the others it has to read again. */
export const FOLLOWED_BY_APP: ReadonlySet<StageId> = new Set(['people', 'feet', 'camera', 'tracks', 'ball', 'bodies']);
