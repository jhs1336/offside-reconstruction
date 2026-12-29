// @vitest-environment node
import { describe, expect, it } from 'vitest';
import type { DetectionRecord } from '../../detection/detection-api';
import type { PlayerTrackRecord } from '../../video/player-tracks-api';
import { activityOf, allLeft, type Situation } from './activity';
import { JUST_STARTED } from './run';
import type { Making } from './use-incident';
import { refereesIn } from './use-referees';

const making = (id: Making['id'], label = ''): Making => ({ id, label, usual: null, run: JUST_STARTED });
const situation = (s: Partial<Situation>): Situation => ({ step: 'players', part: null, run: JUST_STARTED, bodiesUsual: null, held: false, todo: [], byItself: true, missing: null, job: null, ahead: null, pitch: null, bodiesQueued: false, failed: [], ...s });

describe('what is running', () => {
  it('is nothing when nothing runs and nothing is lined up', () => {
    expect(activityOf(situation({}))).toBeNull();
    // A finished incident: what is missing does not start until it is asked for.
    expect(activityOf(situation({ byItself: false, todo: ['camera', 'tracks'] }))).toBeNull();
  });
  it('can be several things at once, with what follows in order', () => {
    const a = activityOf(situation({ part: 'moment', job: making('detect', 'Finding everyone and the ball'), todo: ['camera', 'tracks'], bodiesQueued: true }))!;
    expect(a.now.map((d) => d.label)).toEqual(['Finding everyone and the ball', 'Checking the moment']);
    expect(a.next.map((n) => n.id)).toEqual(['camera', 'tracks', 'bodies']);
    expect(a.leaving).toMatch(/the rest starts when you come back/);
  });
  it('says when to wait on the open step, and only then', () => {
    const on = (s: Partial<Situation>) => activityOf(situation({ part: 'camera', ...s }))!.verdict.wait;
    expect(on({ step: 'players' })).toBe(false);
    expect(on({ step: 'teams' })).toBe(false);
    expect(on({ step: 'bodies' })).toBe(false);
    expect(on({ step: 'players', job: making('detect') })).toBe(true);
    expect(on({ step: 'pitch' })).toBe(false);
    expect(on({ step: 'pitch', pitch: 'around' })).toBe(true);
    expect(on({ step: 'teams', job: making('bodies') })).toBe(true);
  });
  it('does not say that something is about to start when it cannot', () => {
    // Nobody was found: following the play has nobody to follow.
    expect(activityOf(situation({ missing: 'people', todo: ['camera', 'tracks'] }))).toBeNull();
    const a = activityOf(situation({ missing: 'people', part: 'moment', todo: ['camera'] }))!;
    expect(a.next[0].when).toBe('Starts when everyone has been found');
    expect(a.verdict.wait).toBe(true);
  });
  it('says what did not work, also when nothing runs any more', () => {
    const a = activityOf(situation({ failed: [{ part: 'moment', message: 'Out of memory.' }] }))!;
    expect(a.failed).toEqual([{ id: 'moment', label: 'Checking the moment', message: 'Out of memory.' }]);
    expect(a.verdict.title).toBe('Nothing is running');
    expect(a.leaving).toBeNull();
  });
  it('says that it was stopped, what is left, and starts none of it', () => {
    const a = activityOf(situation({ held: true, todo: ['camera', 'tracks'] }))!;
    expect(a.held).toBe(true);
    expect(a.verdict.title).toBe('Stopped');
    expect(a.next.map((n) => [n.id, n.when])).toEqual([['camera', 'Not made yet'], ['tracks', 'Not made yet']]);
    expect(a.leaving).toBeNull();
    // Nothing is left to make, or a finished incident: there is nothing to continue.
    expect(activityOf(situation({ held: true }))).toBeNull();
    expect(activityOf(situation({ held: true, todo: ['camera'], byItself: false }))).toBeNull();
  });
  it('adds up what everything still takes, when all of it is known', () => {
    const at = (share: number) => activityOf(situation({ part: 'camera', run: { ...JUST_STARTED, share }, todo: ['tracks', 'places'] }))!;
    expect(allLeft(at(0), 0)).toBe(60 + 90 + 5);
    expect(allLeft(at(0.5), 0)).toBe(30 + 90 + 5);
    expect(allLeft(activityOf(situation({ part: 'camera', todo: ['tracks'], bodiesQueued: true }))!, 0)).toBeNull();
    // What waits for the user has no end that can be told.
    expect(allLeft(activityOf(situation({ part: 'camera', step: 'pitch', todo: ['tracks'] }))!, 0)).toBeNull();
  });
  it('says what waits for the user to go on', () => {
    const [moment, camera] = activityOf(situation({ step: 'pitch', pitch: 'fitting', todo: ['moment', 'camera'] }))!.next;
    expect(moment.when).toBeNull();
    expect(activityOf(situation({ step: 'pitch', pitch: 'fitting' }))!.leaving).toMatch(/only saved when you go on/);
    expect(camera.when).toBe('Starts when you go on to Players');
  });
});

describe('referees taken for players', () => {
  const box = (x: number) => ({ x_min: x, y_min: 0, x_max: x + 40, y_max: 100 });
  const frame = (over: object = {}) => ({ created_at: 'd', result: { detections: [{ id: 'det_006', class_name: 'player', source: 'automatic', box: box(100), ...over }] } }) as unknown as DetectionRecord;
  const tracks = (votes: Record<string, number>, observations = 150, x = 104) => ({
    incident_frame_index: 312,
    result: { observations: [{ track_id: 4, frame_index: 312, detection: { box: box(x) } }, { track_id: 9, frame_index: 311, detection: { box: box(100) } }], tracks: [{ track_id: 4, class_votes: votes, observations }] },
  }) as unknown as PlayerTrackRecord;
  const kit = (a: number, b: number) => [{ key: 'det_006', distances: [a, b] as const }];

  it('are found when the seconds around say so', () => {
    expect(refereesIn(frame(), tracks({ referee: 66, player: 56 }), [])).toEqual(['det_006']);
    expect(refereesIn(frame(), tracks({ player: 66, referee: 12 }), kit(0.6, 0.6))).toEqual([]);
  });
  it('need no majority in a shirt of neither team', () => {
    const close = tracks({ player: 69.5, referee: 59.4, other_person: 4.7, goalkeeper: 1.1 });
    expect(refereesIn(frame(), close, kit(0.421, 0.458))).toEqual(['det_006']);
    expect(refereesIn(frame(), close, kit(0.2, 0.6))).toEqual([]);
    expect(refereesIn(frame(), close, [])).toEqual([]);
  });
  it('are never anyone the user has set, or someone hardly followed', () => {
    const sure = { referee: 90, player: 10 };
    expect(refereesIn(frame({ source: 'corrected' }), tracks(sure), [])).toEqual([]);
    expect(refereesIn(frame({ class_name: 'goalkeeper' }), tracks(sure), [])).toEqual([]);
    expect(refereesIn(frame(), tracks(sure, 10), [])).toEqual([]);
    // Someone else's track passes near by.
    expect(refereesIn(frame(), tracks(sure, 150, 130), [])).toEqual([]);
    expect(refereesIn(frame(), null, [])).toEqual([]);
  });
});
