// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { attempt, better, partsToDo, stageIn, type Pipeline, type Stage, type StageId, type StageState } from './plan';

const NEEDS: Partial<Record<StageId, readonly StageId[]>> = { places: ['camera', 'tracks'], bodies: ['people', 'pitch'] };
const IDS: readonly StageId[] = ['moment', 'pitch', 'people', 'teams', 'feet', 'camera', 'tracks', 'places', 'ball', 'landmarks', 'bodies'];
/** Everything done, but for what is given; `needs` as the backend works them out. */
function plan(states: Partial<Record<StageId, StageState>>, reasons: Partial<Record<StageId, string>> = {}): Pipeline {
  const state = (id: StageId) => states[id] ?? 'done';
  const usable = (id: StageId) => state(id) === 'done' || state(id) === 'improvable';
  return {
    incident_id: 'inc', suggested_moment: null,
    stages: IDS.map((id): Stage => ({ id, state: state(id), reason: reasons[id] ?? null, needs: (NEEDS[id] ?? []).filter((n) => !usable(n)), people: [], warnings: [], made_at: state(id) === 'missing' ? null : 't' })),
  };
}
const NONE: ReadonlySet<string> = new Set();

describe('what runs behind the user', () => {
  it('goes in the order each part helps the next', () => {
    expect(partsToDo(plan({ moment: 'missing', camera: 'missing', tracks: 'missing', places: 'missing', ball: 'missing' }), NONE, 'c')).toEqual(['moment', 'camera', 'tracks', 'places', 'ball']);
  });
  it('makes again only what the change touched', () => {
    // A corrected pitch: the camera and what is seen through it, not the players or the ball.
    expect(partsToDo(plan({ camera: 'outdated', places: 'outdated' }), NONE, 'c')).toEqual(['camera', 'places']);
    expect(partsToDo(plan({}), NONE, 'c')).toEqual([]);
    expect(partsToDo(null, NONE, 'c')).toEqual([]);
  });
  it('counts what waits for the part that is running', () => {
    const p = plan({ camera: 'missing', tracks: 'missing', places: 'missing', ball: 'missing' });
    const tried = new Set([attempt(stageIn(p, 'camera')!, 'c')]);
    expect(partsToDo(p, tried, 'c', 'camera')).toEqual(['tracks', 'places', 'ball']);
    // It has run and gave nothing: where everyone ran will not come either.
    expect(partsToDo(p, tried, 'c')).toEqual(['tracks', 'ball']);
  });
  it('goes on without a camera that cannot be followed', () => {
    expect(partsToDo(plan({ camera: 'failed', tracks: 'missing', places: 'missing', ball: 'missing' }), NONE, 'c')).toEqual(['tracks', 'ball']);
  });
  it('does not try the same thing twice, until the pitch changes', () => {
    const p = plan({ camera: 'missing', places: 'missing' });
    const tried = new Set([attempt(stageIn(p, 'camera')!, 'c')]);
    expect(partsToDo(p, tried, 'c')).toEqual([]);
    expect(partsToDo(p, tried, 'another')).toEqual(['camera', 'places']);
  });
});

describe('what would make a finished answer better', () => {
  it('starts with what the rest is made from', () => {
    expect(better(plan({ pitch: 'improvable', tracks: 'missing', bodies: 'improvable' }))?.id).toBe('pitch');
    expect(better(plan({ camera: 'missing', tracks: 'missing', places: 'missing', bodies: 'improvable' }))?.act).toBe('Follow the play');
    expect(better(plan({ ball: 'missing' }))?.act).toBe('Follow the ball');
    expect(better(plan({ camera: 'outdated', places: 'outdated' }, { camera: 'The pitch changed since.' }))?.text).toBe('The pitch changed since.');
    expect(better(plan({ bodies: 'improvable' }, { bodies: 'det_004 is in the air.' }))).toEqual({ id: 'bodies', text: 'det_004 is in the air.', act: 'Rebuild in 3D' });
  });
  it('is nothing when everything was used, or what is missing cannot be had', () => {
    expect(better(plan({}))).toBeNull();
    expect(better(plan({ camera: 'failed', places: 'missing' }))).toBeNull();
    expect(better(null)).toBeNull();
  });
});
