// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { DEFAULT_PITCH } from '../scene/pitch-dimensions';
import type { OffsideSelection, ScenePerson } from '../selection/selection-api';
import { clock, distance, duration, plusMinus, sideOf, signed, videoName } from './format';
import { detectionUnder } from './incident/correct';
import { furthest, openUpTo, stateOf, type Progress } from './incident/steps';
import { fovOn, poseOf, type Stage } from './incident/views';
import { badgeOf, byNumber, lookOf, numberOf, plainName, sidesOf, teamsOf } from './people';
import type { PitchTemplate } from '../calibration/calibration-api';
import { cornerName, cornersOf, footprint, framePath, groundMap, lineUnder, markingsOf, otherLines, targetAt, traceOf } from './pitch';
import { parseRoute, routeHash } from './route';

describe('the address', () => {
  it('goes there and back', () => {
    for (const hash of ['#/', '#/new', '#/new?video=C%3A%5Cclips%5Ca+b.mkv&at=757', '#/incident/inc_1', '#/incident/inc_1/teams']) {
      expect(routeHash(parseRoute(hash))).toBe(hash);
    }
  });
  it('ignores what it does not know', () => {
    expect(parseRoute('')).toEqual({ screen: 'library' });
    expect(parseRoute('#/incident/inc_1/nowhere')).toEqual({ screen: 'incident', id: 'inc_1', step: null });
    expect(parseRoute('#/new?at=-3')).toEqual({ screen: 'new', video: null, at: null });
  });
});

describe('numbers in words', () => {
  it('writes times', () => {
    expect(clock(30.28)).toBe('0:30.28');
    expect(clock(59.999)).toBe('1:00.00');
    expect(clock(3723.4)).toBe('1:02:03.40');
    expect(clock(65.9, 0)).toBe('1:06');
  });
  it('writes margins, and never makes an uncertainty smaller', () => {
    expect(signed(1.124)).toBe('+112 cm');
    expect(signed(-0.004)).toBe('0 cm');
    expect(signed(-5.81)).toBe('−5.8 m');
    expect(distance(-0.53)).toBe('53 cm');
    expect(plusMinus(0.4601)).toBe('±47 cm');
    expect(plusMinus(3.21)).toBe('±3.3 m');
    expect(sideOf(0.001)).toBe('level with the line');
  });
  it('writes durations and file names', () => {
    expect(duration(3)).toBe('5 seconds');
    expect(duration(75)).toBe('1 minute');
    expect(videoName('leicester_60s.mkv')).toBe('leicester_60s');
  });
});

const made = (p: Partial<Progress>): Progress => ({ calibrated: false, detected: false, attack: false, bodies: false, skippedBodies: false, ...p });
describe('the steps', () => {
  it('open only as far as their results allow', () => {
    expect(furthest(made({}))).toBe(1);
    expect(furthest(made({ calibrated: true }))).toBe(2);
    expect(furthest(made({ calibrated: true, detected: true }))).toBe(3);
    expect(furthest(made({ calibrated: true, detected: true, attack: true }))).toBe(4);
    expect(furthest(made({ calibrated: true, detected: true, attack: true, bodies: true }))).toBe(5);
    expect(furthest(made({ calibrated: true, detected: true, attack: true, skippedBodies: true }))).toBe(5);
  });
  it('count what was made before this app, and wait for the user to confirm the rest', () => {
    const all = made({ calibrated: true, detected: true, attack: true });
    expect(openUpTo(all, 1)).toBe(2);
    expect(openUpTo(all, 4)).toBe(4);
    expect(openUpTo({ ...all, bodies: true }, 1)).toBe(5);
    // Confirmed once, but its result is gone.
    expect(openUpTo(made({ calibrated: true }), 5)).toBe(2);
  });
  it('are out of date from the first one that is', () => {
    expect([0, 3, 4, 5].map((i) => stateOf(i, 5, 4))).toEqual(['done', 'done', 'stale', 'stale']);
    expect([0, 2, 3].map((i) => stateOf(i, 2, null))).toEqual(['done', 'open', 'locked']);
  });
});

const person = (key: string, more: Partial<ScenePerson> = {}): ScenePerson => ({
  key, origin: 'detection', class_name: 'player', score: 0.9, box: null, team: 0, team_source: 'automatic', automatic_team: 0,
  team_uncertain: false, image: [0, 0], pitch_m: [20, 30], method: 'feet', placement_source: 'automatic', automatic_pitch_m: null, uncertainty_m: null, ...more,
});
describe('people', () => {
  it('keep the number their key gives them', () => {
    expect(numberOf('det_010')).toBe(11);
    expect(numberOf('man_000')).toBeGreaterThan(50);
    expect(badgeOf(person('det_004'))).toBe('5');
    expect(badgeOf(person('det_004', { class_name: 'goalkeeper' }))).toBe('GK');
    expect(plainName(person('det_004', { class_name: 'referee' }))).toBe('Referee');
    const order = [person('det_009', { class_name: 'goalkeeper' }), person('det_010'), person('det_002')].sort(byNumber).map((p) => p.key);
    expect(order).toEqual(['det_002', 'det_010', 'det_009']);
  });
  it('get colours that read on grass, as three.js can read them', () => {
    // Kits as they were measured in this project's clips.
    expect(lookOf('#253270')?.name).toBe('Blue');
    expect(lookOf('#525236')?.name).toBe('Yellow');
    expect(lookOf('#ce3b2e')?.name).toBe('Red');
    expect(lookOf('#e2dcea')?.name).toBe('White');
    expect(lookOf(null)).toBeNull();
    for (const kit of ['#253270', '#525236', '#ce3b2e', '#e2dcea', '#505255']) expect(lookOf(kit)?.fill).toMatch(/^#[0-9a-f]{6}$/);
  });
  it('tell two teams apart even when their kits look alike', () => {
    const kit = (team: 0 | 1, colour: string) => ({ team, label: '', colour, members: 5, fitted: 5 });
    const same = teamsOf([kit(0, '#253270'), kit(1, '#2a3667')]);
    expect(same.nameOf(0)).toBe('Team A');
    expect(same.looks[0].fill).not.toBe(same.looks[1].fill);
    expect(teamsOf([kit(0, '#253270'), kit(1, '#525236')], { team1: 'Arsenal' }).nameOf(1)).toBe('Arsenal');
  });
  it('stand on the side they play for, the goalkeeper by the goal attacked', () => {
    const selection = {
      people: [person('det_000'), person('det_001', { team: 1 }), person('det_002', { class_name: 'goalkeeper', team: null, pitch_m: [2, 34] }), person('det_003', { class_name: 'referee', team: null })],
      attack: { team: 1, direction: 'left' }, dimensions: { length: 105, width: 68 },
    } as unknown as OffsideSelection;
    const keys = (s: ReturnType<typeof sidesOf>) => [s.attacking, s.defending, s.others].map((x) => x.map((p) => p.key));
    expect(keys(sidesOf(selection, new Set()))).toEqual([['det_001'], ['det_000', 'det_002'], ['det_003']]);
    // The calculation has the last word on who defends.
    expect(keys(sidesOf({ ...selection, attack: { ...selection.attack, team: null } }, new Set(['det_002'])))[1]).toEqual(['det_002']);
  });
});

describe('the pitch in the frame', () => {
  // Looking straight down: ten pixels a metre, x to the right, z down.
  const map = groundMap([[10, 0, 0], [0, 10, 0], [0, 0, 1]], [[0.1, 0, 0], [0, 0.1, 0], [0, 0, 1]], 0, 600, 680);
  const markings = markingsOf(DEFAULT_PITCH);
  it('names every marking once, by where the camera is', () => {
    expect(new Set(markings.map((m) => m.id)).size).toBe(markings.length);
    expect(markings.find((m) => m.id === 'touchline_top')?.name).toBe('Far touchline');
    expect(markingsOf(DEFAULT_PITCH, -1).find((m) => m.id === 'touchline_top')?.name).toBe('Near touchline');
  });
  it('knows which painted line was drawn over', () => {
    // The left penalty area's front is at x = 16.5, from z = 13.84 to 54.16.
    expect(lineUnder(map, markings, [167, 200], [163, 420])).toBe('penalty_area_left_front');
    expect(lineUnder(map, markings, [60, 138], [120, 141])).toBe('penalty_area_left_top');
    // Across every line, near none of them in direction.
    expect(lineUnder(map, markings, [250, 250], [350, 350])).toBeNull();
  });
  it('draws paths and the part it sees', () => {
    expect(framePath(map, [[0, 0], [10, 0]])).toMatch(/^M0\.0 0\.0L/);
    const seen = footprint(map, DEFAULT_PITCH);
    expect(Math.max(...seen.map((p) => p[0]))).toBeCloseTo(60, 0);
    expect(Math.max(...seen.map((p) => p[1]))).toBeCloseTo(68, 0);
  });
});

describe('the 3D views', () => {
  const stage: Stage = { camera: null, side: 1, upfield: 1, focus: [8.5, 41], lineX: 9.6, decider: null, people: [[8.5, 41], [12, 36]] };
  it('stand upfield of the line and on the camera’s side, for either goal and either side', () => {
    const left = poseOf('behind', stage);
    expect(left.position[0]).toBeGreaterThan(stage.lineX);
    expect(left.position[2]).toBeGreaterThan(41);
    const right = poseOf('behind', { ...stage, upfield: -1, side: -1, focus: [96.5, 41], lineX: 95.4 });
    expect(right.position[0]).toBeLessThan(95.4);
    expect(right.position[2]).toBeLessThan(41);
  });
  it('keep the width on a narrow canvas', () => {
    const pose = poseOf('line', stage);
    expect(fovOn(pose, { width: 1700, height: 1000 })).toBeCloseTo(pose.fov, 5);
    expect(fovOn(pose, { width: 500, height: 1000 })).toBeGreaterThan(pose.fov);
  });
  it('stay as they are when what the line stands at is in the picture, and stand further back when it is not', () => {
    const alone = poseOf('behind', stage);
    const near = poseOf('behind', { ...stage, decider: [9.6, 1.9, 38] });
    near.position.forEach((v, i) => expect(v).toBeCloseTo(alone.position[i], 9));
    near.target.forEach((v, i) => expect(v).toBeCloseTo(alone.target[i], 9));
    for (const view of ['behind', 'line'] as const) {
      const wide = poseOf(view, { ...stage, decider: [9.6, 0.6, 58] });
      expect(wide.position[2]).toBeGreaterThan(poseOf(view, stage).position[2] + 1);
      // Looking the same way along the pitch: whoever is looked at is still in front, and so is the ball.
      expect(wide.target[2]).toBeLessThan(41);
      expect(wide.position[2]).toBeGreaterThan(61);
    }
  });
});

it('finds someone faintly seen under a click, never someone already listed', () => {
  const at = (id: string, confidence: number, x: number) => ({ id, confidence, class_name: 'player', box: { x_min: x, y_min: 10, x_max: x + 20, y_max: 60 } }) as never;
  const all = [at('det_000', 0.9, 0), at('det_020', 0.2, 100), at('det_021', 0.3, 105)];
  expect(detectionUnder(all, new Set(['det_000']), [110, 58], 4)?.id).toBe('det_021');
  expect(detectionUnder(all, new Set(['det_000']), [10, 30], 4)).toBeNull();
});

describe('what can be marked on the pitch', () => {
  const landmark = (id: string, name: string, x: number, z: number, more = {}) => ({ id, name, group: 'g', x, z, lines: [], approximate: false, ...more });
  const template = {
    dimensions: { length: 105, width: 68 }, markings: [],
    landmarks: [
      landmark('corner_bottom_right', 'Bottom-right corner', 105, 68), landmark('halfway_top', 'Halfway line × top touchline', 52.5, 0),
      landmark('left_box', 'Left penalty area corner (bottom)', 16.5, 54.16), landmark('right_box', 'Right penalty area corner (top)', 88.5, 13.84),
      landmark('centre_circle_left', 'Centre circle left edge (approximate)', 43.35, 34, { approximate: true }),
    ],
    goal_landmarks: [{ id: 'left_crossbar_top', name: 'Left goal: crossbar × post, inside corner (top)', group: 'goal', x: 0, y: 2.44, z: 30.34 }],
    lines: [{ id: 'touchline_top', name: 'Top touchline', group: 'g', a: [0, 0], b: [105, 0], marking_id: '' }, { id: 'yard_50', name: '50-yard line', group: 'f', a: [52.5, 10], b: [52.5, 58], marking_id: '' }],
  } as unknown as PitchTemplate;
  it('is where it is painted on a pitch of another size', () => {
    const at = new Map(cornersOf(template, { length: 100, width: 60 }, 1).map((c) => [c.id, c.at.map((v) => Math.round(v * 100) / 100)]));
    expect(at.get('corner_bottom_right')).toEqual([100, 60]);
    expect(at.get('halfway_top')).toEqual([50, 0]);
    // As far from the goal line and from the middle as on any other.
    expect(at.get('left_box')).toEqual([16.5, 50.16]);
    expect(at.get('right_box')).toEqual([83.5, 9.84]);
    expect(at.has('centre_circle_left')).toBe(false);
    expect(otherLines(template, { length: 100, width: 60 }, markingsOf(DEFAULT_PITCH))).toEqual([{ id: 'yard_50', name: '50-yard line', points: [[50, 6], [50, 54]], straight: true }]);
  });
  it('is called near or far as the footage has it', () => {
    expect(cornerName('Left penalty area corner (top)', 1)).toBe('Left penalty area corner, far');
    expect(cornerName('Left penalty area corner (top)', -1)).toBe('Left penalty area corner, near');
    expect(cornerName('Halfway line × top touchline', 1)).toBe('Halfway line meets the far touchline');
    expect(cornerName('Bottom-right corner', 1)).toBe('Right corner of the pitch, near');
    expect(cornerName('Left goal: crossbar × post, inside corner (top)', 1)).toBe('Left goal, inside the top corner, far');
  });
  it('is found without being hit exactly, a corner before the lines that meet there', () => {
    const corners = [{ id: 'a', at: [10, 10] as const }, { id: 'b', at: [14, 10] as const }, { id: 'hidden', at: null }];
    const lines = [{ id: 'l', points: [[0, 10], [40, 10]] as const }, { id: 'broken', points: [[0, 30], null, [40, 30]] as const }];
    expect(targetAt([13, 11], 5, corners, lines)).toEqual({ kind: 'point', id: 'b' });
    expect(targetAt([30, 12], 5, corners, lines)).toEqual({ kind: 'line', id: 'l' });
    expect(targetAt([30, 20], 5, corners, lines)).toBeNull();
    // A line is not there where it is out of sight.
    expect(targetAt([20, 30], 5, corners, lines)).toBeNull();
  });
  it('is only what the frame shows', () => {
    const map = { width: 100, height: 100, toFrame: (x: number, z: number) => [x, z] as const };
    const seen = traceOf(map, [[50, 50], [150, 50]]);
    expect(seen[0]).toEqual([50, 50]);
    expect(seen.at(-1)).toBeNull();
  });
});
