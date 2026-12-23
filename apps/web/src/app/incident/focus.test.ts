import { PerspectiveCamera, Ray, Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { BALL_KEY } from '../../selection/selection';
import { farEnough, placeOn, subjectAt, thingsOf, whole, type Subject, type Thing } from './focus';
import type { P3 } from './views';

const somebody = (key: string, x: number, z: number): Thing => ({ key, middle: [x, 0.9, z], low: [x - 0.3, 0, z - 0.3], high: [x + 0.3, 1.8, z + 0.3] });
const ball: Thing = { key: BALL_KEY, middle: [22, 0.11, 30], low: [21.89, 0, 29.89], high: [22.11, 0.22, 30.11] };
const player = somebody('det_1', 20, 30);
const things = [player, somebody('det_2', 26, 34), ball];
/** Beside the pitch, 25 m from the player and 6 m up. */
const EYE: P3 = [20, 6, 55];
const SEEN = Math.tan((20 * Math.PI) / 360);
const SIGHT = { up: SEEN, side: SEEN * 1.7 };
const to = (p: P3, from: P3 = EYE) => new Ray(new Vector3(...from), new Vector3(...p).sub(new Vector3(...from)).normalize());
const at = (ray: Ray, hit: { key: string; point: P3 } | null = null, before: Subject | null = null, lineX: number | null = null) => subjectAt(ray, hit, things, before, SEEN, [21, 31], lineX);
const backTo = (target: P3, from: P3 = EYE) => new Vector3(...from).sub(new Vector3(...target)).normalize().toArray() as P3;
/** Where a point is in the picture, from -1 to 1 each way. */
function drawn(eye: P3, target: P3, p: P3) {
  const cam = new PerspectiveCamera(20, 1.7, 0.1, 500);
  cam.position.set(...eye);
  cam.lookAt(...target);
  cam.updateMatrixWorld();
  return new Vector3(...p).project(cam);
}

describe('what a double-click goes to', () => {
  it('is all of a player first, then the very spot of them', () => {
    const foot = { key: 'det_1', point: [20.1, 0.1, 30.2] as P3 };
    const first = at(to(foot.point), foot)!;
    expect(first).toMatchObject({ key: 'det_1', close: false, target: player.middle });
    const second = at(to(foot.point), foot, first)!;
    expect(second).toMatchObject({ key: 'det_1', close: true, target: foot.point });
    // And from there, all of somebody else again.
    expect(at(to([26, 1, 34]), { key: 'det_2', point: [26, 1, 34.3] }, second)).toMatchObject({ key: 'det_2', close: false });
  });
  it('is a player or the ball when it only just misses them', () => {
    expect(at(to([20.35, 1.2, 30]))).toMatchObject({ key: 'det_1', close: false });
    expect(at(to([22.2, 0.1, 30]))).toMatchObject({ key: BALL_KEY });
    expect(at(to([24, 0, 30]))).toMatchObject({ key: null, close: false });
  });
  it('is not somebody further away than the grass it points at', () => {
    // Steeply down, a long way in front of the player.
    const spot = at(to([20, 0, 33]))!;
    expect(spot.key).toBeNull();
    spot.target.forEach((v, i) => expect(v).toBeCloseTo([20, 0, 33][i], 9));
  });
  it('is the grass beside whoever is already looked at', () => {
    expect(at(to([20.35, 0, 30]), null, whole(player, null))).toMatchObject({ key: null });
  });
  it('is nothing in the sky or out in the dark', () => {
    expect(at(to([20, 9, 30]))).toBeNull();
    expect(at(to([20, 0, -60]))).toBeNull();
  });
  it('comes nearer to the grass each time, and never moves away from it', () => {
    let eye = EYE;
    let before = Infinity;
    for (let i = 0; i < 5; i += 1) {
      const spot = at(to([24, 0, 30], eye))!;
      expect(spot.half).toBeLessThanOrEqual(before);
      before = spot.half;
      eye = placeOn(spot, backTo(spot.target, eye), SIGHT, things);
    }
    expect(before).toBeCloseTo(2.2, 1);
  });
});

describe('where the camera goes', () => {
  const inPicture = (subject: Subject, points: readonly P3[]) => {
    const eye = placeOn(subject, backTo(subject.target), SIGHT, null);
    return points.map((p) => drawn(eye, subject.target, p)).every((p) => Math.abs(p.x) < 1 && Math.abs(p.y) < 1);
  };
  it('has all of them in the picture, and little else', () => {
    const subject = whole(player, null);
    expect(inPicture(subject, [player.low, player.high])).toBe(true);
    const eye = placeOn(subject, backTo(subject.target), SIGHT, null);
    const [head, feet] = [drawn(eye, subject.target, [20, 1.8, 30]), drawn(eye, subject.target, [20, 0, 30])];
    expect(head.y - feet.y).toBeGreaterThan(1);
    expect(Math.abs(head.y + feet.y)).toBeLessThan(0.1);
  });
  it('has the offside line in it too while that is near', () => {
    const near: P3 = [21.9, 0.9, 30];
    expect(inPicture(whole(player, 21.9), [near, player.low, player.high])).toBe(true);
    expect(whole(player, 30).points).toEqual(whole(player, null).points);
    const foot = { key: 'det_1', point: [20.1, 0.1, 30.2] as P3 };
    expect(inPicture(at(to(foot.point), foot, whole(player, null), 20.9)!, [foot.point, [20.9, 0.1, 30.2]])).toBe(true);
  });
  it('is as far as it takes from straight above too', () => {
    const subject = whole(player, null);
    const back = new Vector3(0, 120, 0.02).normalize().toArray() as P3;
    expect(farEnough(back, subject, SIGHT)).toBeGreaterThan(3);
    expect(farEnough(back, subject, SIGHT)).toBeLessThan(12);
  });
  it('keeps to the way it was seen, unless somebody is in the way there', () => {
    const subject = whole(player, null);
    const back = backTo(subject.target);
    const straight = placeOn(subject, back, SIGHT, null);
    expect(placeOn(subject, back, SIGHT, things)).toEqual(straight);
    const blocked = [...things, somebody('det_3', 20, 32)];
    const round = placeOn(subject, back, SIGHT, blocked);
    // To the side, by no more than it takes, and just as high.
    expect(Math.abs(round[0] - straight[0])).toBeGreaterThan(0.5);
    expect(Math.abs(round[0] - 20) / Math.hypot(round[0] - 20, round[2] - 30)).toBeLessThan(Math.sin((25 * Math.PI) / 180));
    expect(placeOn(subject, back, SIGHT, null)).toEqual(straight);
  });
});

describe('how large somebody is', () => {
  it('is their body where it is drawn, or a standing figure without one', () => {
    const figure = { key: 'a', position: [10, 0, 20], airborne: false, body: null, bodyOffset: [0, 0.5, 0], quality: null, rotation: [0, 0, 0], colour: '', role: null, roleColour: null, selected: false } as const;
    const body = { positions: new Float32Array([9, 0, 20, 11, 1, 22]) } as never;
    const [plain, drawnBody, theBall] = thingsOf([figure, { ...figure, key: 'b', body }], { position: [1, 2, 3], selected: false, raised: true, path: null, airborne: true });
    expect(plain.high[1]).toBeCloseTo(1.86);
    expect(drawnBody).toMatchObject({ low: [9, 0.5, 20], high: [11, 1.5, 22], middle: [10, 1, 21] });
    expect(theBall).toMatchObject({ key: BALL_KEY, middle: [1, 2, 3] });
  });
});
