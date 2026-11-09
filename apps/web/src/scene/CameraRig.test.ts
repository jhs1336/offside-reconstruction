import { describe, expect, it } from 'vitest';
import { cameraPresetFor } from './camera-presets';
import { DEFAULT_PITCH } from './pitch-dimensions';

const P = DEFAULT_PITCH;
const CX = P.length / 2;
const CZ = P.width / 2;

describe('cameraPresetFor', () => {
  it('default view looks at the centre of the pitch from behind one touchline', () => {
    const { position, target } = cameraPresetFor('default', P, 0);
    expect(target).toEqual([CX, 0, CZ]);
    expect(position[0]).toBeCloseTo(CX, 6);
    expect(position[1]).toBeGreaterThan(10);
    expect(position[2]).toBeGreaterThan(P.width);
  });

  it('top-down view is directly above the centre and high enough to frame the pitch', () => {
    const { position, target } = cameraPresetFor('top', P, 0);
    expect(position[0]).toBeCloseTo(CX, 6);
    expect(position[2]).toBeCloseTo(CZ, 2);
    expect(position[1]).toBeGreaterThan(P.length);
    expect(target).toEqual([CX, 0, CZ]);
  });

  it('sideline view looks across from one touchline at eye-height', () => {
    const { position, target } = cameraPresetFor('sideline', P, 0);
    expect(position[2]).toBeLessThan(0); // outside the far touchline
    expect(target[2]).toBeCloseTo(CZ, 2);
    expect(position[1]).toBeGreaterThan(5);
    expect(position[1]).toBeLessThan(40);
  });

  it('offside view sits on the plane, looking along the width of the pitch', () => {
    const x = 42;
    const { position, target } = cameraPresetFor('offside', P, x);
    expect(position[0]).toBeCloseTo(x, 6);
    expect(target[0]).toBeCloseTo(x, 6);
    expect(position[2]).toBeLessThan(0);
    expect(target[2]).toBeGreaterThan(P.width);
  });

  it('offside view clamps X to the pitch', () => {
    const left = cameraPresetFor('offside', P, -50);
    const right = cameraPresetFor('offside', P, P.length + 50);
    expect(left.position[0]).toBeCloseTo(0, 6);
    expect(right.position[0]).toBeCloseTo(P.length, 6);
  });
});
