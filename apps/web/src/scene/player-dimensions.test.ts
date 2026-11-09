import { describe, expect, it } from 'vitest';
import { computePlayerDimensions } from './player-dimensions';

const HEIGHTS = [1.6, 1.8, 2.0];
const EPS = 1e-9;

describe('computePlayerDimensions', () => {
  it.each(HEIGHTS)('puts the top of the head exactly at height %f m', (h) => {
    const d = computePlayerDimensions(h);
    expect(d.headCentreY + d.headRadius).toBeCloseTo(h, 9);
  });

  it.each(HEIGHTS)('puts the feet on the ground at height %f m', (h) => {
    const d = computePlayerDimensions(h);
    expect(d.hipY - d.upperLegLength - d.lowerLegLength).toBeCloseTo(0, 9);
  });

  it.each(HEIGHTS)('sizes the torso capsule to span exactly bottom-to-top (%f m)', (h) => {
    const d = computePlayerDimensions(h);
    // THREE.CapsuleGeometry total height = length + 2 * radius.
    expect(d.torsoCapsuleLength).toBeGreaterThan(0);
    expect(d.torsoCapsuleLength + 2 * d.torsoRadius).toBeCloseTo(
      d.torsoTopY - d.torsoBottomY,
      9,
    );
    expect(d.torsoBottomY).toBeLessThan(d.hipY);
    expect(d.torsoTopY).toBeLessThan(d.headCentreY - d.headRadius);
  });

  it.each(HEIGHTS)('keeps the arms outside the torso (%f m)', (h) => {
    const d = computePlayerDimensions(h);
    // The torso's widest half-width in X is its radius. Shoulder/elbow X
    // rotations (forward/back swings) leave a limb's X offset unchanged and
    // outward Z rotations only increase it, so this gap holds in every pose
    // that does not swing an arm inward across the body.
    const armInnerEdge = d.shoulderHalfSpan - d.armRadius;
    expect(armInnerEdge - d.torsoRadius).toBeGreaterThan(EPS);
    expect(d.shoulderY).toBeLessThan(d.torsoTopY);
    expect(d.shoulderY).toBeGreaterThan(d.hipY);
  });

  it('gives hands that hang to mid-thigh, as on a real body', () => {
    const d = computePlayerDimensions(1.8);
    const handY = d.shoulderY - d.upperArmLength - d.lowerArmLength;
    expect(handY).toBeGreaterThan(0.25 * d.height);
    expect(handY).toBeLessThan(d.hipY);
  });

  it('scales every length linearly with height', () => {
    const a = computePlayerDimensions(1.8);
    const b = computePlayerDimensions(3.6);
    for (const key of Object.keys(a) as Array<keyof typeof a>) {
      if (key === 'torsoDepthScale') {
        expect(b[key]).toBe(a[key]);
      } else {
        expect(b[key]).toBeCloseTo(a[key] * 2, 9);
      }
    }
  });
});
