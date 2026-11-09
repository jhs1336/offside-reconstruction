import { describe, expect, it } from 'vitest';
import { IDENTITY, MAX_SCALE, clampPan, panBy, zoomAt } from './zoom';

const W = 200;
const H = 100;

describe('zoomAt', () => {
  it('keeps the image point under the cursor in place', () => {
    const view = zoomAt(IDENTITY, 100, 50, 2, W, H);
    expect(view).toEqual({ scale: 2, x: -100, y: -50 });
    // Viewport point (100, 50) still shows image point (100, 50).
    expect((100 - view.x) / view.scale).toBe(100);
    expect((50 - view.y) / view.scale).toBe(50);
  });

  it('never zooms past the maximum', () => {
    expect(zoomAt(IDENTITY, 0, 0, 1000, W, H).scale).toBe(MAX_SCALE);
  });

  it('returns to the unzoomed, unpanned view when zoomed back out', () => {
    const zoomed = zoomAt(IDENTITY, 100, 50, 2, W, H);
    expect(zoomAt(zoomed, 100, 50, 0.5, W, H)).toEqual(IDENTITY);
  });

  it('does nothing when already at the minimum', () => {
    expect(zoomAt(IDENTITY, 10, 10, 0.5, W, H)).toBe(IDENTITY);
  });
});

describe('panBy and clampPan', () => {
  it('stops the image edge at the viewport edge', () => {
    const zoomed = { scale: 2, x: 0, y: 0 };
    expect(panBy(zoomed, 50, 50, W, H)).toEqual({ scale: 2, x: 0, y: 0 });
    expect(panBy(zoomed, -500, -500, W, H)).toEqual({ scale: 2, x: -200, y: -100 });
    expect(panBy(zoomed, -30, -20, W, H)).toEqual({ scale: 2, x: -30, y: -20 });
  });

  it('cannot pan an unzoomed image', () => {
    expect(clampPan({ scale: 1, x: 40, y: -40 }, W, H)).toEqual(IDENTITY);
  });
});
