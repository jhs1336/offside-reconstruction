import { describe, expect, it } from 'vitest';
import { draftFrom, draftToInput, roundPixel, viewportToSource } from './annotations';
import { IDENTITY } from './zoom';

// A 640x360 viewport showing a 1280x720 video.
const VW = 640;
const VH = 360;
const SW = 1280;
const SH = 720;

describe('viewportToSource', () => {
  it('scales viewport pixels to source pixels when not zoomed', () => {
    expect(viewportToSource(320, 180, IDENTITY, VW, VH, SW, SH)).toEqual({ x: 640, y: 360 });
    expect(viewportToSource(0, 0, IDENTITY, VW, VH, SW, SH)).toEqual({ x: 0, y: 0 });
  });

  it('undoes zoom and pan', () => {
    // Zoomed 2x on the viewport centre: the top-left of the viewport shows
    // the image point a quarter of the way in.
    const view = { scale: 2, x: -320, y: -180 };
    expect(viewportToSource(0, 0, view, VW, VH, SW, SH)).toEqual({ x: 320, y: 180 });
    expect(viewportToSource(320, 180, view, VW, VH, SW, SH)).toEqual({ x: 640, y: 360 });
  });

  it('returns null outside the image or for an empty viewport', () => {
    expect(viewportToSource(-1, 10, IDENTITY, VW, VH, SW, SH)).toBeNull();
    expect(viewportToSource(10, 361, IDENTITY, VW, VH, SW, SH)).toBeNull();
    expect(viewportToSource(10, 10, IDENTITY, 0, VH, SW, SH)).toBeNull();
  });
});

describe('drafts', () => {
  it('sends trimmed labels and drops local keys', () => {
    const input = draftToInput({
      note: 'Pass',
      points: [{ key: 'point-1', label: '  ball ', x: 12.5, y: 7 }],
    });
    expect(input).toEqual({ note: 'Pass', points: [{ label: 'ball', x: 12.5, y: 7 }] });
  });

  it('builds a draft from stored annotations', () => {
    const draft = draftFrom({
      note: 'n',
      points: [{ id: 'pt_1', label: 'a', x: 1, y: 2, created_at: '2026-01-01T00:00:00Z', source: 'manual' }],
      updated_at: '2026-01-01T00:00:00Z',
      coordinate_frame: 'source_pixels_top_left',
    });
    expect(draft).toEqual({ note: 'n', points: [{ key: 'pt_1', label: 'a', x: 1, y: 2 }] });
  });

  it('rounds clicks to a tenth of a pixel', () => {
    expect(roundPixel(10.04)).toBe(10);
    expect(roundPixel(10.06)).toBe(10.1);
  });
});
