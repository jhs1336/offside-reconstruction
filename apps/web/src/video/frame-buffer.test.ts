import { describe, expect, it } from 'vitest';
import {
  countBufferedAhead,
  pickPlaybackPosition,
  playbackMaxWidth,
  prefetchPositions,
} from './frame-buffer';

describe('playbackMaxWidth', () => {
  it('sends 1280 px and smaller video full size', () => {
    expect(playbackMaxWidth(1280)).toBeUndefined();
    expect(playbackMaxWidth(720)).toBeUndefined();
  });

  it('scales wider video down to 1280 px', () => {
    expect(playbackMaxWidth(1920)).toBe(1280);
  });
});

describe('prefetchPositions', () => {
  it('covers the current frame and the lookahead after it', () => {
    expect(prefetchPositions(5, 100, 3)).toEqual([5, 6, 7, 8]);
  });

  it('stops at the last frame', () => {
    expect(prefetchPositions(8, 10, 5)).toEqual([8, 9]);
  });
});

describe('pickPlaybackPosition', () => {
  it('picks the newest loaded frame at or before the clock', () => {
    expect(pickPlaybackPosition(6, [2, 4, 7, 9], null)).toBe(4);
    expect(pickPlaybackPosition(7, [2, 4, 7, 9], null)).toBe(7);
  });

  it('never goes back past the frame already shown', () => {
    expect(pickPlaybackPosition(6, [2, 4], 5)).toBeNull();
    expect(pickPlaybackPosition(6, [2, 5], 5)).toBe(5);
  });

  it('returns null when nothing qualifies', () => {
    expect(pickPlaybackPosition(3, [], null)).toBeNull();
    expect(pickPlaybackPosition(3, [4, 5], null)).toBeNull();
  });
});

describe('countBufferedAhead', () => {
  it('counts an unbroken run from the current position', () => {
    const loaded = new Set([3, 4, 5, 7]);
    expect(countBufferedAhead(3, 10, (p) => loaded.has(p))).toBe(3);
    expect(countBufferedAhead(6, 10, (p) => loaded.has(p))).toBe(0);
  });

  it('stops at the end of the video', () => {
    expect(countBufferedAhead(8, 10, () => true)).toBe(2);
  });
});
