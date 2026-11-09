import { describe, expect, it } from 'vitest';
import {
  buildTimeline,
  clampPosition,
  contactWindow,
  formatClock,
  frameChoice,
  positionAtTime,
  sameFrame,
} from './timeline';

const MS = { numerator: 1, denominator: 1000 };
// Variable frame rate: 40 ms intervals, then 80 ms intervals.
const VFR = buildTimeline({ time_base: MS, pts: [0, 40, 80, 160, 240] });
const VIDEO = { id: 'v1', file_name: 'clip.mkv' };

describe('buildTimeline', () => {
  it('derives every time from PTS, not from position / frame rate', () => {
    expect(VFR.times).toEqual([0, 0.04, 0.08, 0.16, 0.24]);
    expect(VFR.positionOf.get(160)).toBe(3);
  });

  it('keeps a nonzero start', () => {
    const t = buildTimeline({ time_base: MS, pts: [2000, 2040] });
    expect(t.times).toEqual([2, 2.04]);
  });

  it('rejects a video with no frames', () => {
    expect(() => buildTimeline({ time_base: MS, pts: [] })).toThrow();
  });
});

describe('positionAtTime', () => {
  it('returns the frame on screen: the last one at or before the time', () => {
    expect(positionAtTime(VFR.times, 0.1)).toBe(2);
    expect(positionAtTime(VFR.times, 0.16)).toBe(3);
    expect(positionAtTime(VFR.times, 0.2399)).toBe(3);
  });

  it('clamps times outside the video to the ends', () => {
    expect(positionAtTime(VFR.times, -1)).toBe(0);
    expect(positionAtTime(VFR.times, 99)).toBe(4);
    expect(positionAtTime([], 1)).toBe(0);
  });
});

describe('clampPosition and contactWindow', () => {
  it('clamps and rounds positions', () => {
    expect(clampPosition(-3, 5)).toBe(0);
    expect(clampPosition(9, 5)).toBe(4);
    expect(clampPosition(1.6, 5)).toBe(2);
    expect(clampPosition(3, 0)).toBe(0);
  });

  it('returns frames either side of the centre, clipped at the ends', () => {
    expect(contactWindow(2, 1, 5)).toEqual([1, 2, 3]);
    expect(contactWindow(0, 3, 5)).toEqual([0, 1, 2, 3]);
    expect(contactWindow(4, 2, 5)).toEqual([2, 3, 4]);
  });
});

describe('frameChoice', () => {
  it('records the exact PTS and time base of the chosen frame', () => {
    const choice = frameChoice(VFR, VIDEO, 3);
    expect(choice).toEqual({
      videoId: 'v1',
      fileName: 'clip.mkv',
      pts: 160,
      position: 3,
      timeS: 0.16,
      timeBase: MS,
    });
  });

  it('compares choices by video and PTS', () => {
    const a = frameChoice(VFR, VIDEO, 3);
    expect(sameFrame(a, frameChoice(VFR, VIDEO, 3))).toBe(true);
    expect(sameFrame(a, frameChoice(VFR, VIDEO, 2))).toBe(false);
    expect(sameFrame(a, frameChoice(VFR, { id: 'v2', file_name: 'b.mkv' }, 3))).toBe(false);
    expect(sameFrame(a, null)).toBe(false);
  });
});

describe('formatClock', () => {
  it('formats to the millisecond', () => {
    expect(formatClock(0.28)).toBe('00:00.280');
    expect(formatClock(83.5)).toBe('01:23.500');
    expect(formatClock(3723.456)).toBe('1:02:03.456');
    expect(formatClock(-1.25)).toBe('-00:01.250');
  });
});
