import { describe, expect, it } from 'vitest';
import type { PassScanStatus, TouchRecord } from '../../passes/pass-scan-api';
import { merge, sureOf } from './use-found';

const touch = (frame: number, more: Partial<TouchRecord> = {}): TouchRecord => ({
  id: `t${frame}`, frame_index: frame, pts: frame, time_s: frame / 25, contact_time: frame, frame_source: 'refined', trajectory_frame_index: frame, point: [600, 400], confidence: 0.9, shown: true,
  kind: 'pass', onset: false, part: 'right_foot', toucher_box: null, distance: 0.05, speed_in_ms: 1, speed_out_ms: 14, angle_deg: 40, gain: 9, ...more,
});

describe('what several searches found', () => {
  const status = (id: string, touches: readonly TouchRecord[], shown: readonly string[] | null) => ({
    scan: { id }, touches, cuts: [], passes: shown === null ? null : touches.map((t) => ({ touch_id: t.id, shown: shown.includes(t.id) })),
  }) as unknown as PassScanStatus;
  it('is in time order, once each, as the newest found it', () => {
    const all = merge([status('new', [touch(100), touch(130)], ['t130']), status('old', [touch(50), touch(102), touch(200)], null)]);
    expect(all.map((f) => [f.scanId, f.touch.frame_index, f.likely])).toEqual([['old', 50, true], ['new', 100, false], ['new', 130, true], ['old', 200, true]]);
  });
  it('is likely a pass where the search says so, whoever got the ball', () => {
    const throwIn = touch(100, { action: 'THROW IN', confidence: 0.8, likely_pass: true, pass_confidence: 0.8 });
    const dribble = touch(140, { kind: 'touch', confidence: 0.9, likely_pass: false, pass_confidence: 0 });
    const all = merge([status('one', [throwIn, dribble], null)]);
    expect(all.map((f) => [f.likely, sureOf(f)])).toEqual([[true, 0.8], [false, 0.9]]);
  });
  it('keeps two quick touches of one search apart', () => {
    expect(merge([status('one', [touch(100), touch(103)], null)])).toHaveLength(2);
  });
});
