import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { formatDuration, visibleTouches, type PassScanStatus, type TouchRecord } from './pass-scan-api';
import { PassScanPanel } from './PassScanPanel';
import { TouchOverlay } from './TouchOverlay';
import { TouchStrip } from './TouchStrip';
import type { PassScans } from './use-pass-scans';
import type { Timeline } from '../video/timeline';

const touch = (frame: number, change: Partial<TouchRecord> = {}): TouchRecord => ({
  id: `t${frame}`,
  frame_index: frame,
  pts: frame * 40,
  time_s: frame / 25,
  contact_time: frame + 0.2,
  frame_source: 'trajectory',
  trajectory_frame_index: frame,
  point: [100, 200],
  confidence: 0.8,
  shown: true,
  kind: 'pass',
  onset: false,
  part: 'right_foot',
  toucher_box: [80, 100, 120, 220],
  distance: 0.04,
  speed_in_ms: 1,
  speed_out_ms: 12,
  angle_deg: 40,
  gain: 300,
  ...change,
});

const TOUCHES = [touch(50), touch(10, { kind: 'touch', confidence: 0.6 }), touch(30, { shown: false, confidence: 0.1 })];

const timeline: Timeline = {
  pts: Array.from({ length: 100 }, (_, i) => i * 40),
  times: Array.from({ length: 100 }, (_, i) => i / 25),
  timeBase: { numerator: 1, denominator: 1000 },
  positionOf: new Map(),
};

const status: PassScanStatus = {
  scan: {
    id: 'scan_0123456789abcdef',
    state: 'done',
    created_at: '2026-12-02T12:00:00Z',
    first_frame_index: 0,
    last_frame_index: 99,
    first_time_s: 0,
    last_time_s: 3.96,
    whole_video: true,
    progress: { done_frames: 100, total_frames: 100, stage: null, stage_done: 0, stage_total: 0, remaining_s: null },
    touches: 3,
    shown: 2,
    error: null,
  },
  record: {
    id: 'scan_0123456789abcdef',
    video_id: 'vid_x',
    request: { players: true },
    first_frame_index: 0,
    last_frame_index: 99,
    chunk_frames: 750,
    done: [0],
    finished_at: '2026-12-02T12:01:00Z',
    warnings: [],
  },
  touches: TOUCHES,
  cuts: [],
};

const scans = (change: Partial<PassScans> = {}): PassScans => ({
  scans: [status.scan],
  selectedId: status.scan.id,
  status,
  error: null,
  busy: false,
  select: vi.fn(),
  start: vi.fn(async () => {}),
  stop: vi.fn(async () => {}),
  resume: vi.fn(async () => {}),
  remove: vi.fn(async () => {}),
  ...change,
});

describe('pass scan helpers', () => {
  it('lists touches in time order, hiding the less likely and filtering passes', () => {
    expect(visibleTouches(TOUCHES, { passesOnly: false, lowConfidence: false }).map((t) => t.id)).toEqual(['t10', 't50']);
    expect(visibleTouches(TOUCHES, { passesOnly: false, lowConfidence: true }).map((t) => t.id)).toEqual([
      't10',
      't30',
      't50',
    ]);
    expect(visibleTouches(TOUCHES, { passesOnly: true, lowConfidence: false }).map((t) => t.id)).toEqual(['t50']);
  });

  it('formats durations', () => {
    expect(formatDuration(45)).toBe('45 s');
    expect(formatDuration(600)).toBe('10 min');
    expect(formatDuration(4 * 3600 + 600)).toBe('4 h 10 min');
  });
});

describe('PassScanPanel', () => {
  it('lists every likely touch and chooses one', () => {
    const onChoose = vi.fn();
    render(<PassScanPanel scans={scans()} timeline={timeline} position={0} chosenId={null} onChoose={onChoose} />);
    const list = screen.getByRole('list', { name: 'Touches in time order' });
    expect(list.querySelectorAll('li')).toHaveLength(2);
    expect(screen.getByText(/Done: 3 touches found, 2 likely/)).toBeTruthy();
    fireEvent.click(screen.getByText(/Pass · right foot · 12 m\/s/));
    expect(onChoose).toHaveBeenCalledWith(TOUCHES[0]);
    fireEvent.click(screen.getByLabelText(/Show less likely \(1\)/));
    expect(list.querySelectorAll('li')).toHaveLength(3);
  });

  it('scans a stretch set from the frames', () => {
    const state = scans({ scans: [], selectedId: null, status: null });
    const { rerender } = render(
      <PassScanPanel scans={state} timeline={timeline} position={20} chosenId={null} onChoose={vi.fn()} />,
    );
    const scanButton = screen.getByRole('button', { name: 'Scan for passes' }) as HTMLButtonElement;
    expect(scanButton.disabled).toBe(true);
    fireEvent.click(screen.getByRole('button', { name: 'Start here' }));
    rerender(<PassScanPanel scans={state} timeline={timeline} position={80} chosenId={null} onChoose={vi.fn()} />);
    fireEvent.click(screen.getByRole('button', { name: 'End here' }));
    fireEvent.click(scanButton);
    expect(state.start).toHaveBeenCalledWith({ start_pts: 800, end_pts: 3200, players: true });
  });
});

describe('TouchStrip and TouchOverlay', () => {
  it('draws a tick per touch and picks one', () => {
    const onPick = vi.fn();
    render(<TouchStrip count={100} first={0} last={99} touches={TOUCHES} current={5} chosenId="t50" onPick={onPick} />);
    const ticks = screen.getAllByTestId('touch-tick');
    expect(ticks).toHaveLength(3);
    fireEvent.click(ticks[0]);
    expect(onPick).toHaveBeenCalledWith(TOUCHES[0]);
  });

  it('labels the suggested contact and its neighbours', () => {
    const { rerender } = render(<TouchOverlay width={1920} height={1080} touch={TOUCHES[0]} offset={0} />);
    expect(screen.getByText('Suggested contact · right foot')).toBeTruthy();
    rerender(<TouchOverlay width={1920} height={1080} touch={TOUCHES[0]} offset={-2} />);
    expect(screen.getByText('-2 from suggestion · right foot')).toBeTruthy();
  });

  it("names the spotter's action, and draws no ring where no ball was seen", () => {
    const alone = touch(70, {
      frame_source: 'spotter',
      trajectory_frame_index: null,
      point: null,
      action: 'HIGH PASS',
      spotter_score: 0.81,
    });
    render(<TouchOverlay width={1920} height={1080} touch={alone} offset={0} />);
    expect(screen.getByText('Suggested contact · High pass · right foot')).toBeTruthy();
    expect(screen.queryByTestId('touch-point')).toBeNull();
  });

  it('lists a touch by its action when the spotter named one', () => {
    const crossed = { ...status, touches: [touch(10, { action: 'CROSS' })] };
    render(
      <PassScanPanel
        scans={scans({ status: crossed })}
        timeline={timeline}
        position={0}
        chosenId={null}
        onChoose={vi.fn()}
      />,
    );
    expect(screen.getByText(/Cross · right foot/)).toBeTruthy();
  });
});
