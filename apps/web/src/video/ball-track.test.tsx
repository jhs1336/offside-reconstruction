import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { ballByFrame, trailOf, type BallSource, type BallTrack, type BallTrackPoint, type BallTrackStatus } from './ball-track-api';
import { BallTrackOverlay } from './BallTrackOverlay';
import { BallTrackPanel } from './BallTrackPanel';

const point = (frame: number, source: BallSource, segment = 0): BallTrackPoint => ({
  frame_index: frame,
  pts: frame * 40,
  time_s: frame / 25,
  x: 100 + 10 * frame,
  y: 200,
  source,
  uncertainty_px: source === 'detected' ? 2 : 12,
  reliability: source === 'detected' ? 0.99 : 0.48,
  velocity: [10, 0],
  size: 12,
  detection:
    source === 'detected'
      ? { x: 100 + 10 * frame, y: 200, width: 12, height: 12, confidence: 0.8, frame_index: frame, pts: frame * 40, time_s: frame / 25 }
      : null,
  frames_since_detection: source === 'detected' ? 0 : 2,
  segment,
});

const RESULT: BallTrack = {
  schema_version: 1,
  created_at: '2026-12-02T12:00:00Z',
  detector: { name: 'ball-heatmap', weights: 'ball-heatmap.pt', trained_on: null, device: 'cpu', keep_threshold: 0.05, threshold: 0.41, settings: {} },
  tracker: {},
  first_frame_index: 10,
  last_frame_index: 14,
  fps: 25,
  points: [point(10, 'detected'), point(11, 'detected'), point(12, 'interpolated'), point(13, 'detected'), point(14, 'predicted')],
  segments: [{ segment: 0, first_frame_index: 10, last_frame_index: 14, detected: 3, flow: 0, interpolated: 1, predicted: 1 }],
  frames: [10, 11, 12, 13, 14].map((f) => ({
    frame_index: f,
    pts: f * 40,
    time_s: f / 25,
    image_size: [1280, 720] as const,
    detections: f === 12 ? [] : [{ x: 100 + 10 * f, y: 200, width: 12, height: 12, confidence: 0.8, frame_index: f, pts: f * 40, time_s: f / 25 }],
    elapsed_s: 0.1,
  })),
  warnings: [],
  elapsed_s: 1,
};

const STATUS: BallTrackStatus = {
  state: 'done',
  progress: null,
  error: null,
  record: {
    schema_version: 1,
    incident_id: 'inc_x',
    created_at: '2026-12-02T12:00:00Z',
    video_id: 'vid',
    request: { video_id: 'vid', before_s: 4, after_s: 4 },
    incident_frame_index: 12,
    cuts: null,
    people_masked: true,
    result: RESULT,
  },
};

describe('ball track helpers', () => {
  it('indexes points and candidates by frame, and gives the trail on the same segment', () => {
    const { points, candidates } = ballByFrame(RESULT);
    expect(points.get(12)?.source).toBe('interpolated');
    expect(candidates.get(12)?.detections).toHaveLength(0);
    expect(trailOf(points, 13, 2).map((p) => p.frame_index)).toEqual([11, 12, 13]);
    const split = new Map([...points].map(([f, p]) => [f, f >= 12 ? { ...p, segment: 1 } : p]));
    expect(trailOf(split, 13).map((p) => p.frame_index)).toEqual([12, 13]);
    expect(trailOf(points, 99)).toEqual([]);
  });
});

describe('BallTrackOverlay', () => {
  it('draws a detected ball solid, with no uncertainty circle', () => {
    render(<BallTrackOverlay point={point(11, 'detected')} trail={[point(10, 'detected'), point(11, 'detected')]} width={1280} height={720} />);
    const ball = screen.getByTestId('ball-point');
    expect(ball.getAttribute('data-source')).toBe('detected');
    expect(screen.queryByTestId('ball-uncertainty')).toBeNull();
    expect(ball.querySelector('circle')?.getAttribute('stroke-dasharray')).toBeNull();
    expect(ball.textContent).toContain('ball 0.80');
  });

  it('draws a predicted ball dashed, labelled, with its uncertainty, and the candidates when asked', () => {
    const candidates = [{ x: 500, y: 300, width: 10, height: 10, confidence: 0.3, frame_index: 14, pts: 560, time_s: 0.56 }];
    render(<BallTrackOverlay point={point(14, 'predicted')} trail={[]} candidates={candidates} width={1280} height={720} />);
    const ball = screen.getByTestId('ball-point');
    expect(ball.getAttribute('data-source')).toBe('predicted');
    expect(ball.textContent).toContain('predicted +2f');
    expect(screen.getByTestId('ball-uncertainty').getAttribute('r')).toBe('24');
    const ring = [...ball.querySelectorAll('circle')].at(-1);
    expect(ring?.getAttribute('stroke-dasharray')).not.toBeNull();
    expect(screen.getAllByTestId('ball-candidate')).toHaveLength(1);
  });
});

describe('BallTrackPanel', () => {
  const base = {
    status: STATUS,
    error: null,
    canTrack: true,
    onTrack: () => {},
    show: true,
    onShow: () => {},
    showCandidates: false,
    onShowCandidates: () => {},
  };

  it('counts the sources and describes a predicted ball as not seen', () => {
    render(<BallTrackPanel {...base} frameIndex={14} point={point(14, 'predicted')} candidates={1} />);
    expect(screen.getByText(/detected in 3 of 5 frames/)).toBeTruthy();
    expect(screen.getByLabelText("Where the ball's positions come from").textContent).toContain('predicted (not seen): 1 frame');
    const facts = screen.getByLabelText('The ball in this frame');
    expect(facts.textContent).toContain('2 frames since the last detection');
    expect(facts.textContent).toContain('± 12.0 px');
    expect(facts.textContent).not.toContain('Detection');
  });

  it('says when the tracker does not have the ball, and starts tracking', () => {
    const onTrack = vi.fn();
    render(<BallTrackPanel {...base} onTrack={onTrack} frameIndex={12} point={null} candidates={2} />);
    expect(screen.getByText(/does not have the ball in this frame \(2 candidates, none taken\)/)).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Track the ball again' }));
    expect(onTrack).toHaveBeenCalledOnce();
  });

  it('shows progress while running', () => {
    render(
      <BallTrackPanel {...base} status={{ state: 'running', progress: { done: 5, total: 20 }, error: null, record: null }} frameIndex={null} point={null} candidates={null} />,
    );
    expect(screen.getByRole('status').textContent).toContain('5 of 20 frames');
    expect(screen.queryByRole('button')).toBeNull();
  });
});
