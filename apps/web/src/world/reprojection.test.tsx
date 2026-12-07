import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, within } from '@testing-library/react';
import type { PersonReprojection, PointReprojection, SceneReprojection } from './world-api';
import { flagged, lineStyle, shiftWords, verdictCounts } from './reprojection';
import { ReprojectionOverlay } from './ReprojectionOverlay';
import { ReprojectionPanel } from './ReprojectionPanel';

const point = (name: string, status: PointReprojection['status'], error = 2): PointReprojection => ({
  name,
  group: name.includes('knee') ? 'knees' : 'head',
  predicted_px: [100 + error, 50],
  observed_px: status === 'unobserved' ? null : [100, 50],
  observed_confidence: status === 'weak' ? 0.3 : 0.9,
  error_px: status === 'unobserved' ? null : error,
  error_fraction: status === 'unobserved' ? null : error / 100,
  status,
  level: 'high',
});

const person = (key: string, verdict: PersonReprojection['verdict'], median: number): PersonReprojection => ({
  key,
  source: 'body',
  size_px: 100,
  points: [point('nose', 'agrees'), point('left_knee', median > 10 ? 'far' : 'off', median), point('head_top', 'weak'), point('right_ear', 'unobserved')],
  groups: [
    { group: 'head', count: 1, median_px: 2, median_fraction: 0.02, worst: 'nose', status: 'agrees' },
    { group: 'knees', count: 1, median_px: median, median_fraction: median / 100, worst: 'left_knee', status: median > 10 ? 'far' : 'off' },
  ],
  count: 2,
  median_px: median,
  median_fraction: median / 100,
  far_share: median > 10 ? 0.5 : 0,
  worst: 'left_knee',
  fit: { offset_px: [12, -3], offset_fraction: 0.12, scale: 1.02, residual_px: 1.1, residual_fraction: 0.011 },
  box: { source: 'mesh', predicted: [90, 20, 130, 130], observed: [92, 22, 128, 128], top_px: 2, bottom_px: 2, left_px: 2, right_px: 2, height_ratio: 1.04 },
  silhouette_iou: 0.71,
  fit_median_px: 1.2,
  fit_silhouette_iou: 0.72,
  scene_shift_m: 0.4,
  labels: null,
  swapped_median_px: null,
  verdict,
  reasons: [`Joints ${median} px from the 2D landmarks.`],
});

const scene: SceneReprojection = {
  landmark_model: 'rtmpose-l-halpe26',
  landmark_source: 'pose_landmarks',
  thresholds: { agree_fraction: 0.05, far_fraction: 0.1, min_confidence: 0.5, ball_log_ratio: 0.2 },
  people: [person('det_000', 'consistent', 2), person('det_001', 'inconsistent', 15), person('det_002', 'check', 7)],
  ball: {
    predicted_px: [400, 300],
    observed_px: [400, 300],
    error_px: 0,
    predicted_diameter_px: 12,
    observed_diameter_px: 14,
    size_ratio: 0.86,
    path_rms_px: 2.7,
    verdict: 'consistent',
    reasons: ['At its 3D position a 0.22 m ball is 12.0 px across.'],
  },
  verdicts: { consistent: 1, check: 1, inconsistent: 1, unchecked: 0 },
  notes: ['The bodies were fitted to these 2D landmarks.'],
};

describe('reprojection helpers', () => {
  it('counts verdicts worst first and flags the people to look at', () => {
    expect(verdictCounts(scene)).toBe('1 inconsistent, 1 check, 1 consistent');
    expect(flagged(scene).map((p) => p.key)).toEqual(['det_001', 'det_002']);
  });

  it('styles lines by status, not by colour alone', () => {
    expect(lineStyle('agrees', 1).dash).toBeUndefined();
    expect(lineStyle('off', 1).dash).toBeDefined();
    expect(lineStyle('far', 1).width).toBeGreaterThan(lineStyle('agrees', 1).width);
  });

  it('says a shift in words', () => {
    expect(shiftWords([12, -3])).toBe('12 px right, 3 px up');
    expect(shiftWords([0.1, 0.2])).toBe('none');
  });
});

describe('ReprojectionOverlay', () => {
  it('draws each compared or weak point with its line, and the ball', () => {
    const { container } = render(
      <ReprojectionOverlay reprojection={scene} width={1280} height={720} selectedKey="det_001" interactive />,
    );
    const people = screen.getAllByTestId('reprojection-person');
    expect(people).toHaveLength(3);
    // The selected person is drawn last (on top) with a verdict tag and both boxes.
    const picked = people[people.length - 1];
    expect(picked.getAttribute('data-verdict')).toBe('inconsistent');
    expect(picked.textContent).toContain('Inconsistent');
    expect(picked.querySelectorAll('rect').length).toBeGreaterThanOrEqual(2);
    // Three drawn points (the unobserved one has no line): three lines.
    expect(picked.querySelectorAll('line')).toHaveLength(3);
    expect(picked.querySelectorAll('[data-status="far"]')).toHaveLength(1);
    expect(container.querySelector('title')?.textContent).toMatch(/px, \d+% of the player's size/);
    expect(screen.getByTestId('reprojection-ball').querySelectorAll('circle')).toHaveLength(2);
  });
});

describe('ReprojectionPanel', () => {
  it('summarises the scene and lists the people to look at', () => {
    const onSelect = vi.fn();
    render(<ReprojectionPanel reprojection={scene} selectedKey={null} onSelect={onSelect} showOverlay={false} onShowOverlay={() => {}} />);
    expect(screen.getByText(/3 people, 1 inconsistent, 1 check, 1 consistent/)).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'det_001' }));
    expect(onSelect).toHaveBeenCalledWith('det_001');
  });

  it("shows a selected person's regions, split and reasons", () => {
    render(<ReprojectionPanel reprojection={scene} selectedKey="det_001" onSelect={() => {}} showOverlay onShowOverlay={() => {}} />);
    const details = screen.getByLabelText('Reprojection of det_001');
    expect(within(details).getByText(/12 px right, 3 px up/)).toBeTruthy();
    expect(within(details).getByText(/moved 0.40 m by the scene/)).toBeTruthy();
    const rows = within(details).getAllByRole('row');
    expect(rows.map((r) => r.textContent)).toEqual(expect.arrayContaining([expect.stringContaining('Knees')]));
    expect(within(details).getByText('Joints 15 px from the 2D landmarks.')).toBeTruthy();
  });

  it('shows the ball when it is selected, and says when there is no camera', () => {
    const { rerender } = render(
      <ReprojectionPanel reprojection={scene} selectedKey="ball" onSelect={() => {}} showOverlay={false} onShowOverlay={() => {}} />,
    );
    expect(screen.getByLabelText('Reprojection of the ball').textContent).toContain('×0.86');
    rerender(<ReprojectionPanel reprojection={null} selectedKey={null} onSelect={() => {}} showOverlay={false} onShowOverlay={() => {}} />);
    expect(screen.getByText(/Needs a calibration with a full camera/)).toBeTruthy();
  });
});
