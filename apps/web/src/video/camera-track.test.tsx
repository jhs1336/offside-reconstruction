import { afterEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import {
  motionText,
  overallProgress,
  stageText,
  trackedFrameAt,
  type CameraTrack,
  type CameraTrackStatus,
  type TrackedFrame,
} from './camera-track-api';
import { CameraTrackPanel } from './CameraTrackPanel';
import { ShotStrip } from './ShotStrip';
import { useCameraTrack } from './use-camera-track';

const frame = (index: number, source: TrackedFrame['source'] = 'tracked'): TrackedFrame => ({
  index,
  pts: index * 40,
  time_s: index / 25,
  source,
  focal_px: 3800 + index,
  fov_deg: [18.9, 10.7],
  rotation_world_to_camera: [
    [1, 0, 0],
    [0, -1, 0],
    [0, 0, -1],
  ],
  lens_k: 0.02,
  pan_deg: -30 + index * 0.1,
  tilt_deg: 11.5,
  roll_deg: 0,
  pan_rate_deg_s: 2.5,
  tilt_rate_deg_s: 0,
  zoom_rate_s: 0.01,
  motion: {
    tracked: true,
    inliers: 200,
    features: 300,
    shift_px: [-3, 0],
    scale: 1.0004,
    rotation_deg: 0.01,
    moving: true,
    kinds: ['pan', 'zoom_in'],
  },
  uncertainty: { focal_relative: 0.004, rotation_deg: [0.01, 0.01, 0.01], image_px: 1.8 },
});

const TRACK: CameraTrack = {
  status: 'ok',
  image_width: 1280,
  image_height: 720,
  frame_rate: 25,
  window: [90, 130],
  incident_frame: 110,
  shots: [
    { first_frame: 90, last_frame: 99, contains_incident: false, analysed: false },
    { first_frame: 100, last_frame: 130, contains_incident: true, analysed: true },
  ],
  boundaries: [{ kind: 'cut', last_frame: 99, first_frame: 100, histogram_distance: 0.6 }],
  shot: { first_frame: 100, last_frame: 130, contains_incident: true, analysed: true },
  dimensions: null,
  position_m: [47.8, 13.3, 97.3],
  position_sigma_m: [0.2, 0.1, 0.3],
  movement: {
    label: 'moving',
    moving_share: 0.9,
    pan_range_deg: 12.5,
    tilt_range_deg: 0.8,
    zoom_ratio: 1.08,
    fov_range_deg: [17.8, 19.2],
    max_pan_rate_deg_s: 9.4,
    max_zoom_rate_s: 0.06,
    kinds: { pan: 28, zoom_in: 3 },
  },
  keyframes: [
    { index: 110, pts: 4400, source: 'saved', status: 'used', reason: 'incident', confidence: 'saved', camera_rating: 'good', disagreement_px: 1.2, note: null },
    { index: 120, pts: 4800, source: 'automatic', status: 'rejected', reason: 'interval', confidence: 'medium', camera_rating: 'usable', disagreement_px: 44, note: null },
  ],
  frames: Array.from({ length: 31 }, (_, i) => frame(100 + i, i === 10 ? 'keyframe' : 'tracked')),
  repeated_frames: [],
  warnings: ['The broadcast cuts to another shot at frame 100.'],
  timings_ms: {},
};

const DONE: CameraTrackStatus = {
  state: 'done',
  progress: null,
  error: null,
  record: {
    schema_version: 1,
    incident_id: 'inc_x',
    created_at: '2026-11-24T12:00:00Z',
    video_id: 'vid',
    request: { video_id: 'vid', before_s: 4, after_s: 4, keyframe_interval_s: 1, use_saved: true },
    calibration_updated_at: null,
    track: TRACK,
  },
  stale: false,
};

afterEach(() => vi.restoreAllMocks());

describe('camera track helpers', () => {
  it('finds frames by PTS and describes motion and stages', () => {
    expect(trackedFrameAt(TRACK, 4400)?.index).toBe(110);
    expect(trackedFrameAt(TRACK, 1)).toBeNull();
    expect(motionText(frame(1).motion)).toBe('pan, zoom in');
    expect(motionText(null)).toBe('not followed from the frame before');
    expect(stageText('keyframes')).toBe('Calibrating keyframes');
    expect(overallProgress({ stage: 'queued', done: 0, total: 1 })).toBe(0);
    expect(overallProgress({ stage: 'keyframes', done: 12, total: 10 })).toBeCloseTo(0.9);
    expect(overallProgress({ stage: 'solve', done: 0, total: 0 })).toBeCloseTo(0.9);
  });
});

describe('CameraTrackPanel', () => {
  it('offers to track, then shows the shot and the frame on screen', () => {
    const onTrack = vi.fn();
    const none: CameraTrackStatus = { state: 'none', progress: null, error: null, record: null, stale: false };
    const props = { error: null, canTrack: true, onTrack, showPitch: true, onShowPitch: vi.fn(), frame: null };
    const { rerender } = render(<CameraTrackPanel status={none} {...props} />);
    fireEvent.click(screen.getByRole('button', { name: 'Track the camera' }));
    expect(onTrack).toHaveBeenCalled();

    rerender(
      <CameraTrackPanel
        status={{ ...none, state: 'running', progress: { stage: 'flow', done: 3, total: 10 } }}
        {...props}
      />,
    );
    expect(screen.getByRole('status')).toHaveTextContent('Following the picture');
    // graphics (5%) done, flow 3/10 of its 40%: 17% overall.
    expect(screen.getByRole('status')).toHaveTextContent('Overall: 17%');
    expect(screen.getByLabelText('Overall progress')).toHaveAttribute('value', '17');
    expect(screen.queryByRole('button')).toBeNull();

    rerender(<CameraTrackPanel status={DONE} {...props} frame={TRACK.frames[10]} />);
    expect(screen.getByText('frames 100–130 (31 tracked)')).toBeInTheDocument();
    expect(screen.getByText(/1 used, 1 left out of 2 calibrated/)).toBeInTheDocument();
    expect(screen.getByText('Keyframe: calibrated directly')).toBeInTheDocument();
    expect(screen.getByText(/cuts to another shot/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Track again' })).toBeEnabled();

    rerender(<CameraTrackPanel status={{ ...DONE, stale: true }} {...props} canTrack={false} />);
    expect(screen.getByRole('note')).toHaveTextContent('saved again');
    expect(screen.getByText('This frame is outside the tracked shot.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Track again' })).toBeDisabled();
  });
});

describe('ShotStrip', () => {
  it('draws the shots and picks a frame on click', () => {
    const onPick = vi.fn();
    const { container } = render(<ShotStrip track={TRACK} current={110} onPick={onPick} />);
    expect(container.querySelectorAll('.shot-strip__shot')).toHaveLength(2);
    expect(container.querySelectorAll('.shot-strip__shot--analysed')).toHaveLength(1);
    expect(container.querySelectorAll('.shot-strip__boundary--cut')).toHaveLength(1);
    expect(container.querySelectorAll('.shot-strip__keyframe--rejected')).toHaveLength(1);
    const svg = container.querySelector('svg')!;
    vi.spyOn(svg, 'getBoundingClientRect').mockReturnValue({ left: 0, width: 410, top: 0, height: 60 } as DOMRect);
    fireEvent.click(svg, { clientX: 205 });
    expect(onPick).toHaveBeenCalledWith(110);
  });
});

function Probe({ id }: { readonly id: string }) {
  const { status, start } = useCameraTrack(id);
  return (
    <div>
      <span data-testid="state">{status?.state ?? 'loading'}</span>
      <button type="button" onClick={() => void start({ video_id: 'vid' })}>
        start
      </button>
    </div>
  );
}

describe('useCameraTrack', () => {
  it('loads the status, starts a track and polls until it is done', async () => {
    const replies: CameraTrackStatus[] = [
      { state: 'none', progress: null, error: null, record: null, stale: false },
      { state: 'running', progress: { stage: 'queued', done: 0, total: 1 }, error: null, record: null, stale: false },
      DONE,
    ];
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => {
      const body = replies.length > 1 ? replies.shift()! : replies[0];
      return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } });
    });
    render(<Probe id="inc_x" />);
    await waitFor(() => expect(screen.getByTestId('state')).toHaveTextContent('none'));
    fireEvent.click(screen.getByRole('button', { name: 'start' }));
    await waitFor(() => expect(screen.getByTestId('state')).toHaveTextContent('done'), { timeout: 3000 });
    const posts = fetchMock.mock.calls.filter(([, init]) => init?.method === 'POST');
    expect(posts).toHaveLength(1);
    expect(JSON.parse(String(posts[0][1]?.body))).toEqual({ video_id: 'vid' });
  });
});
