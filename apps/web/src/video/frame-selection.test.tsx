import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { PassScanStatus, RefinedFrame, TouchRecord } from '../passes/pass-scan-api';
import { FrameSelector } from './FrameSelector';
import type { IncidentRecord } from './incidents-api';
import { describeIncidentMethod } from './selection-method';
import { SelectionModeSwitch } from './SelectionModeSwitch';

const VIDEO = 'vid_x';
const SCAN = 'scan_0123456789abcdef';
const FRAMES = 100;

const refined = (frame: number, probability: number): RefinedFrame => ({
  frame_index: frame,
  probability,
  ball: [100 + frame, 200],
  ball_source: 'detected',
  toucher_box: [80, 100, 120, 220],
  part: 'right_foot',
  part_point: [98 + frame, 205],
  distance: 0.05,
  break_probability: 0.1,
  spotter: 0.2,
});

const TOUCH: TouchRecord = {
  id: 't50',
  frame_index: 50,
  pts: 2000,
  time_s: 2,
  contact_time: 50.2,
  frame_source: 'refined',
  stage1_frame_index: 51,
  refinement: {
    first_frame_index: 48,
    last_frame_index: 52,
    frames: [refined(48, 0.02), refined(49, 0.18), refined(50, 0.7), refined(51, 0.08), refined(52, 0.02)],
    candidates: [50, 49, 51],
    contact_time: 49.8,
    weak_detections: 0,
    model: 'fitted',
  },
  trajectory_frame_index: 50,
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
};

const SCAN_STATUS: PassScanStatus = {
  scan: {
    id: SCAN,
    state: 'done',
    created_at: '2026-12-02T12:00:00Z',
    first_frame_index: 0,
    last_frame_index: FRAMES - 1,
    first_time_s: 0,
    last_time_s: 3.96,
    whole_video: true,
    progress: { done_frames: FRAMES, total_frames: FRAMES, stage: null, stage_done: 0, stage_total: 0, remaining_s: null },
    touches: 1,
    shown: 1,
    error: null,
  },
  record: {
    id: SCAN,
    video_id: VIDEO,
    request: { players: true },
    first_frame_index: 0,
    last_frame_index: FRAMES - 1,
    chunk_frames: 750,
    done: [0],
    finished_at: '2026-12-02T12:01:00Z',
    warnings: [],
  },
  touches: [TOUCH],
  cuts: [],
};

const DETAILS = {
  width: 1920,
  height: 1080,
  codec_name: 'h264',
  pixel_format: 'yuv420p',
  time_base: { numerator: 1, denominator: 1000 },
  frame_count: FRAMES,
  first_pts: 0,
  last_pts: (FRAMES - 1) * 40,
  first_time_s: 0,
  last_time_s: 3.96,
  presented_duration_s: 4,
  measured_frame_rate: 25,
  average_frame_rate: { numerator: 25, denominator: 1 },
  is_variable_frame_rate: false,
  has_audio: false,
  warnings: [],
};

function incident(pts: number, candidate: unknown): IncidentRecord {
  return {
    schema_version: 1,
    id: 'inc_1',
    created_at: '2026-12-03T10:00:00Z',
    selection_method: candidate ? 'automatic_candidate_confirmed' : 'manual_frame_selection',
    candidate: null,
    video: {} as IncidentRecord['video'],
    timing: { pts, frame_index: pts / 40, time_exact: `${pts}/1000` } as IncidentRecord['timing'],
    frame_image: { width: 1920, height: 1080, pixel_sha256: 'x' },
    annotations: { note: '', points: [], updated_at: '2026-12-03T10:00:00Z', coordinate_frame: 'source_pixels_top_left' },
  } as IncidentRecord;
}

let created: { pts: number; candidate?: unknown }[] = [];

function mockApi() {
  created = [];
  const reply = (body: unknown, code = 200) => ({ ok: code < 400, status: code, statusText: '', json: async () => body });
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: string, init?: RequestInit) => {
      const key = `${init?.method ?? 'GET'} ${String(input).split('?')[0]}`;
      switch (key) {
        case 'POST /api/videos':
          return reply({ id: VIDEO, status: 'ready', source_kind: 'local_path', file_name: 'clip.mkv', error: null, details: DETAILS });
        case `GET /api/videos/${VIDEO}/frames`:
          return reply({ time_base: DETAILS.time_base, pts: Array.from({ length: FRAMES }, (_, i) => i * 40) });
        case `GET /api/videos/${VIDEO}/pass-scans`:
          return reply({ scans: [SCAN_STATUS.scan] });
        case `GET /api/videos/${VIDEO}/pass-scans/${SCAN}`:
          return reply(SCAN_STATUS);
        case 'POST /api/incidents': {
          const body = JSON.parse(String(init?.body)) as { pts: number; candidate?: unknown };
          created.push(body);
          return reply(incident(body.pts, body.candidate));
        }
        default:
          return reply({ detail: `unexpected ${key}` }, 500);
      }
    }),
  );
}

class DecodingImage {
  src = '';
  decode() {
    return Promise.resolve();
  }
}

beforeEach(() => {
  vi.stubGlobal('Image', DecodingImage);
  mockApi();
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

async function loadVideo() {
  render(<FrameSelector />);
  fireEvent.change(screen.getByLabelText('Video file path'), { target: { value: 'C:\\data\\clip.mkv' } });
  fireEvent.click(screen.getByRole('button', { name: 'Load video' }));
  await screen.findByRole('radiogroup', { name: 'Analysis frame selection' });
}

const panel = (name: string) => screen.getByRole('region', { name });

describe('choosing the analysis frame', () => {
  it('starts in manual selection: pause on a frame, confirm it, and save it as a manual choice', async () => {
    await loadVideo();
    expect(screen.getByRole('radio', { name: /Manual selection/ })).toHaveAttribute('aria-checked', 'true');
    expect(screen.queryByRole('region', { name: 'Find passes' })).toBeNull();
    const select = within(panel('Manual selection')).getByRole('button', { name: 'Select this frame' });
    await waitFor(() => expect(select).toBeEnabled());
    fireEvent.click(select);
    fireEvent.click(screen.getByRole('button', { name: 'Confirm as analysis frame' }));
    expect(within(panel('Analysis frame')).getByText('Manual selection')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Save incident' }));
    await screen.findByText(/Stored as inc_1/);
    expect(created).toEqual([{ video_id: VIDEO, pts: 0, annotations: { note: '', points: [] } }]);
  });

  it('in automatic detection, opens a suggested pass at its recommended frame and saves the confirmed frame as its', async () => {
    await loadVideo();
    fireEvent.click(screen.getByRole('radio', { name: /Automatic detection/ }));
    expect(screen.queryByRole('region', { name: 'Manual selection' })).toBeNull();
    fireEvent.click(await screen.findByText(/Pass · right foot · 12 m\/s/));
    const review = panel('Suggested touch');
    expect(within(review).getByText('Suggested pass at 00:02.000')).toBeTruthy();
    await screen.findByText(/^Frame 51 of 100/);
    // The second-ranked frame, one before the recommended one.
    fireEvent.click(within(review).getAllByRole('button', { name: 'Use this frame' })[1]);
    await screen.findByText(/^Frame 50 of 100/);
    expect(
      within(panel('Analysis frame')).getByText(
        'Automatic detection: pass suggested at frame 51 (80% likely); -1 from the recommended frame, ranked 18%',
      ),
    ).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Save incident' }));
    await screen.findByText(/Stored as inc_1/);
    expect(created).toEqual([
      { video_id: VIDEO, pts: 49 * 40, annotations: { note: '', points: [] }, candidate: { scan_id: SCAN, touch_id: 't50' } },
    ]);
  });

  it('asks before switching discards a confirmed frame that is not saved', async () => {
    await loadVideo();
    const select = screen.getByRole('button', { name: 'Select this frame' });
    await waitFor(() => expect(select).toBeEnabled());
    fireEvent.click(select);
    fireEvent.click(screen.getByRole('button', { name: 'Confirm as analysis frame' }));
    fireEvent.click(screen.getByRole('radio', { name: /Automatic detection/ }));
    fireEvent.click(screen.getByRole('button', { name: 'Keep working' }));
    expect(screen.getByRole('radio', { name: /Manual selection/ })).toHaveAttribute('aria-checked', 'true');
    expect(within(panel('Analysis frame')).getByText('Manual selection')).toBeTruthy();
    fireEvent.click(screen.getByRole('radio', { name: /Automatic detection/ }));
    fireEvent.click(screen.getByRole('button', { name: 'Switch and discard' }));
    expect(screen.getByRole('radio', { name: /Automatic detection/ })).toHaveAttribute('aria-checked', 'true');
    expect(within(panel('Analysis frame')).queryByText('Manual selection')).toBeNull();
  });
});

describe('the mode switch and stored incidents', () => {
  it('switches at once when nothing would be lost', () => {
    const onChange = vi.fn();
    render(<SelectionModeSwitch mode="manual" onChange={onChange} unsaved={false} />);
    fireEvent.click(screen.getByRole('radio', { name: /Automatic detection/ }));
    expect(onChange).toHaveBeenCalledWith('automatic');
    expect(screen.queryByRole('alertdialog')).toBeNull();
  });

  it('says how a stored incident was chosen', () => {
    expect(describeIncidentMethod({ selection_method: 'manual_frame_selection', candidate: null })).toBe('Manual selection');
    expect(
      describeIncidentMethod({
        selection_method: 'automatic_candidate_confirmed',
        candidate: {
          scan_id: SCAN,
          touch_id: 't50',
          suggested_frame_index: 50,
          suggested_pts: 2000,
          confidence: 0.8,
          kind: 'pass',
          part: 'right_foot',
          offset_frames: 0,
          chosen_probability: 0.7,
        },
      }),
    ).toBe('Automatic detection: confirmed from a suggested pass at frame 51 (80% likely); the recommended frame, ranked 70%');
  });
});
