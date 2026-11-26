import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { Detection, DetectionRecord, DetectionStatus, DetectorInfo } from './detection-api';
import { isShown, maskPath, runnerUp, thresholdFor } from './detection';
import { DetectionView } from './DetectionView';

const ID = 'inc_' + 'b'.repeat(32);
const INCIDENT = {
  schema_version: 1,
  id: ID,
  created_at: '2026-11-25T10:00:00Z',
  selection_method: 'manual_frame_selection',
  video: { file_name: 'match.mkv' },
  timing: { pts: 3003, time_s: 1, frame_index: 30 },
  frame_image: { width: 1280, height: 720, pixel_sha256: 'x' },
  annotations: { note: '', points: [], updated_at: '2026-11-25T10:00:00Z' },
};
const SUMMARY = {
  id: ID,
  created_at: '2026-11-25T10:00:00Z',
  file_name: 'match.mkv',
  pts: 3003,
  time_s: 1,
  frame_index: 30,
  note_preview: '',
  point_count: 0,
};

const det = (id: string, cls: Detection['class_name'], confidence: number, x: number): Detection => ({
  id,
  class_name: cls,
  confidence,
  model_label: cls,
  box: { x_min: x, y_min: 100, x_max: x + 20, y_max: 160 },
  mask: cls === 'ball' ? null : { encoding: 'coco_rle', size: [720, 1280], counts: [720 * x + 100, 60, 720 * 1280 - 720 * x - 160], area: 60 },
  mask_source: cls === 'ball' ? null : 'matched_segmentation',
  mask_match_iou: cls === 'ball' ? null : 0.9,
  source: 'automatic',
});

const DETECTOR: DetectorInfo = {
  name: 'rf-detr',
  package: 'rfdetr',
  package_version: '1.12.1',
  device: 'xpu',
  models: [
    {
      role: 'detection',
      architecture: 'RFDETRMedium',
      weights: 'rf-detr-roles.pth',
      weights_sha256: null,
      trained_on: 'SoccerNet GSR',
      input_size: [576, 1024],
      labels: ['player', 'goalkeeper', 'referee', 'other_person', 'ball'],
    },
  ],
  keep_threshold: 0.15,
  thresholds: { player: 0.5, goalkeeper: 0.4, referee: 0.5, ball: 0.3 },
  classes: ['player', 'goalkeeper', 'referee', 'other_person', 'ball'],
};

function record(): DetectionRecord {
  return {
    schema_version: 1,
    incident_id: ID,
    created_at: '2026-11-25T11:00:00Z',
    frame: { pts: 3003, time_exact: '1/1', frame_index: 30, pixel_sha256: 'x' },
    result: {
      schema_version: 1,
      created_at: '2026-11-25T11:00:00Z',
      image: { width: 1280, height: 720, pixel_sha256: 'x', coordinate_frame: 'source_pixels_top_left' },
      detector: DETECTOR,
      detections: [
        det('det_000', 'player', 0.92, 100),
        det('det_001', 'goalkeeper', 0.45, 300),
        det('det_002', 'ball', 0.35, 500),
        det('det_003', 'player', 0.3, 700),
      ],
      warnings: [],
      elapsed_s: 0.4,
    },
  };
}

describe('detection helpers', () => {
  it('names the runner-up class of the same kind', () => {
    const d = { ...det('d', 'player', 0.4, 0), class_scores: { player: 0.4, referee: 0.31, ball: 0.5 } };
    expect(runnerUp(d)).toEqual({ cls: 'referee', score: 0.31 });
    expect(runnerUp(det('e', 'player', 0.4, 0))).toBeNull();
  });

  it('draws a run of mask pixels as a strip in its column', () => {
    // 4 rows: column 0 has rows 1-2; the next run wraps from the end of column 1 into column 2.
    const path = maskPath({ encoding: 'coco_rle', size: [4, 3], counts: [1, 2, 4, 2, 3], area: 4 });
    expect(path).toBe('M0 1h1v2h-1zM1 3h1v1h-1zM2 0h1v1h-1z');
  });

  it('uses the measured threshold per class, or the chosen minimum', () => {
    expect(thresholdFor('goalkeeper', DETECTOR, true, 0.7)).toBe(0.4);
    expect(thresholdFor('other_person', DETECTOR, true, 0.7)).toBe(0.7);
    expect(thresholdFor('goalkeeper', DETECTOR, false, 0.7)).toBe(0.7);
    const gk = det('d', 'goalkeeper', 0.45, 0);
    expect(isShown(gk, DETECTOR, true, 0.9)).toBe(true);
    expect(isShown(gk, DETECTOR, false, 0.5)).toBe(false);
  });
});

let calls: string[] = [];

function mockApi(stored: DetectionRecord | null, status?: Partial<DetectionStatus>) {
  calls = [];
  const reply = (body: unknown, code = 200) => ({ ok: code < 400, status: code, statusText: '', json: async () => body });
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: string, init?: RequestInit) => {
      const key = `${init?.method ?? 'GET'} ${String(input).split('?')[0]}`;
      calls.push(key);
      switch (key) {
        case 'GET /api/detection':
        case 'POST /api/detection/warm-up':
          return reply({ available: true, model: 'roles', roles: true, loaded: false, message: null, ...status });
        case 'GET /api/incidents':
          return reply([SUMMARY]);
        case `GET /api/incidents/${ID}`:
          return reply(INCIDENT);
        case `GET /api/incidents/${ID}/detection`:
          return stored ? reply(stored) : reply({ detail: 'No detections for this incident.' }, 404);
        case `POST /api/incidents/${ID}/detection`:
          return reply(record());
        default:
          return reply({ detail: `unexpected ${key}` }, 500);
      }
    }),
  );
}

class LoadingImage {
  onload: (() => void) | null = null;
  set src(_value: string) {
    queueMicrotask(() => this.onload?.());
  }
}

beforeEach(() => {
  vi.stubGlobal('Image', LoadingImage);
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

async function openIncident() {
  fireEvent.click(await screen.findByRole('button', { name: /match\.mkv/ }));
}

describe('the detection view', () => {
  it('warms the model up, runs detection on request and shows it at the measured thresholds', async () => {
    mockApi(null);
    render(<DetectionView />);
    await waitFor(() => expect(calls).toContain('POST /api/detection/warm-up'));
    await openIncident();
    fireEvent.click(await screen.findByRole('button', { name: 'Detect players and ball' }));
    await screen.findByRole('button', { name: 'Detect again' });
    expect(calls).toContain(`POST /api/incidents/${ID}/detection`);
    // The player at 0.30 is under the measured 0.50, the others pass.
    const counts = screen.getByRole('list', { name: 'Detections shown per class' });
    expect(within(counts).getByText(/^Player/)).toHaveTextContent('Player: 1');
    expect(within(counts).getByText(/^Goalkeeper/)).toHaveTextContent('Goalkeeper: 1');
    expect(within(counts).getByText(/^Ball/)).toHaveTextContent('Ball: 1');
    expect(screen.getAllByTestId('detection-box')).toHaveLength(3);
    expect(screen.getAllByTestId('detection-mask')).toHaveLength(2);
    const table = screen.getByRole('table');
    expect(within(table).getByText('0.45')).toBeInTheDocument();
    expect(within(table).getByText('300, 100 – 320, 160')).toBeInTheDocument();
  });

  it('opens stored detections, and a chosen minimum score replaces the measured thresholds', async () => {
    mockApi(record());
    render(<DetectionView />);
    await openIncident();
    await screen.findByRole('button', { name: 'Detect again' });
    expect(calls).not.toContain(`POST /api/incidents/${ID}/detection`);
    fireEvent.click(screen.getByRole('checkbox', { name: /thresholds measured/i }));
    fireEvent.change(screen.getByRole('slider', { name: 'Minimum score' }), { target: { value: '0.9' } });
    expect(screen.getAllByTestId('detection-box')).toHaveLength(1);
    fireEvent.click(screen.getByRole('checkbox', { name: /below threshold/i }));
    expect(screen.getAllByTestId('detection-faint')).toHaveLength(3);
  });

  it('shows why roles are missing with the pretrained model', async () => {
    mockApi(null, { model: 'pretrained', roles: false, message: 'People are found but not told apart.' });
    render(<DetectionView />);
    await openIncident();
    expect(await screen.findByText('People are found but not told apart.')).toBeInTheDocument();
  });
});
