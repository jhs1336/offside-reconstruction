import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type {
  AutomaticCalibration,
  AutomaticCalibrationStatus,
  CalibrationRecord,
  Landmark,
  PitchTemplate,
} from './calibration-api';
import {
  automaticPredictions,
  editorModeOf,
  hasUnsavedChanges,
  manualPredictions,
} from './calibration';
import { CalibrationView } from './CalibrationView';

const ID = 'inc_' + 'a'.repeat(32);
const DIMS = {
  length: 105,
  width: 68,
  penalty_area_depth: 16.5,
  penalty_area_width: 40.32,
  goal_area_depth: 5.5,
  goal_area_width: 18.32,
  goal_width: 7.32,
  penalty_spot_distance: 11,
  centre_circle_radius: 9.15,
};
const lm = (id: string, name: string, x: number, z: number): Landmark => ({
  id,
  name,
  group: 'Left penalty area',
  x,
  z,
  lines: ['penalty_area_left'],
  approximate: false,
});
const TEMPLATE: PitchTemplate = {
  dimensions: DIMS,
  landmarks: [
    lm('left_penalty_area_corner_top', 'Left penalty area corner (top)', 16.5, 13.84),
    lm('left_penalty_spot', 'Left penalty spot', 11, 34),
  ],
  markings: [{ id: 'penalty_area_left', name: 'Left penalty area', points: [[0, 13.84], [16.5, 13.84]] }],
};
const INCIDENT = {
  schema_version: 1,
  id: ID,
  created_at: '2026-11-22T10:00:00Z',
  selection_method: 'manual_frame_selection',
  video: { file_name: 'match.mkv' },
  timing: { pts: 0, time_s: 0, frame_index: 0 },
  frame_image: { width: 1280, height: 720, pixel_sha256: 'x' },
  annotations: { note: '', points: [], updated_at: '2026-11-22T10:00:00Z' },
};
const SUMMARY = {
  id: ID,
  created_at: '2026-11-22T10:00:00Z',
  file_name: 'match.mkv',
  pts: 0,
  time_s: 0,
  frame_index: 0,
  note_preview: '',
  point_count: 0,
};
const H = [
  [10, 0, 100],
  [0, 10, 50],
  [0, 0, 1],
];

const automatic = (over: Partial<AutomaticCalibration> = {}): AutomaticCalibration => ({
  method: 'hybrid',
  status: 'ok',
  confidence: 'high',
  image_width: 1280,
  image_height: 720,
  homography_pitch_to_image: H,
  homography_image_to_pitch: H,
  lens_k: 0.02,
  dimensions: DIMS,
  dimensions_measured: false,
  camera: { focal_px: 2000, position_m: [52, -30, 14] },
  quality: {
    support_points: 900,
    markings_seen: 6,
    residual_rms_px: 0.6,
    uncertainty_p90_px: 0.8,
    uncertainty_max_px: 1.2,
    keypoint_agreement: 1,
    line_agreement: 1,
    keypoints_contradicting: 0,
    axis_angle_error_deg: 2,
  },
  markings: [],
  projected_markings: [{ marking_id: 'penalty_area_left', polylines: [[[100, 188], [265, 188]]] }],
  projected_landmarks: [{ landmark_id: 'left_penalty_spot', u: 210, v: 390 }],
  corrections: [],
  hypothesis: 'refined',
  model: 'semantic_markings.pt',
  warnings: [],
  timings_ms: { network: 40, classical: 300, fusion: 4, fit: 400 },
  ...over,
});

const record = (over: Partial<CalibrationRecord> = {}): CalibrationRecord => ({
  schema_version: 2,
  incident_id: ID,
  method: 'automatic',
  updated_at: '2026-11-22T11:00:00Z',
  frame: { video_id: 'vid', pts: 0, time_exact: '0/1', frame_index: 0, width: 1280, height: 720 },
  dimensions: DIMS,
  points: [],
  homography_pitch_to_image: H,
  homography_image_to_pitch: H,
  lens_k: 0.02,
  fit: null,
  automatic: null,
  ...over,
});

interface Call {
  readonly method: string;
  readonly path: string;
  readonly body: unknown;
}

interface Api {
  status?: AutomaticCalibrationStatus;
  stored?: CalibrationRecord | null;
  solve?: (points: unknown) => AutomaticCalibration;
}

let calls: Call[] = [];

/** Answers the app's requests from canned data and records them. */
function mockApi({ status, stored = null, solve = () => automatic() }: Api = {}) {
  calls = [];
  const reply = (body: unknown, code = 200) => ({
    ok: code < 400,
    status: code,
    statusText: '',
    json: async () => body,
  });
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: string, init?: RequestInit) => {
      const method = init?.method ?? 'GET';
      const path = String(input).split('?')[0];
      const body = typeof init?.body === 'string' ? JSON.parse(init.body) : undefined;
      calls.push({ method, path, body });
      const calibration = `/api/incidents/${ID}/calibration`;
      switch (`${method} ${path}`) {
        case 'GET /api/calibration/template':
          return reply(TEMPLATE);
        case 'GET /api/calibration/automatic':
        case 'POST /api/calibration/automatic/warm-up':
          return reply(status ?? { available: true, model: 'semantic_markings.pt', message: null });
        case 'GET /api/incidents':
          return reply([SUMMARY]);
        case `GET /api/incidents/${ID}`:
          return reply(INCIDENT);
        case `GET ${calibration}`:
          return stored ? reply(stored) : reply({ detail: 'No calibration for this incident.' }, 404);
        case `POST ${calibration}/automatic`:
          return reply(solve((body as { points: unknown }).points));
        case `PUT ${calibration}`:
          return reply(record({ method: (body as { method: 'automatic' }).method }));
        default:
          return reply({ detail: `unexpected ${method} ${path}` }, 500);
      }
    }),
  );
}

/** Images "load" as soon as their source is set. */
class LoadingImage {
  onload: (() => void) | null = null;
  set src(_value: string) {
    queueMicrotask(() => this.onload?.());
  }
}

const solves = () => calls.filter((c) => c.method === 'POST' && c.path.endsWith('/automatic'));

async function openIncident() {
  const item = await screen.findByRole('button', { name: /match\.mkv/ });
  fireEvent.click(item);
}

beforeEach(() => {
  vi.stubGlobal('Image', LoadingImage);
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('the automatic calibration option', () => {
  it('is ticked by default, marked recommended, and says the result stays editable', async () => {
    mockApi();
    render(<CalibrationView />);
    const box = await screen.findByRole('checkbox', { name: /calibrate automatically/i });
    expect(box).toBeChecked();
    expect(screen.getByText('Recommended')).toBeInTheDocument();
    expect(screen.getByText(/adjust the result by hand afterwards/i)).toBeInTheDocument();
    // The model starts loading before any incident is opened.
    await waitFor(() => expect(calls.some((c) => c.path === '/api/calibration/automatic/warm-up')).toBe(true));
  });

  it('is disabled, with the reason, when the model is not installed', async () => {
    mockApi({ status: { available: false, model: 'semantic_markings.pt', message: 'Model missing.' } });
    render(<CalibrationView />);
    await screen.findByText('Model missing.');
    const box = screen.getByRole('checkbox', { name: /calibrate automatically/i });
    expect(box).toBeDisabled();
    expect(box).not.toBeChecked();
    await openIncident();
    await screen.findByText('Manual calibration');
    expect(solves()).toEqual([]);
  });
});

describe('opening an incident', () => {
  it('calibrates automatically, shows the rating and the lines, and saves the automatic result', async () => {
    mockApi();
    render(<CalibrationView />);
    await openIncident();
    await screen.findByText('High confidence');
    expect(screen.getByRole('heading', { name: /Automatic calibration/ })).toBeInTheDocument();
    expect(screen.getByTestId('calibration-overlay')).toBeInTheDocument();
    expect(solves()[0].body).toEqual({ points: [] });
    const save = screen.getByRole('button', { name: 'Save calibration' });
    await waitFor(() => expect(save).toBeEnabled());
    fireEvent.click(save);
    await screen.findByText(/Saved the automatic calibration at/);
    expect(calls.find((c) => c.method === 'PUT')?.body).toEqual({ method: 'automatic', points: [] });
    expect(save).toBeDisabled();
  });

  it('opens the manual editor when the option is unticked', async () => {
    mockApi();
    render(<CalibrationView />);
    fireEvent.click(await screen.findByRole('checkbox', { name: /calibrate automatically/i }));
    await openIncident();
    await screen.findByText('Manual calibration');
    expect(solves()).toEqual([]);
  });

  it('offers manual calibration when nothing could be found', async () => {
    mockApi({
      solve: () =>
        automatic({ status: 'failed', confidence: null, homography_pitch_to_image: null, dimensions: null }),
    });
    render(<CalibrationView />);
    await openIncident();
    fireEvent.click(await screen.findByRole('button', { name: 'Calibrate manually' }));
    await screen.findByText('Manual calibration');
    expect(screen.getByRole('button', { name: 'Calibrate automatically' })).toBeEnabled();
  });
});

describe('correcting an automatic calibration', () => {
  it('refits through a clicked landmark and reports how closely it follows', async () => {
    mockApi({
      solve: (points) => {
        const list = points as { landmark_id: string; u: number; v: number }[];
        return automatic({
          corrections: list.map((p) => ({
            ...p,
            fitted_u: p.u + 0.5,
            fitted_v: p.v,
            image_error_px: 0.5,
            followed: true,
          })),
        });
      },
    });
    render(<CalibrationView />);
    await openIncident();
    await screen.findByText('High confidence');
    // Nothing is selected, so a click on the frame places nothing.
    const frame = document.querySelector('.frame-viewport') as HTMLElement;
    vi.spyOn(frame, 'getBoundingClientRect').mockReturnValue({
      left: 0, top: 0, width: 640, height: 360, right: 640, bottom: 360, x: 0, y: 0, toJSON: () => ({}),
    });
    const click = (x: number, y: number) => {
      fireEvent.pointerDown(frame, { button: 0, pointerId: 1, clientX: x, clientY: y });
      fireEvent.pointerUp(frame, { button: 0, pointerId: 1, clientX: x, clientY: y });
    };
    click(100, 100);
    expect(screen.getByText(/None\. If a line is off/)).toBeInTheDocument();

    fireEvent.change(screen.getByRole('combobox', { name: /landmark to correct/i }), {
      target: { value: 'left_penalty_area_corner_top' },
    });
    click(130, 95);
    await waitFor(() =>
      expect(solves().at(-1)?.body).toEqual({
        points: [{ landmark_id: 'left_penalty_area_corner_top', u: 260, v: 190 }],
      }),
    );
    const table = await screen.findByRole('table');
    await within(table).findByText('0.5');
    // Still selected, so a second click moves the same correction.
    click(131, 95);
    await waitFor(() =>
      expect(solves().at(-1)?.body).toEqual({
        points: [{ landmark_id: 'left_penalty_area_corner_top', u: 262, v: 190 }],
      }),
    );
  });

  it('opens a saved calibration with its corrections, and removing one makes it unsaved', async () => {
    const correction = { landmark_id: 'left_penalty_spot', u: 210, v: 391, x: 11, z: 34 };
    mockApi({ stored: record({ points: [correction] }) });
    render(<CalibrationView />);
    await openIncident();
    await screen.findByText('High confidence');
    expect(solves()[0].body).toEqual({ points: [{ landmark_id: 'left_penalty_spot', u: 210, v: 391 }] });
    const save = screen.getByRole('button', { name: 'Save calibration' });
    expect(save).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Remove Left penalty spot' }));
    await waitFor(() => expect(solves().at(-1)?.body).toEqual({ points: [] }));
    await waitFor(() => expect(save).toBeEnabled());
    fireEvent.click(screen.getByRole('button', { name: 'Revert to saved' }));
    await waitFor(() => expect(save).toBeDisabled());
  });

  it('asks before replacing manual points with an automatic calibration', async () => {
    const point = { landmark_id: 'left_penalty_spot', u: 210, v: 391, x: 11, z: 34 };
    mockApi({ stored: record({ method: 'manual_correspondences', points: [point], lens_k: 0 }) });
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false);
    render(<CalibrationView />);
    await openIncident();
    fireEvent.click(await screen.findByRole('button', { name: 'Calibrate automatically' }));
    expect(confirm).toHaveBeenCalledOnce();
    expect(screen.getByText('Manual calibration')).toBeInTheDocument();
    confirm.mockReturnValue(true);
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Calibrate automatically' }));
    });
    await screen.findByText('High confidence');
    expect(solves().at(-1)?.body).toEqual({ points: [] });
  });
});

describe('editor state helpers', () => {
  const p = (landmark_id: string, u = 1, v = 2) => ({ landmark_id, u, v });

  it('maps stored methods to editor modes', () => {
    expect(editorModeOf('automatic')).toBe('automatic');
    expect(editorModeOf('manual_correspondences')).toBe('manual');
  });

  it('counts a fresh automatic calibration as unsaved, and compares with what was saved', () => {
    expect(hasUnsavedChanges('automatic', [], null)).toBe(true);
    expect(hasUnsavedChanges('manual', [], null)).toBe(false);
    expect(hasUnsavedChanges('manual', [p('a')], null)).toBe(true);
    const saved = { mode: 'automatic' as const, points: [p('a')] };
    expect(hasUnsavedChanges('automatic', [p('a')], saved)).toBe(false);
    expect(hasUnsavedChanges('manual', [p('a')], saved)).toBe(true);
    expect(hasUnsavedChanges('automatic', [p('a', 2)], saved)).toBe(true);
  });

  it('predicts placed landmarks from a homography or from the automatic corrections', () => {
    const manual = manualPredictions(H, TEMPLATE.landmarks, [p('left_penalty_spot'), p('unknown')]);
    expect([...manual]).toEqual([['left_penalty_spot', [210, 390]]]);
    expect(manualPredictions(null, TEMPLATE.landmarks, [p('left_penalty_spot')]).size).toBe(0);
    const auto = automaticPredictions([
      { landmark_id: 'a', u: 1, v: 2, fitted_u: 3, fitted_v: 4, image_error_px: 2.8, followed: true },
      { landmark_id: 'b', u: 1, v: 2, fitted_u: null, fitted_v: null, image_error_px: null, followed: false },
    ]);
    expect([...auto]).toEqual([['a', [3, 4]]]);
  });
});
