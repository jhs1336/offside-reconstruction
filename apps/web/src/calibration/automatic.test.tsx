import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type {
  AutomaticCalibration,
  AutomaticCalibrationStatus,
  CalibrationRecord,
  CalibrationValidation,
  CameraModel,
  Landmark,
  ManualCalibration,
  PitchTemplate,
} from './calibration-api';
import {
  automaticPredictions,
  cameraPredictions,
  editorModeOf,
  hasUnsavedChanges,
  manualPredictions,
  pickableLandmarks,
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
  lines: [
    {
      id: 'touchline_top',
      name: 'Top touchline',
      group: 'Touchlines, goal lines and halfway line',
      a: [0, 0],
      b: [105, 0],
      marking_id: 'touchline_top',
    },
    {
      id: 'halfway_line',
      name: 'Halfway line',
      group: 'Touchlines, goal lines and halfway line',
      a: [52.5, 0],
      b: [52.5, 68],
      marking_id: 'halfway_line',
    },
  ],
  goal_landmarks: [
    {
      id: 'left_crossbar_top',
      name: 'Left goal: crossbar × post, inside corner (top)',
      group: 'Left goal frame (above the ground)',
      x: 0,
      y: 2.44,
      z: 30.34,
    },
  ],
};
const INCIDENT = {
  schema_version: 1,
  id: ID,
  created_at: '2026-11-22T10:00:00Z',
  selection_method: 'manual_frame_selection',
  video: { file_name: 'match.mkv', video_id: 'vid_test' },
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

const CAMERA: CameraModel = {
  status: 'ok',
  image_width: 1280,
  image_height: 720,
  intrinsics: {
    focal_px: 4200,
    principal_point: [640, 360],
    skew: 0,
    pixel_aspect: 1,
    matrix: [
      [4200, 0, 640],
      [0, 4200, 360],
      [0, 0, 1],
    ],
    fov_deg: [17.3, 9.8],
  },
  lens: { model: 'division', k: 0.02, centre: [640, 360], radius_px: 734 },
  pose: {
    rotation_world_to_camera: H,
    translation: [0, 0, 0],
    position_m: [53.4, 12.3, 98.0],
    pan_deg: -40,
    tilt_deg: 8,
    roll_deg: 0.3,
  },
  projection_matrix: [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
  ],
  uncertainty: {
    focal_relative: 0.03,
    fov_deg: 0.5,
    position_m: [0.4, 0.3, 2.1],
    pan_deg: 0.1,
    tilt_deg: 0.1,
    roll_deg: 0.05,
    ground_px: 0.9,
    height_px: 0.6,
    parameters: [],
    covariance: [],
  },
  quality: {
    rating: 'good',
    ground_rms_px: 0.7,
    goal_rms_px: 1.1,
    goal_structures: ['goal_left_post_top'],
    homography_agreement_px: 1.5,
    clicks: [],
  },
  focal_source: 'measured',
  focal_start: 'homography',
  focal_candidates: { homography: 4150, prior: 3200 },
  position_source: 'frame',
  evidence: ['ground markings', 'goal frame'],
  assumptions: ['Square pixels and no skew.', 'The principal point is at the frame centre.'],
  warnings: [],
  projected_goal_frames: [{ marking_id: 'goal_left_post_top', polylines: [[[120, 300], [121, 250]]] }],
};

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
  camera: CAMERA,
  names_from: 'network',
  ends: 'as_detected',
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

const STATS = { count: 4, rms_px: 1.2, median_px: 1.0, p90_px: 1.8, max_px: 2.1 };
const NONE = { count: 0, rms_px: null, median_px: null, p90_px: null, max_px: null };

const validation = (over: Partial<CalibrationValidation> = {}): CalibrationValidation => ({
  method: 'automatic',
  evidence: 'network_and_classical',
  image_width: 1280,
  image_height: 720,
  acceptance: {
    decision: 'accepted',
    basis: 'rule',
    checks: [
      {
        id: 'max_uncertainty_px',
        label: 'Fit uncertainty (px, 90% of the pitch)',
        value: 1.1,
        threshold: 1.67,
        kind: 'max',
        passed: true,
      },
    ],
    reasons: [],
    reliability: {
      frames: 1200,
      wrong: 12,
      wrong_rate: 0.01,
      wrong_rate_low: 0.005,
      wrong_rate_high: 0.017,
      tolerance_px: 10,
      split: 'test',
    },
  },
  landmarks: [
    {
      landmark_id: 'left_penalty_spot',
      source: 'network',
      u: 230,
      v: 400,
      predicted_u: 210,
      predicted_v: 390,
      error_px: 22.4,
      x: 11,
      y: 0,
      z: 34,
      confidence: 0.8,
    },
  ],
  landmark_stats: STATS,
  click_stats: NONE,
  lines: [{ class_id: 'penalty_area_left_top', stats: STATS }],
  line_stats: { ...STATS, count: 812 },
  any_line_stats: { ...STATS, count: 1500 },
  explained_share: 0.74,
  explained_px: 4,
  predicted_coverage: 0.86,
  uncertainty_p90_px: 1.1,
  overlay: {
    detected_segments: [[100, 188, 265, 189]],
    line_residuals: [{ u: 120, v: 190, to_u: 120, to_v: 188, error_px: 2 }],
    unexplained_points: [[600, 50]],
    world_grid: [{ axis: 'x', value_m: 0, polylines: [[[100, 50], [100, 700]]] }],
    grid_labels: [{ x: 0, z: 30, u: 100, v: 350 }],
  },
  warnings: [],
  ...over,
});

const record = (over: Partial<CalibrationRecord> = {}): CalibrationRecord => ({
  schema_version: 4,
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
  camera: null,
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
  manual?: (points: unknown) => ManualCalibration;
  /** Requests for the template and the model's status that fail first, as when the backend is still starting. */
  unreachable?: number;
}

let calls: Call[] = [];
let fieldSettings: Record<string, unknown> = { line_colours: null, updated_at: null };

/** Answers the app's requests from canned data and records them. */
function mockApi({ status, stored = null, solve = () => automatic(), manual, unreachable = 0 }: Api = {}) {
  calls = [];
  fieldSettings = { line_colours: null, updated_at: null };
  let failures = unreachable;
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
      if (failures > 0 && (path === '/api/calibration/template' || path === '/api/calibration/automatic')) {
        failures -= 1;
        return reply({ detail: 'Bad gateway' }, 502);
      }
      const calibration = `/api/incidents/${ID}/calibration`;
      switch (`${method} ${path}`) {
        case 'GET /api/calibration/template':
          return String(input).includes('football=')
            ? reply({
                ...TEMPLATE,
                lines: [
                  ...(TEMPLATE.lines ?? []),
                  {
                    id: 'football_yard_left_10',
                    name: 'Left 10 yard line',
                    group: 'American football field',
                    a: [15.9, 9.6],
                    b: [15.9, 58.4],
                    marking_id: 'football_yard_left_10',
                  },
                ],
              })
            : reply(TEMPLATE);
        case 'GET /api/calibration/automatic':
        case 'POST /api/calibration/automatic/warm-up':
          return reply(status ?? { available: true, model: 'semantic_markings.pt', message: null });
        case 'GET /api/incidents':
          return reply([SUMMARY]);
        case `GET /api/incidents/${ID}`:
          return reply(INCIDENT);
        case `GET ${calibration}`:
          return stored ? reply(stored) : reply({ detail: 'No calibration for this incident.' }, 404);
        case `POST ${calibration}/automatic`: {
          const request = body as { points: unknown; swap_ends?: boolean };
          const result = solve(request.points);
          return reply(request.swap_ends ? { ...result, ends: 'swapped_by_user' } : result);
        }
        case `POST ${calibration}/solve`:
          return manual ? reply(manual((body as { points: unknown }).points)) : reply({ detail: 'no' }, 500);
        case `PUT ${calibration}`:
          return reply(record({ method: (body as { method: 'automatic' }).method, validation: validation() }));
        case 'GET /api/videos/vid_test/field-settings':
          return reply({ schema_version: 1, video_id: 'vid_test', ...fieldSettings });
        case 'PUT /api/videos/vid_test/field-settings':
          fieldSettings = { ...fieldSettings, ...(body as Record<string, unknown>), updated_at: 'now' };
          return reply({ schema_version: 1, video_id: 'vid_test', ...fieldSettings });
        case `POST /api/incidents/${ID}/line-colours/sample`: {
          const { u, v } = body as { u: number; v: number };
          return reply({ colour: '#ffee00', contrast: 40, u, v });
        }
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

  it('opens even when the backend could not be reached as the page loaded', async () => {
    // StrictMode is off here, so the page's first two requests (template and
    // model status) fail, and the next ones succeed.
    mockApi({ unreachable: 2 });
    render(<CalibrationView />);
    await screen.findByRole('alert');
    await openIncident();
    await screen.findByText('High confidence');
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    await waitFor(() => expect(calls.some((c) => c.path === '/api/calibration/automatic/warm-up')).toBe(true));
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

describe('the camera and the ends of the pitch', () => {
  it('shows the camera with its rating, focal length and what it assumes, and draws the goal frame', async () => {
    mockApi();
    render(<CalibrationView />);
    await openIncident();
    const camera = await screen.findByRole('region', { name: 'Camera' });
    expect(within(camera).getByText('Good')).toBeInTheDocument();
    expect(within(camera).getByText(/4200 px \(17\.3° across\) ± 3%/)).toBeInTheDocument();
    expect(within(camera).getByText(/measured from the frame/)).toBeInTheDocument();
    expect(within(camera).getByText(/30\.0 m behind the near touchline/)).toBeInTheDocument();
    expect(within(camera).getByText(/head is placed to within 0\.6 px/)).toBeInTheDocument();
    expect(within(camera).getByText(/pitch markings, goal posts and crossbar/)).toBeInTheDocument();
    expect(within(camera).getByText('The principal point is at the frame centre.')).toBeInTheDocument();
    expect(document.querySelectorAll('.calibration-overlay__goal')).toHaveLength(1);
  });

  it('says when the frame could not measure the focal length', async () => {
    mockApi({
      solve: () =>
        automatic({
          camera: {
            ...CAMERA,
            focal_source: 'prior',
            quality: { ...CAMERA.quality!, rating: 'usable' },
            warnings: ['This view has too little perspective to measure the focal length.'],
          },
        }),
    });
    render(<CalibrationView />);
    await openIncident();
    const camera = await screen.findByRole('region', { name: 'Camera' });
    expect(within(camera).getByText('Usable')).toBeInTheDocument();
    expect(within(camera).getByText(/typical broadcast value/)).toBeInTheDocument();
    expect(within(camera).getByText('This view has too little perspective to measure the focal length.')).toBeInTheDocument();
  });

  it('swaps the ends on request and saves the choice', async () => {
    mockApi();
    render(<CalibrationView />);
    await openIncident();
    await screen.findByText('High confidence');
    const swap = screen.getByRole('button', { name: 'Swap ends' });
    expect(swap).toHaveAttribute('aria-pressed', 'false');
    fireEvent.click(swap);
    await waitFor(() => expect(solves().at(-1)?.body).toEqual({ points: [], swap_ends: true }));
    await screen.findByText('You swapped the ends.');
    expect(screen.getByRole('button', { name: 'Swap ends' })).toHaveAttribute('aria-pressed', 'true');
    const save = screen.getByRole('button', { name: 'Save calibration' });
    await waitFor(() => expect(save).toBeEnabled());
    fireEvent.click(save);
    await screen.findByText(/Saved the automatic calibration at/);
    expect(calls.find((c) => c.method === 'PUT')?.body).toEqual({
      method: 'automatic',
      points: [],
      swap_ends: true,
    });
  });

  it('offers the goal-frame landmarks for correcting the camera', async () => {
    mockApi();
    render(<CalibrationView />);
    await openIncident();
    await screen.findByText('High confidence');
    const picker = screen.getByRole('combobox', { name: /landmark to correct/i });
    const option = within(picker).getByRole('option', { name: /crossbar × post, inside corner \(top\)/ });
    fireEvent.change(picker, { target: { value: (option as HTMLOptionElement).value } });
    expect(screen.getByText(/2\.44 m up: it fixes the camera, not the pitch lines/)).toBeInTheDocument();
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

  it('counts a change of ends as unsaved in automatic mode only', () => {
    const saved = { mode: 'automatic' as const, points: [], swapEnds: false };
    expect(hasUnsavedChanges('automatic', [], saved, true)).toBe(true);
    expect(hasUnsavedChanges('automatic', [], saved, false)).toBe(false);
    expect(hasUnsavedChanges('manual', [], { mode: 'manual', points: [] }, true)).toBe(false);
  });

  it('lists goal-frame landmarks after the ground ones, and places goal clicks through the camera', () => {
    const all = pickableLandmarks(TEMPLATE);
    expect(all.map((l) => l.id)).toEqual([
      'left_penalty_area_corner_top',
      'left_penalty_spot',
      'left_crossbar_top',
    ]);
    expect(all[2].y).toBe(2.44);
    // The ground homography does not place a point above the ground.
    expect(manualPredictions(H, all, [p('left_crossbar_top')]).size).toBe(0);
    const camera = {
      ...CAMERA,
      quality: {
        ...CAMERA.quality!,
        clicks: [{ landmark_id: 'left_crossbar_top', u: 1, v: 2, fitted_u: 1.5, fitted_v: 2, image_error_px: 0.5 }],
      },
    };
    expect([...cameraPredictions(camera)]).toEqual([['left_crossbar_top', [1.5, 2]]]);
    expect(cameraPredictions(null).size).toBe(0);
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

describe('validating a calibration', () => {
  it('accepts it automatically, says how reliable that is, and shows the reprojection errors', async () => {
    mockApi({ solve: () => automatic({ validation: validation() }) });
    render(<CalibrationView />);
    await openIncident();
    const panel = await screen.findByRole('region', { name: 'Validation' });
    await within(panel).findByText('Accepted automatically');
    expect(within(panel).getByText(/On 1,200 held-out frames, 1\.0% of calibrations/)).toBeInTheDocument();
    expect(within(panel).getByText(/0\.5–1\.7%/)).toBeInTheDocument();
    const errors = within(panel).getByRole('table', { name: 'Reprojection error' });
    const named = within(errors).getByRole('row', { name: /Named line points/ });
    expect(within(named).getByText('812')).toBeInTheDocument();
    expect(within(panel).getByText(/74% within 4\.0 px of a predicted line/)).toBeInTheDocument();
    expect(
      within(panel).getByText(/Fit uncertainty \(px, 90% of the pitch\): 1\.1 px \(at most 1\.7 px\)/),
    ).toBeInTheDocument();
  });

  it('asks for a review when the rule does not accept it, and starts correcting at the worst landmark', async () => {
    const review = validation({
      acceptance: {
        decision: 'needs_review',
        basis: 'rule',
        checks: [],
        reasons: ['A landmark the network found is too far from where the calibration puts it.'],
        reliability: null,
      },
    });
    mockApi({ solve: () => automatic({ confidence: 'medium', validation: review }) });
    render(<CalibrationView />);
    await openIncident();
    const panel = await screen.findByRole('region', { name: 'Validation' });
    await within(panel).findByText('Needs your review');
    expect(within(panel).getByText(/too far from where the calibration puts it/)).toBeInTheDocument();
    const picker = screen.getByRole('combobox', { name: /landmark to correct/i });
    expect(picker).toHaveValue('');
    fireEvent.click(within(panel).getByRole('button', { name: 'Correct it' }));
    expect(picker).toHaveValue('left_penalty_spot');
    fireEvent.click(within(panel).getByRole('button', { name: 'Calibrate manually' }));
    await screen.findByText('Manual calibration');
  });

  it('says to calibrate manually when nothing was found', async () => {
    const failed = validation({
      acceptance: {
        decision: 'failed',
        basis: 'rule',
        checks: [],
        reasons: ['Calibrate this frame by clicking landmarks.'],
        reliability: null,
      },
    });
    mockApi({
      solve: () =>
        automatic({
          status: 'failed',
          confidence: null,
          homography_pitch_to_image: null,
          dimensions: null,
          validation: failed,
        }),
    });
    render(<CalibrationView />);
    await openIncident();
    const panel = await screen.findByRole('region', { name: 'Validation' });
    await within(panel).findByText('No calibration');
    fireEvent.click(within(panel).getByRole('button', { name: 'Calibrate manually' }));
    await screen.findByText('Manual calibration');
  });

  it('draws the layers the user chooses', async () => {
    mockApi({ solve: () => automatic({ validation: validation() }) });
    render(<CalibrationView />);
    await openIncident();
    await screen.findByText('Accepted automatically');
    // Predicted lines, landmarks and residuals by default.
    expect(document.querySelectorAll('.calibration-overlay__line')).toHaveLength(1);
    expect(screen.getByTestId('overlay-residuals')).toBeInTheDocument();
    expect(document.querySelectorAll('.calibration-overlay__found')).toHaveLength(1);
    expect(screen.queryByTestId('overlay-grid')).toBeNull();
    expect(screen.queryByTestId('overlay-detected')).toBeNull();
    fireEvent.click(screen.getByRole('checkbox', { name: 'World grid' }));
    fireEvent.click(screen.getByRole('checkbox', { name: 'Detected lines' }));
    expect(within(screen.getByTestId('overlay-grid')).getByText('0,30')).toBeInTheDocument();
    expect(document.querySelectorAll('.calibration-overlay__detected')).toHaveLength(1);
    expect(document.querySelectorAll('.calibration-overlay__unexplained')).toHaveLength(1);
    fireEvent.click(screen.getByRole('checkbox', { name: 'Predicted lines' }));
    expect(document.querySelectorAll('.calibration-overlay__line')).toHaveLength(0);
  });

  it('validates a manual calibration against the frame, as advice', async () => {
    const point = { landmark_id: 'left_penalty_spot', u: 210, v: 390, x: 11, z: 34 };
    const fit: ManualCalibration = {
      status: 'ok',
      method: 'exact',
      homography_image_to_pitch: H,
      homography_pitch_to_image: H,
      residuals: [],
      quality: null,
      warnings: [],
      projected_markings: [],
      projected_landmarks: [],
      camera: null,
      validation: validation({
        method: 'manual',
        evidence: 'classical',
        acceptance: { decision: 'needs_review', basis: 'user', checks: [], reasons: [], reliability: null },
        click_stats: STATS,
      }),
    };
    mockApi({ stored: record({ method: 'manual_correspondences', points: [point], lens_k: 0 }), manual: () => fit });
    render(<CalibrationView />);
    await openIncident();
    const panel = await screen.findByRole('region', { name: 'Validation' });
    await within(panel).findByText('Checked against the frame');
    expect(within(panel).getByText(/the pitch-marking model is not installed/)).toBeInTheDocument();
    expect(within(panel).getByRole('row', { name: /Your points/ })).toBeInTheDocument();
    // The manual fit is made for the incident, so it can be checked against its frame.
    expect(calls.some((c) => c.method === 'POST' && c.path === `/api/incidents/${ID}/calibration/solve`)).toBe(
      true,
    );
  });

  it('links the saved debug image once a validated calibration is saved', async () => {
    mockApi({ solve: () => automatic({ validation: validation() }) });
    render(<CalibrationView />);
    await openIncident();
    const save = await screen.findByRole('button', { name: 'Save calibration' });
    await waitFor(() => expect(save).toBeEnabled());
    expect(screen.queryByRole('link', { name: /debug image/ })).toBeNull();
    fireEvent.click(save);
    await screen.findByText(/Saved the automatic calibration at/);
    const link = await screen.findByRole('link', { name: /debug image/ });
    expect(link).toHaveAttribute('href', expect.stringMatching(new RegExp(`/api/incidents/${ID}/calibration/debug\\.png\\?v=`)));
  });
});

function frameClicker() {
  const frame = document.querySelector('.frame-viewport') as HTMLElement;
  vi.spyOn(frame, 'getBoundingClientRect').mockReturnValue({
    left: 0, top: 0, width: 640, height: 360, right: 640, bottom: 360, x: 0, y: 0, toJSON: () => ({}),
  });
  return (x: number, y: number) => {
    fireEvent.pointerDown(frame, { button: 0, pointerId: 1, clientX: x, clientY: y });
    fireEvent.pointerUp(frame, { button: 0, pointerId: 1, clientX: x, clientY: y });
  };
}

const manualSolves = () => calls.filter((c) => c.method === 'POST' && c.path === `/api/incidents/${ID}/calibration/solve`);

describe('drawing lines in a manual calibration', () => {
  it('draws a line with two clicks, fits it with the points, and removes it', async () => {
    const fit = (): ManualCalibration => ({
      status: 'insufficient_points',
      method: null,
      homography_image_to_pitch: null,
      homography_pitch_to_image: null,
      residuals: [],
      line_residuals: [
        { line_id: 'touchline_top', image_error_px: 1.25, rms_image_px: 1, inlier: true, leave_one_out_px: null },
      ],
      quality: null,
      warnings: ['Mark at least 4 points and lines in all; a drawn line counts like a point (1 so far).'],
      projected_markings: [],
      projected_landmarks: [],
    });
    mockApi({ status: { available: false, model: 'semantic_markings.pt', message: 'Model missing.' }, manual: fit });
    render(<CalibrationView />);
    await openIncident();
    fireEvent.click(await screen.findByRole('radio', { name: 'Draw lines' }));
    expect(screen.getByRole('combobox', { name: 'Line' })).toHaveValue('touchline_top');
    expect(screen.getByText(/Click two points along the top touchline/)).toBeInTheDocument();
    const click = frameClicker();
    click(100, 50);
    expect(screen.getByText(/Click the other end of the top touchline/)).toBeInTheDocument();
    click(400, 40);
    await waitFor(() =>
      expect(manualSolves().at(-1)?.body).toEqual({
        points: [],
        lines: [{ line_id: 'touchline_top', u1: 200, v1: 100, u2: 800, v2: 80 }],
      }),
    );
    // The next line not drawn yet is chosen.
    expect(screen.getByRole('combobox', { name: 'Line' })).toHaveValue('halfway_line');
    const lines = await screen.findByRole('table', { name: 'Drawn lines' });
    expect(within(lines).getByText('Top touchline')).toBeInTheDocument();
    expect(within(lines).getByText('1.3')).toBeInTheDocument();
    expect(document.querySelector('[data-testid="drawn-lines"] [data-line="touchline_top"]')).not.toBeNull();

    // Escape abandons a line half drawn.
    click(300, 300);
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.getByText(/Click two points along the halfway line/)).toBeInTheDocument();

    fireEvent.click(within(lines).getByRole('button', { name: 'Remove Top touchline' }));
    await waitFor(() => expect(manualSolves().at(-1)?.body).toEqual({ points: [] }));
    expect(screen.queryByRole('table', { name: 'Drawn lines' })).toBeNull();
  });

  it('corrects an automatic calibration with a drawn line, and saves it with the line', async () => {
    mockApi({
      solve: () =>
        automatic({
          line_corrections: [
            { line_id: 'touchline_top', u1: 200, v1: 100, u2: 800, v2: 80, image_error_px: 6.5, followed: false },
          ],
        }),
    });
    render(<CalibrationView />);
    await openIncident();
    await waitFor(() => expect(solves().length).toBe(1));
    fireEvent.click(await screen.findByRole('radio', { name: 'Draw lines' }));
    expect(screen.getByRole('radiogroup', { name: 'Correction tool' })).toBeInTheDocument();
    expect(screen.getByText(/Click two points along where the top touchline really runs/)).toBeInTheDocument();
    const click = frameClicker();
    click(100, 50);
    click(400, 40);
    await waitFor(() =>
      expect(solves().at(-1)?.body).toEqual({
        points: [],
        lines: [{ line_id: 'touchline_top', u1: 200, v1: 100, u2: 800, v2: 80 }],
      }),
    );
    // A correction stays selected, to be redrawn.
    expect(screen.getByRole('combobox', { name: 'Line' })).toHaveValue('touchline_top');
    const lines = await screen.findByRole('table', { name: 'Drawn lines' });
    expect(within(lines).getByText('Top touchline')).toBeInTheDocument();
    expect(within(lines).getByText('6.5')).toBeInTheDocument();
    expect(within(lines).getByText('not followed')).toBeInTheDocument();
    expect(document.querySelector('[data-line="touchline_top"].drawn-line--rejected')).not.toBeNull();

    const save = screen.getByRole('button', { name: 'Save calibration' });
    await waitFor(() => expect(save).toBeEnabled());
    fireEvent.click(save);
    await waitFor(() => expect(calls.some((c) => c.method === 'PUT')).toBe(true));
    expect(calls.find((c) => c.method === 'PUT')?.body).toEqual({
      method: 'automatic',
      points: [],
      lines: [{ line_id: 'touchline_top', u1: 200, v1: 100, u2: 800, v2: 80 }],
    });
    expect(await screen.findByText(/Saved the automatic calibration with 1 correction/)).toBeInTheDocument();
  });

  it('picks a line on the pitch diagram', async () => {
    mockApi({ status: { available: false, model: 'semantic_markings.pt', message: 'Model missing.' } });
    render(<CalibrationView />);
    await openIncident();
    fireEvent.click(await screen.findByRole('radio', { name: 'Draw lines' }));
    const halfway = document.querySelector('.pitch-diagram [data-line="halfway_line"]') as Element;
    fireEvent.click(halfway);
    expect(screen.getByRole('combobox', { name: 'Line' })).toHaveValue('halfway_line');
    expect(halfway.getAttribute('class')).toContain('pitch-diagram__straight--active');
  });
});

describe('line colours', () => {
  it('picks a colour from the frame, previews it, and saves it for the video', async () => {
    mockApi();
    render(<CalibrationView />);
    await openIncident();
    await screen.findByText('High confidence');
    const before = solves().length;
    const panel = screen.getByRole('region', { name: 'Line colours' });
    fireEvent.click(within(panel).getByRole('checkbox', { name: 'Only use lines of chosen colours' }));
    fireEvent.click(within(panel).getByRole('button', { name: 'Pick a line colour from the frame' }));
    frameClicker()(50, 25);
    await within(panel).findByText('#ffee00');
    const sample = calls.find((c) => c.path === `/api/incidents/${ID}/line-colours/sample`);
    expect(sample?.body).toEqual({ u: 100, v: 50 });
    // A pick is not a correction: nothing was placed.
    expect(solves().length).toBe(before);

    fireEvent.click(within(panel).getByRole('checkbox', { name: /Show the frame as the detectors see it/ }));
    await waitFor(() =>
      expect(document.querySelector('.frame-viewport img')?.getAttribute('src')).toBe(
        `/api/incidents/${ID}/line-colours/preview.jpg?colours=ffee00&tolerance=25`,
      ),
    );

    fireEvent.click(within(panel).getByRole('button', { name: 'Save for this video' }));
    await within(panel).findByText(/Saved for this video/);
    expect(calls.find((c) => c.method === 'PUT' && c.path === '/api/videos/vid_test/field-settings')?.body).toEqual({
      line_colours: { colours: ['#ffee00'], tolerance: 25 },
    });
    // The detectors now see other lines, so the frame is calibrated again.
    await waitFor(() => expect(solves().length).toBe(before + 1));
  });

  it('starts from the colours saved for the video', async () => {
    mockApi();
    fieldSettings = { line_colours: { colours: ['#1d3945'], tolerance: 30 }, updated_at: 'then' };
    render(<CalibrationView />);
    await openIncident();
    const panel = await screen.findByRole('region', { name: 'Line colours' });
    await within(panel).findByText('#1d3945');
    expect(within(panel).getByRole('checkbox', { name: 'Only use lines of chosen colours' })).toBeChecked();
    expect(within(panel).getByRole('button', { name: 'Save for this video' })).toBeDisabled();
  });
});

describe('pitch size in a manual calibration', () => {
  const sized = (): ManualCalibration => ({
    status: 'ok',
    method: 'least_squares',
    homography_image_to_pitch: H,
    homography_pitch_to_image: H,
    residuals: [],
    quality: {
      rating: 'good',
      point_count: 6,
      inlier_count: 6,
      rms_image_px: 1.2,
      max_image_px: 2.5,
      rms_pitch_m: 0.1,
      max_pitch_m: 0.2,
      coverage: 0.3,
      outlier_threshold_px: 6,
    },
    warnings: [],
    projected_markings: [],
    projected_landmarks: [],
    dimensions: { ...DIMS, width: 59.36 },
    size: {
      length_m: 105,
      width_m: 59.36,
      length_sd_m: null,
      width_sd_m: 0.2,
      length_measured: false,
      width_measured: true,
      length_fixed: false,
      width_fixed: false,
    },
  });

  it('says which of the sizes were measured', async () => {
    mockApi({ status: { available: false, model: 'semantic_markings.pt', message: 'Model missing.' }, manual: sized });
    render(<CalibrationView />);
    await openIncident();
    expect(await screen.findByTestId('pitch-size')).toHaveTextContent(
      '105.0 × 59.4 m: length not measured (105 m assumed), width measured (± 0.2 m)',
    );
  });

  it('saves a known size for the video and fits again', async () => {
    mockApi({ status: { available: false, model: 'semantic_markings.pt', message: 'Model missing.' }, manual: sized });
    render(<CalibrationView />);
    await openIncident();
    const panel = await screen.findByRole('region', { name: 'Pitch size' });
    fireEvent.change(within(panel).getByRole('spinbutton', { name: 'Width (m)' }), { target: { value: '30' } });
    expect(within(panel).getByRole('alert')).toHaveTextContent(/45–90 m wide/);
    expect(within(panel).getByRole('button', { name: 'Save for this video' })).toBeDisabled();
    fireEvent.change(within(panel).getByRole('spinbutton', { name: 'Width (m)' }), { target: { value: '64' } });
    const before = manualSolves().length;
    fireEvent.click(within(panel).getByRole('button', { name: 'Save for this video' }));
    await within(panel).findByText('Saved for this video.');
    expect(calls.find((c) => c.method === 'PUT' && c.path === '/api/videos/vid_test/field-settings')?.body).toEqual({
      pitch_length: null,
      pitch_width: 64,
    });
    await waitFor(() => expect(manualSolves().length).toBe(before + 1));
  });
});

describe('a calibration made for another pitch size', () => {
  it('warns when the saved automatic calibration was made for another pitch size', async () => {
    mockApi({ stored: record({ points: [] }) });
    fieldSettings = { line_colours: null, updated_at: 'then', pitch_width: 60 };
    render(<CalibrationView />);
    await openIncident();
    expect(await screen.findByTestId('outdated-size')).toHaveTextContent(/made for a 105\.0 × 68\.0 m pitch/);
  });
});

describe('a soccer pitch on a football field', () => {
  it('turns football mode on for the video and offers the football lines to draw', async () => {
    mockApi({ status: { available: false, model: 'semantic_markings.pt', message: 'Model missing.' } });
    render(<CalibrationView />);
    await openIncident();
    const panel = await screen.findByRole('region', { name: 'Football field' });
    expect(within(panel).queryByRole('combobox', { name: 'Football field' })).toBeNull();
    fireEvent.click(within(panel).getByRole('checkbox', { name: /painted on an American or Canadian football field/ }));
    await within(panel).findByRole('combobox', { name: 'Football field' });
    expect(calls.find((c) => c.method === 'PUT' && c.path === '/api/videos/vid_test/field-settings')?.body).toEqual({
      football: { standard: 'nfl' },
    });
    fireEvent.click(screen.getByRole('radio', { name: 'Draw lines' }));
    const picker = screen.getByRole('combobox', { name: 'Line' });
    await waitFor(() => expect(within(picker).getByRole('option', { name: 'Left 10 yard line' })).toBeInTheDocument());
    fireEvent.change(within(panel).getByRole('combobox', { name: 'Football field' }), { target: { value: 'canadian' } });
    await waitFor(() =>
      expect(calls.filter((c) => c.method === 'PUT').at(-1)?.body).toEqual({
        football: { standard: 'canadian' },
      }),
    );
  });
});
