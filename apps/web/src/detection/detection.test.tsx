import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { Detection, DetectionRecord, DetectionStatus, DetectorInfo } from './detection-api';
import { isShown, kitGroupLabel, maskPath, personAt, runnerUp, thresholdFor } from './detection';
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

  it('finds the person under a click: shown before faint, then the smallest box, never the ball', () => {
    const big = { ...det('big', 'player', 0.9, 100), box: { x_min: 90, y_min: 90, x_max: 140, y_max: 200 } };
    const small = det('small', 'referee', 0.3, 100);
    const ball = { ...det('ball', 'ball', 0.9, 100), box: { x_min: 105, y_min: 120, x_max: 110, y_max: 125 } };
    const all = [big, small, ball];
    expect(personAt(all, { x: 107, y: 122 }, new Set(['big', 'small', 'ball']))?.id).toBe('small');
    expect(personAt(all, { x: 107, y: 122 }, new Set(['big']))?.id).toBe('big');
    expect(personAt(all, { x: 135, y: 190 }, new Set())?.id).toBe('big');
    expect(personAt(all, { x: 500, y: 500 }, new Set())).toBeNull();
  });

  it('always shows a role the user set', () => {
    const faint = { ...det('d', 'referee', 0.2, 0), source: 'corrected' as const, automatic_class: 'player' as const };
    expect(isShown(faint, DETECTOR, true, 0.9)).toBe(true);
  });

  it('names kit groups by letter', () => {
    expect(kitGroupLabel(0)).toBe('A');
    expect(kitGroupLabel(1)).toBe('B');
    expect(kitGroupLabel(null)).toBe('–');
    expect(kitGroupLabel(undefined)).toBe('–');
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
let bodies: unknown[] = [];

function withRole(rec: DetectionRecord, id: string, role: Detection['class_name'] | null): DetectionRecord {
  return {
    ...rec,
    result: {
      ...rec.result,
      detections: rec.result.detections.map((d) => {
        if (d.id !== id) return d;
        if (role === null) return { ...d, class_name: d.automatic_class ?? d.class_name, source: 'automatic', automatic_class: null };
        return { ...d, class_name: role, source: 'corrected', automatic_class: d.automatic_class ?? d.class_name };
      }),
    },
  };
}

function mockApi(stored: DetectionRecord | null, status?: Partial<DetectionStatus>) {
  calls = [];
  bodies = [];
  let current = stored;
  const reply = (body: unknown, code = 200) => ({ ok: code < 400, status: code, statusText: '', json: async () => body });
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: string, init?: RequestInit) => {
      const key = `${init?.method ?? 'GET'} ${String(input).split('?')[0]}`;
      calls.push(key);
      const role = /^(PUT|DELETE) \/api\/incidents\/[^/]+\/detection\/detections\/([^/]+)\/role$/.exec(key);
      if (role && current) {
        const body = init?.body ? (JSON.parse(String(init.body)) as { class_name: Detection['class_name'] }) : null;
        bodies.push(body);
        current = withRole(current, decodeURIComponent(role[2]), body?.class_name ?? null);
        return reply(current);
      }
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

  it('explains the kit check and marks the roles it changed', async () => {
    const stored = record();
    const [first, ...rest] = stored.result.detections;
    const resolved: DetectionRecord = {
      ...stored,
      result: {
        ...stored.result,
        schema_version: 2,
        detections: [
          {
            ...first,
            class_name: 'referee',
            network_class: 'player',
            role_rule: 'odd_kit',
            kit_group: null,
            merged_duplicates: 1,
          },
          ...rest.map((d) => ({ ...d, kit_group: 0 })),
        ],
        kit_check: { people: 3, context: 3, kit_groups: 1, changed: 1, rules: ['team_kit', 'odd_kit'] },
      },
    };
    mockApi(resolved);
    render(<DetectionView />);
    await openIncident();
    const note = await screen.findByRole('note', { name: 'Kit check' });
    expect(note).toHaveTextContent('1 of 3 changed');
    expect(note).toHaveTextContent('1 team kit found');
    const table = screen.getByRole('table');
    expect(within(table).getByText(/network: player; kit matches neither team/)).toBeInTheDocument();
    expect(within(table).getByText(/\+1 merged/)).toBeInTheDocument();
  });

  it('changes a role with a click on the person and a click on the role, and can undo it', async () => {
    mockApi(record());
    render(<DetectionView />);
    await openIncident();
    await screen.findByRole('button', { name: 'Detect again' });
    const frame = document.querySelector('.frame-viewport') as HTMLElement;
    // The 1280x720 frame drawn at 640x360: source pixel = 2 x screen pixel.
    vi.spyOn(frame, 'getBoundingClientRect').mockReturnValue({
      left: 0, top: 0, width: 640, height: 360, right: 640, bottom: 360, x: 0, y: 0, toJSON: () => ({}),
    });
    const click = (x: number, y: number) => {
      fireEvent.pointerDown(frame, { button: 0, pointerId: 1, clientX: x, clientY: y });
      fireEvent.pointerUp(frame, { button: 0, pointerId: 1, clientX: x, clientY: y });
    };
    // det_000 is the player whose box spans x 100-120, y 100-160.
    click(55, 65);
    const menu = await screen.findByRole('dialog', { name: 'Role of det_000' });
    expect(within(menu).getByRole('button', { name: /Player/ })).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(within(menu).getByRole('button', { name: /Referee/ }));
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());
    expect(calls).toContain(`PUT /api/incidents/${ID}/detection/detections/det_000/role`);
    expect(bodies.at(-1)).toEqual({ class_name: 'referee' });
    const table = screen.getByRole('table');
    expect(within(table).getByText(/set by you; was player/)).toBeInTheDocument();

    // Open it again and go back to the automatic role.
    click(55, 65);
    const again = await screen.findByRole('dialog', { name: 'Role of det_000' });
    expect(within(again).getByText(/Set by you \(was Player\)/)).toBeInTheDocument();
    fireEvent.click(within(again).getByRole('button', { name: 'Back to automatic' }));
    await waitFor(() => expect(within(table).queryByText(/set by you/)).toBeNull());
    expect(calls).toContain(`DELETE /api/incidents/${ID}/detection/detections/det_000/role`);

    // Clicking where nobody was detected opens nothing; Escape closes the menu.
    click(600, 300);
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it('lets a faintly detected person be given a role, which then shows them', async () => {
    mockApi(record());
    render(<DetectionView />);
    await openIncident();
    await screen.findByRole('button', { name: 'Detect again' });
    expect(await screen.findAllByTestId('detection-box')).toHaveLength(3);
    const frame = document.querySelector('.frame-viewport') as HTMLElement;
    vi.spyOn(frame, 'getBoundingClientRect').mockReturnValue({
      left: 0, top: 0, width: 640, height: 360, right: 640, bottom: 360, x: 0, y: 0, toJSON: () => ({}),
    });
    // det_003 (player 0.30) is under its 0.50 threshold, at x 700-720.
    fireEvent.pointerDown(frame, { button: 0, pointerId: 1, clientX: 355, clientY: 65 });
    fireEvent.pointerUp(frame, { button: 0, pointerId: 1, clientX: 355, clientY: 65 });
    const menu = await screen.findByRole('dialog', { name: 'Role of det_003' });
    expect(within(menu).getByText(/low score/)).toBeInTheDocument();
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('dialog')).toBeNull();
    fireEvent.pointerDown(frame, { button: 0, pointerId: 1, clientX: 355, clientY: 65 });
    fireEvent.pointerUp(frame, { button: 0, pointerId: 1, clientX: 355, clientY: 65 });
    fireEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: /Referee/ }));
    await waitFor(() => expect(screen.getAllByTestId('detection-box')).toHaveLength(4));
  });

  it('shows why roles are missing with the pretrained model', async () => {
    mockApi(null, { model: 'pretrained', roles: false, message: 'People are found but not told apart.' });
    render(<DetectionView />);
    await openIncident();
    expect(await screen.findByText('People are found but not told apart.')).toBeInTheDocument();
  });
});
