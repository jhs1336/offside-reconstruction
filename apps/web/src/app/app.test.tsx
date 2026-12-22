import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { OffsideStatus } from '../offside/offside-api';
import { correctedStatus, offsideStatus } from '../test/offside';
import { App } from './App';

// No WebGL and no canvas in jsdom: the 3D is a list of who is in it.
vi.mock('./incident/World', () => ({
  PLANE_HEIGHT: 2.44,
  World: ({ scene, onPick }: { scene: { selection: { people: { key: string }[] } }; onPick: (key: string) => void }) => (
    <div aria-label="3D reconstruction">{scene.selection.people.map((p) => <button key={p.key} type="button" onClick={() => onPick(p.key)}>3D {p.key}</button>)}</div>
  ),
}));
vi.mock('./incident/silhouettes', () => ({ useSilhouettes: () => null, planeOf: () => null }));

const ID = `inc_${'a'.repeat(32)}`;
const DIMENSIONS = { length: 105, width: 68, penalty_area_depth: 16.5, penalty_area_width: 40.32, goal_area_depth: 5.5, goal_area_width: 18.32, goal_width: 7.32, penalty_spot_distance: 11, centre_circle_radius: 9.15 };
const H = [[10, 0, 0], [0, 10, 0], [0, 0, 1]];
const person = (key: string, team: 0 | 1, x: number, more = {}) => ({
  key, origin: 'detection', class_name: 'player', score: 0.9, team, team_source: 'automatic', automatic_team: team, team_uncertain: false,
  box: { x_min: 10 * x, y_min: 250, x_max: 10 * x + 30, y_max: 300 }, image: [10 * x + 15, 300], pitch_m: [x, 30], method: 'feet', placement_source: 'automatic', automatic_pitch_m: null, uncertainty_m: 0.2, ...more,
});

/** What the backend has; each test sets out from the parts it needs. */
let have: { calibration: boolean; detections: boolean; placement: string; bodies: 'none' | 'current' | 'stale'; offside: OffsideStatus };
let calls: string[];

const selection = () => ({
  schema_version: 1, dimensions: DIMENSIONS, camera: null, automatic_ball: null, line: null, settings: {}, warnings: [],
  kits: [{ team: 0, label: '', colour: '#253270', members: 2, fitted: 2 }, { team: 1, label: '', colour: '#ce3b2e', members: 2, fitted: 2 }],
  people: [person('det_000', 0, 60), person('det_001', 0, 88), person('det_002', 1, 88), person('det_003', 1, 85, { score: 0.5 })],
  ball: { origin: 'detection', detection_id: 'det_009', score: 0.8, image: [610, 290], height_m: 0.11, pitch_m: [61, 30], world_m: [61, 0.11, 30], source: 'automatic', reconstruction: null },
  attack: { team: 0, team_source: 'automatic', automatic_team: 0, team_reason: null, direction: 'right', direction_source: 'automatic', automatic_direction: 'right', direction_reason: null },
  members: [{ key: 'det_000', role: 'passer', source: 'automatic', automatic_role: 'passer', reason: null, depth_m: 45 }, { key: 'det_001', role: 'attacker', source: 'automatic', automatic_role: 'attacker', reason: null, depth_m: 17 }],
});
const selectionStatus = () =>
  have.calibration && have.detections
    ? { state: 'ready', reason: null, corrected_at: null, lost: 0, selection: selection(), inputs: { detections_created_at: 'd1', detections_corrected_at: null, teams_created_at: 't1', calibration_updated_at: 'c1', placement: have.placement, ground_positions_created_at: null } }
    : { state: 'unavailable', reason: 'Detect the people first.', corrected_at: null, lost: 0, selection: null, inputs: null };
const detection = () => ({ incident_id: ID, created_at: 'd1', result: { detections: [], detector: {}, warnings: [] } });
const scene = () => ({
  incident: { id: ID, video_file_name: 'match.mkv', frame_index: 312, time_s: 12.48, frame_width: 1280, frame_height: 720, selection_method: 'manual_frame_selection' },
  frame_url: '', selection: selection(), reprojection: null, components: [], checks: [], bodies: null, offside: have.offside,
  world: { dimensions: DIMENSIONS, camera: null, goals: [], approach: null, objects: [], warnings: [] },
});

function answer(method: string, url: string): [number, unknown] {
  const at = url.replace(`/api/incidents/${ID}`, '~').split('?')[0];
  if (method !== 'GET') {
    if (at === '~/open') return [409, { detail: 'gone' }];
    if (at === '~/detection') have.detections = true;
    if (at === '~/ground-positions') have.placement = 'ground_positions';
    if (at === '~/detection') return [200, detection()];
    if (at.startsWith('~/offside/')) have.offside = correctedStatus();
    return [200, selectionStatus()];
  }
  switch (at) {
    case '/api/incidents': return [200, [
      { id: ID, created_at: '2026-12-20T10:00:00Z', file_name: 'match.mkv', pts: 1, time_s: 12.48, frame_index: 312, note_preview: 'Through ball', point_count: 0 },
      { id: 'inc_other', created_at: '2026-12-21T10:00:00Z', file_name: 'cup.mkv', pts: 1, time_s: 61, frame_index: 1525, note_preview: '', point_count: 0 },
    ]];
    case '/api/scenes': return [200, [{ id: ID, calibration: true, detections: true, bodies: ['hybrid'] }]];
    case '~': return [200, {
      id: ID, created_at: '', selection_method: 'manual_frame_selection', video: { video_id: 'vid_1', file_name: 'match.mkv', source_path: 'C:/match.mkv' },
      timing: { pts: 1, time_s: 12.48, frame_index: 312 }, frame_image: { width: 1280, height: 720 }, annotations: { note: '', points: [] },
    }];
    case '~/calibration': return have.calibration ? [200, { incident_id: ID, method: 'automatic', updated_at: 'c1', dimensions: DIMENSIONS, points: [], homography_pitch_to_image: H, homography_image_to_pitch: H, lens_k: 0, fit: null, automatic: null, camera: null, validation: null }] : [404, { detail: 'none' }];
    case '~/detection': return have.detections ? [200, detection()] : [404, { detail: 'none' }];
    case '~/selection': return [200, selectionStatus()];
    case '~/teams': return [200, { state: 'current', record: null }];
    case '~/bodies': return [200, url.includes('hybrid') ? { state: have.bodies, approach: 'hybrid', record: null, reason: have.bodies === 'stale' ? 'The calibration changed since the bodies were made.' : null } : { state: 'none', approach: 'x', record: null, reason: null }];
    case '~/scene': return [200, { state: 'ready', reason: null, requested: 'auto', scene: scene(), stored_at: null, stored_current: null }];
    default: return at.endsWith('-track') || at.endsWith('-tracks') ? [200, { state: 'none', progress: null, error: null, record: null, stale: false }] : [404, { detail: 'not found' }];
  }
}

beforeEach(() => {
  have = { calibration: true, detections: true, placement: 'ground_positions', bodies: 'current', offside: offsideStatus() };
  calls = [];
  localStorage.clear();
  localStorage.setItem('offside.layout', JSON.stringify({ show: 'footage' }));
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} });
  vi.stubGlobal('fetch', vi.fn(async (input: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    calls.push(`${method} ${String(input).replace(`/api/incidents/${ID}`, '~')}`);
    const [status, body] = answer(method, String(input));
    return { ok: status < 400, status, statusText: '', json: async () => body };
  }));
  Element.prototype.scrollIntoView = () => undefined;
});
afterEach(() => {
  vi.unstubAllGlobals();
  location.hash = '';
});
function open(hash: string) {
  location.hash = hash;
  return render(<App />);
}
const right = () => screen.getByRole('complementary', { name: 'Details' });

describe('the incident list', () => {
  it('groups incidents by video, finds them, and opens one where it has got to', async () => {
    open('#/');
    await screen.findByText('Has an answer');
    expect(screen.getByRole('heading', { name: /^match/ })).toBeInTheDocument();
    expect(screen.getByText('Next: the pitch')).toBeInTheDocument();
    fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'through' } });
    expect(screen.queryByRole('heading', { name: /^cup/ })).not.toBeInTheDocument();
    fireEvent.click(screen.getByText('Through ball'));
    act(() => void window.dispatchEvent(new HashChangeEvent('hashchange')));
    await waitFor(() => expect(location.hash).toBe(`#/incident/${ID}/offside`));
  });
});

describe('the answer', () => {
  it('is given with its range, in names rather than keys', async () => {
    open(`#/incident/${ID}/offside`);
    await within(right()).findByText('Too close to tell');
    expect(right()).toHaveTextContent('8 cmbeyond the line');
    expect(right()).toHaveTextContent('±15 cm');
    expect(right()).toHaveTextContent('not a referee’s decision');
    expect(document.body.textContent).not.toMatch(/det_\d/);
  });
  it('shows a defender who is picked, and goes back to the attacker', async () => {
    open(`#/incident/${ID}/offside`);
    await within(right()).findByText('Too close to tell');
    fireEvent.click(screen.getByRole('button', { name: /Player 3 *Second-last/ }));
    expect(right()).toHaveTextContent('Second-last opponent');
    expect(right()).toHaveTextContent('16.60 m');
    fireEvent.click(screen.getByRole('button', { name: /Player 2/ }));
    expect(right()).toHaveTextContent('Too close to tell');
  });
  it('keeps its own beside a corrected one', async () => {
    open(`#/incident/${ID}/offside`);
    await within(right()).findByText('Too close to tell');
    expect(right()).not.toHaveTextContent('With your changes');
    fireEvent.click(within(right()).getByText('+10 cm'));
    await within(right()).findByText('With your changes');
    expect(calls).toContain('PUT ~/offside/boundary');
    expect(right()).toHaveTextContent('Without them+8 cm, ±15 cm');
    expect(right()).toHaveTextContent('With them−32 cm, ±15 cm');
  });
});

describe('the steps', () => {
  it('find everyone by themselves, once, then where they stand', async () => {
    have = { ...have, detections: false, placement: 'boxes', bodies: 'none' };
    open(`#/incident/${ID}/players`);
    await screen.findByRole('button', { name: /Player 4 *Check/ });
    await waitFor(() => expect(calls).toContain('POST ~/ground-positions'));
    expect(calls.filter((c) => c === 'POST ~/detection')).toHaveLength(1);
    expect(calls.filter((c) => c === 'POST ~/ground-positions')).toHaveLength(1);
    expect(screen.getByRole('button', { name: 'Offside' })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Continue to Teams' }));
    await waitFor(() => expect(location.hash).toBe(`#/incident/${ID}/teams`));
  });
  it('never open past what is there', async () => {
    have = { ...have, calibration: false, detections: false, bodies: 'none' };
    open(`#/incident/${ID}/offside`);
    await waitFor(() => expect(location.hash).toBe(`#/incident/${ID}/pitch`));
  });
  it('say when the bodies are out of date, and do not go on', async () => {
    have = { ...have, bodies: 'stale' };
    open(`#/incident/${ID}/bodies`);
    expect(await screen.findByText(/The pitch changed after the bodies were made/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Continue to Offside' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Rebuild in 3D' })).toBeEnabled();
  });
});
