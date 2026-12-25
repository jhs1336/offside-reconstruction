import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { OffsideStatus } from '../offside/offside-api';
import { attackerMargin, correctedStatus, offsideStatus, RESULT } from '../test/offside';
import { App } from './App';
import { DevDoor } from './dev/DevDoor';
import { closeDoor, watchDoor } from './dev/door';

// No WebGL and no canvas in jsdom: the 3D is a list of who is in it.
vi.mock('./incident/World', () => ({
  PLANE_HEIGHT: 2.44,
  World: ({ scene, onPick, fly }: { scene: { selection: { people: { key: string }[] } }; onPick: (key: string) => void; fly?: { onReady: () => void; onEnd: () => void } }) => fly ? (
    <div><button type="button" onClick={fly.onReady}>Take off</button><button type="button" onClick={fly.onEnd}>Land</button></div>
  ) : (
    <div aria-label="3D reconstruction">{scene.selection.people.map((p) => <button key={p.key} type="button" onClick={() => onPick(p.key)}>3D {p.key}</button>)}</div>
  ),
}));
vi.mock('./incident/photo', () => ({ photoOf: async () => ({ frame: { dispose() {} }, empty: { dispose() {} } }) }));
vi.mock('./incident/silhouettes', () => ({ useSilhouettes: () => null, planeOf: () => null }));

const ID = `inc_${'a'.repeat(32)}`;
const DIMENSIONS = { length: 105, width: 68, penalty_area_depth: 16.5, penalty_area_width: 40.32, goal_area_depth: 5.5, goal_area_width: 18.32, goal_width: 7.32, penalty_spot_distance: 11, centre_circle_radius: 9.15 };
/** High beside the pitch, looking straight across it. */
const CAMERA = {
  position_m: [50, 13, 98], rotation_world_to_camera: [[1, 0, 0], [0, -1, 0], [0, 0, -1]], forward: [0, 0, -1], up: [0, 1, 0], right: [1, 0, 0], target_m: null,
  focal_px: 1500, image_width: 1280, image_height: 720, lens_k: 0, fov_deg: [46, 27],
};
const H = [[10, 0, 0], [0, 10, 0], [0, 0, 1]];
const person = (key: string, team: 0 | 1, x: number, more = {}) => ({
  key, origin: 'detection', class_name: 'player', score: 0.9, team, team_source: 'automatic', automatic_team: team, team_uncertain: false,
  box: { x_min: 10 * x, y_min: 250, x_max: 10 * x + 30, y_max: 300 }, image: [10 * x + 15, 300], pitch_m: [x, 30], method: 'feet', placement_source: 'automatic', automatic_pitch_m: null, uncertainty_m: 0.2, ...more,
});

/** What the backend has; each test sets out from the parts it needs. */
let have: {
  calibration: boolean; detections: boolean; placement: string; bodies: 'none' | 'current' | 'stale'; built: number; offside: OffsideStatus;
  /** The video opens, and what has been made from it so far. */
  video: boolean; made: string[];
  /** The recording camera is known: the 3D can be flown into. */
  camera: boolean;
  /** Stages that are not simply there or missing. */
  stages: Partial<Record<string, { state?: string; reason?: string; warnings?: string[] }>>;
  /** det_003 is a referee to those who follow them, though this frame has a player. */
  referee: boolean;
  suggested: { scan_id: string; touch_id: string; frame_index: number; offset: number; confidence: number } | null;
};
let calls: string[];
const JOB = { id: 'job_1', kind: 'tracking', state: 'running', cancelling: false, stage: null, stage_id: null, stage_started_at: null, done: 0, total: 1, progress: null as object | null, first_progress: null, first_progress_at: null, error: null, result_url: '' };

const NEEDS: Record<string, string[]> = { places: ['camera', 'tracks'], bodies: ['people', 'pitch'] };
const pipeline = () => {
  const there: Record<string, boolean> = { pitch: have.calibration, people: have.detections, teams: have.detections, feet: have.placement === 'ground_positions', landmarks: true, bodies: have.bodies === 'current' };
  const done = (id: string) => there[id] ?? have.made.includes(id);
  return {
    incident_id: ID, suggested_moment: have.suggested,
    stages: ['moment', 'pitch', 'people', 'teams', 'feet', 'camera', 'tracks', 'places', 'ball', 'landmarks', 'bodies'].map((id) => ({
      id, state: done(id) ? 'done' : 'missing', reason: null, needs: (NEEDS[id] ?? []).filter((n) => !done(n)), people: [], made_at: done(id) ? `${id} made` : null, warnings: [], ...have.stages[id],
    })),
  };
};
/** A finished job of following something, or none yet. */
const followed = (id: string, record: object) => (have.made.includes(id)
  ? { state: 'done', progress: null, error: null, stale: false, record: { created_at: `${id} made`, request: {}, calibration_updated_at: 'c1', ...record } }
  : { state: 'none', progress: null, error: null, record: null, stale: false });
const make = (id: string) => {
  have.made.push(id);
};

const selection = () => ({
  schema_version: 1, dimensions: DIMENSIONS, camera: null, automatic_ball: null, line: null, settings: {}, warnings: [],
  kits: [{ team: 0, label: '', colour: '#253270', members: 2, fitted: 2 }, { team: 1, label: '', colour: '#ce3b2e', members: 2, fitted: 2 }],
  people: [person('det_000', 0, 60), person('det_001', 0, 88), person('det_002', 1, 88), person('det_003', 1, 85, { score: 0.5, ...(have.referee ? { class_name: role.class_name } : null) })],
  ball: { origin: 'detection', detection_id: 'det_009', score: 0.8, image: [610, 290], height_m: 0.11, pitch_m: [61, 30], world_m: [61, 0.11, 30], source: 'automatic', reconstruction: null },
  attack: { team: 0, team_source: 'automatic', automatic_team: 0, team_reason: null, direction: 'right', direction_source: 'automatic', automatic_direction: 'right', direction_reason: null },
  members: [{ key: 'det_000', role: 'passer', source: 'automatic', automatic_role: 'passer', reason: null, depth_m: 45 }, { key: 'det_001', role: 'attacker', source: 'automatic', automatic_role: 'attacker', reason: null, depth_m: 17 }],
});
const selectionStatus = () =>
  have.calibration && have.detections
    ? { state: 'ready', reason: null, corrected_at: null, lost: 0, selection: selection(), inputs: { detections_created_at: 'd1', detections_corrected_at: null, teams_created_at: 't1', calibration_updated_at: 'c1', placement: have.placement, ground_positions_created_at: null } }
    : { state: 'unavailable', reason: 'Detect the people first.', corrected_at: null, lost: 0, selection: null, inputs: null };
let role: { class_name: string; source: string };
const BOX = { x_min: 850, y_min: 250, x_max: 880, y_max: 300 };
const detection = () => ({ incident_id: ID, created_at: 'd1', result: { detections: have.referee ? [{ id: 'det_003', confidence: 0.5, box: BOX, ...role }] : [], detector: {}, warnings: [] } });
/** The corners and lines of the pitch, as far as these tests need them. */
const TEMPLATE = {
  dimensions: DIMENSIONS, markings: [], goal_landmarks: [],
  landmarks: [['top', 13.84], ['bottom', 54.16]].map(([edge, z]) => ({ id: `left_corner_${edge}`, name: `Left penalty area corner (${edge})`, group: 'Left penalty area', x: 16.5, z, lines: [], approximate: false })),
  lines: [{ id: 'goal_line_left', name: 'Left goal line', group: 'Lines', a: [0, 0], b: [0, 68], marking_id: 'goal_line_left' }],
};
const scene = () => ({
  incident: { id: ID, video_file_name: 'match.mkv', frame_index: 312, time_s: 12.48, frame_width: 1280, frame_height: 720, selection_method: 'manual_frame_selection' },
  frame_url: '', selection: selection(), reprojection: null, components: [], checks: [], bodies: null, offside: have.offside,
  world: { dimensions: DIMENSIONS, camera: have.camera ? CAMERA : null, goals: [], approach: null, objects: [], warnings: [] },
});

function answer(method: string, url: string, body: { parts?: string[] } = {}): [number, unknown] {
  const at = url.replace(`/api/incidents/${ID}`, '~').replace('/api/projects/prj_1', '^').split('?')[0];
  const job = { ...JOB, state: 'done' };
  const jobs: Record<string, [string, object]> = {
    '~/camera-track': ['camera', { track: { status: 'ok' } }],
    '~/player-tracks': ['tracks', { incident_frame_index: 312, result: { frames: [], observations: have.referee ? [{ track_id: 1, frame_index: 312, detection: { box: BOX } }] : [], tracks: [{ track_id: 1, observations: 150, class_votes: { referee: 80, player: 40 } }] } }],
    '~/ball-track': ['ball', { result: { fps: 25, points: [] } }],
  };
  const scan = (state: string) => ({ scan: { id: 'scan_1', state, progress: { stage_done: 0, stage_total: 0 } }, record: {}, touches: [], cuts: [] });
  if (method !== 'GET') {
    if (at === '~/detection/detections/det_003/role') role = method === 'DELETE' ? { class_name: 'player', source: 'automatic' } : { class_name: 'referee', source: 'corrected' };
    if (at === '~/detection/detections/det_003/role') return [200, detection()];
    if (at === '~/open') return have.video ? [200, { id: 'vid_1', status: 'ready', error: null, details: null }] : [409, { detail: 'gone' }];
    if (at === '^/tracking') body.parts!.forEach(make);
    if (at === '/api/videos/vid_1/pass-scans') make('moment');
    if (at === '/api/videos/vid_1/pass-scans') return [202, scan('done')];
    if (at === '/api/projects') return [200, { id: 'prj_1' }];
    if (at === '^/reconstruction') have = { ...have, bodies: 'current', built: have.built + 1, stages: {} };
    if (at === '^/detection') have.detections = true;
    if (at === '~/ground-positions') have.placement = 'ground_positions';
    if (at.startsWith('^/')) return [202, job];
    if (at.startsWith('~/offside/')) have.offside = correctedStatus();
    return [200, selectionStatus()];
  }
  if (jobs[at]) return [200, followed(...jobs[at])];
  switch (at) {
    case '/api/jobs': return [200, []];
    case '/api/dev/session': return [200, { open: true }];
    case '/api/calibration/template': return [200, TEMPLATE];
    case '~/pipeline': return [200, pipeline()];
    case '~/player-tracks/ground-positions': return [200, { state: 'current', reason: null, record: { incident_id: ID, created_at: 'places made', result: { positions: [], airborne: [{}] } } }];
    case '~/pose-landmarks': return [200, { state: 'current', record: null }];
    case '~/verify': return [200, { status: 'matches', messages: [] }];
    case '/api/videos/vid_1/frames': return [200, { pts: Array.from({ length: 700 }, (_, i) => i), time_base: { numerator: 1, denominator: 25 }, start_pts: 0 }];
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
    case '~/bodies': return [200, url.includes('hybrid') ? { state: have.bodies, approach: 'hybrid', record: have.bodies === 'none' ? null : { created_at: `bodies ${have.built}`, people: 'all', landmarks_created_at: 'l1', result: { approach: 'hybrid', people: [] } }, reason: have.bodies === 'stale' ? 'The calibration changed since the bodies were made.' : null } : { state: 'none', approach: 'x', record: null, reason: null }];
    case '~/scene': return [200, { state: 'ready', reason: null, requested: 'auto', scene: scene(), stored_at: null, stored_current: null }];
    default: return [404, { detail: 'not found' }];
  }
}

beforeEach(() => {
  have = { calibration: true, detections: true, placement: 'ground_positions', bodies: 'current', built: 1, offside: offsideStatus(), video: false, camera: false, made: ['moment', 'camera', 'tracks', 'places', 'ball'], stages: {}, suggested: null, referee: false };
  role = { class_name: 'player', source: 'automatic' };
  calls = [];
  localStorage.clear();
  localStorage.setItem('offside.layout', JSON.stringify({ show: 'footage' }));
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} });
  vi.stubGlobal('fetch', vi.fn(async (input: string, init?: RequestInit) => {
    const method = init?.method ?? 'GET';
    calls.push(`${method} ${String(input).replace(`/api/incidents/${ID}`, '~').replace('/api/projects/prj_1', '^')}${String(input).endsWith('/tracking') ? ` ${JSON.parse(String(init?.body)).parts}` : ''}`);
    const [status, body] = answer(method, String(input), typeof init?.body === 'string' ? JSON.parse(init.body) : undefined);
    return { ok: status < 400, status, statusText: '', json: async () => body };
  }));
  Element.prototype.scrollIntoView = () => undefined;
  // No pictures in jsdom: a frame of the video never finishes loading.
  HTMLImageElement.prototype.decode = () => new Promise(() => undefined);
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
    expect(right()).toHaveTextContent('Chance of being offside');
    expect(right()).not.toHaveTextContent('not a referee’s decision');
    expect(document.body.textContent).not.toMatch(/det_\d/);
  });
  it('is given in the Matchday view too', async () => {
    open(`#/incident/${ID}/offside`);
    await within(right()).findByText('Too close to tell');
    fireEvent.click(screen.getByRole('button', { name: 'Matchday view' }));
    const matchday = screen.getByRole('dialog', { name: 'Matchday view' });
    expect(matchday).toHaveTextContent('Too close to tell');
    expect(matchday).not.toHaveTextContent('not a referee’s decision');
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
    expect(calls.filter((c) => c === 'POST ^/detection')).toHaveLength(1);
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

describe('everything we can find out', () => {
  const started = () => calls.filter((c) => c.startsWith('POST ')).map((c) => c.slice(5)).filter((c) => /track|pass-scans|reconstruction/.test(c));
  it('is found by itself, each part after what helps it, and the bodies wait for it', async () => {
    have = { ...have, bodies: 'none', video: true, made: [] };
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    open(`#/incident/${ID}/bodies`);
    // Asked for at once, while nobody has been followed yet.
    fireEvent.click(await screen.findByRole('button', { name: 'Rebuild in 3D' }));
    await screen.findByRole('button', { name: 'Continue to Offside' });
    await waitFor(() => expect(have.bodies).toBe('current'));
    expect(started()).toEqual(['/api/videos/vid_1/pass-scans', '^/tracking camera', '^/tracking tracks', '^/tracking places', '^/tracking ball', '^/reconstruction']);
  });
  it('goes on with what does not need a part that did not work, and says why it did not', async () => {
    have = { ...have, bodies: 'none', video: true, made: ['moment'] };
    const real = fetch;
    vi.stubGlobal('fetch', vi.fn(async (input: string, init?: RequestInit) => {
      if (!String(init?.body).includes('"camera"')) return real(input, init);
      return { ok: true, status: 202, statusText: '', json: async () => ({ ...JOB, state: 'failed', error: 'No model here.' }) };
    }));
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    open(`#/incident/${ID}/players`);
    await waitFor(() => expect(have.made).toEqual(['moment', 'tracks', 'ball']));
    const bar = await screen.findByRole('region', { name: 'What is running' });
    await waitFor(() => expect(bar).toHaveTextContent('Following the camera did not work'));
    fireEvent.click(within(bar).getByRole('button'));
    expect(bar).toHaveTextContent('No model here.');
    expect(within(bar).getByRole('button', { name: 'Try again' })).toBeEnabled();
  });
  it('leaves a finished answer alone until it is asked to better it', async () => {
    have = { ...have, video: true, made: ['moment'], stages: {} };
    open(`#/incident/${ID}/offside`);
    fireEvent.click((await screen.findAllByRole('button', { name: 'Follow the play' }))[0]);
    await waitFor(() => expect(have.made).toEqual(['moment', 'camera', 'tracks', 'places', 'ball']));
    // Nobody turned out to be in the air: the bodies are as good as they were.
    await waitFor(() => expect(screen.queryByText(/Following|Working out/)).not.toBeInTheDocument());
    expect(screen.queryByRole('button', { name: 'Follow the play' })).not.toBeInTheDocument();
    expect(started()).toEqual(['^/tracking camera', '^/tracking tracks', '^/tracking places', '^/tracking ball']);
  });
  it('rebuilds bodies that were made before a jump was known', async () => {
    have = { ...have, video: true, stages: { bodies: { state: 'improvable', reason: 'det_001 is in the air, which was not known when the bodies were made.' } } };
    open(`#/incident/${ID}/offside`);
    expect(await screen.findByText(/^Player 2 is in the air/, { selector: '.stale p' })).toBeInTheDocument();
    fireEvent.click(screen.getAllByRole('button', { name: 'Rebuild in 3D' })[0]);
    await waitFor(() => expect(started()).toEqual(['^/reconstruction']));
    await waitFor(() => expect(screen.queryByText(/is in the air/)).not.toBeInTheDocument());
  });
  it('says when the ball was touched at another frame, before anything rests on it', async () => {
    have = { ...have, bodies: 'none', stages: { moment: { state: 'improvable', reason: 'The nearest touch of the ball is 3 frames earlier.' } }, suggested: { scan_id: 's', touch_id: 't', frame_index: 309, offset: -3, confidence: 0.9 } };
    open(`#/incident/${ID}/players`);
    expect(await screen.findByText(/3 frames earlier/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Moment, worth a look' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Mine is right' }));
    await waitFor(() => expect(screen.queryByText(/3 frames earlier/)).not.toBeInTheDocument());
  });
});

describe('something that runs', () => {
  /** One job that goes on until it is stopped, in place of the ones that are done at once. */
  let running: (typeof JOB & Record<string, unknown>) | null;
  const jobs = (more: object, listed = false) => {
    running = listed ? { ...JOB, ...more } : null;
    const real = fetch;
    const say = (body: unknown) => ({ ok: true, status: 200, statusText: '', json: async () => body });
    vi.stubGlobal('fetch', vi.fn(async (input: string, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/tracking') && init?.method === 'POST' && running === null) {
        calls.push(`POST ^/tracking ${JSON.parse(String(init.body)).parts}`);
        return say((running = { ...JOB, ...more }));
      }
      if (url.startsWith('/api/jobs?')) return say(running?.state === 'running' ? [running] : []);
      if (url === '/api/jobs/job_1/cancel') {
        calls.push('POST cancel');
        running = { ...running!, state: 'cancelled' };
        return say({ ...running, state: 'running', cancelling: true });
      }
      return url === '/api/jobs/job_1' ? say(running) : real(input, init);
    }));
  };
  const bar = () => screen.findByRole('region', { name: 'What is running' });
  const tracking = () => calls.filter((c) => c.startsWith('POST ^/tracking'));

  it('says how far it is, and once stopped starts nothing more until asked', async () => {
    have = { ...have, bodies: 'none', video: true, made: ['moment'] };
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    localStorage.setItem('offside.activity', 'true');
    jobs({ stage_id: 'camera', progress: { done: 1, total: 2, part: 'keyframes', share: null } });
    const page = open(`#/incident/${ID}/players`);
    const stop = await within(await bar()).findByRole('button', { name: 'Stop' });
    expect(await bar()).toHaveTextContent('Calibrating keyframes');
    expect(await bar()).toHaveTextContent(/about \d+ s left/);
    expect(within(await bar()).getByRole('progressbar')).toHaveValue(0.675);
    fireEvent.click(stop);
    expect(await within(await bar()).findByRole('button', { name: 'Stop' })).toBeDisabled();
    await waitFor(async () => expect(await bar()).toHaveTextContent('Nothing more starts by itself until you continue'), { timeout: 3000 });
    expect(await bar()).not.toHaveTextContent('did not work');
    expect(tracking()).toEqual(['POST ^/tracking camera']);
    // Still so when the page is opened again.
    page.unmount();
    open(`#/incident/${ID}/players`);
    fireEvent.click(await within(await bar()).findByRole('button', { name: 'Continue' }));
    await waitFor(() => expect(have.made).toEqual(['moment', 'camera', 'tracks', 'places', 'ball']));
  });

  it('is found again when the page is opened while the bodies are being made, and can be stopped', async () => {
    have = { ...have, video: true };
    jobs({ kind: 'reconstruction', stage: 'Rebuilding everyone in 3D', stage_id: 'bodies', result_url: '/x/bodies?approach=hybrid', progress: { done: 7, total: 14, part: 'bodies', share: 0.35 } }, true);
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 5 }));
    open(`#/incident/${ID}/bodies`);
    await within(right()).findByText('Rebuilding everyone in 3D');
    expect(right()).toHaveTextContent('Estimating the bodies');
    fireEvent.click(within(right()).getByRole('button', { name: 'Stop' }));
    await waitFor(() => expect(within(right()).queryByText('Rebuilding everyone in 3D')).not.toBeInTheDocument(), { timeout: 3000 });
    expect(calls).toContain('POST cancel');
    // Those made before are still there, and nothing went wrong.
    expect(right()).not.toHaveTextContent('The bodies were not made');
    expect(screen.getByRole('button', { name: 'Continue to Offside' })).toBeEnabled();
  });

  it('leaves the warnings the user can do something about with the answer, and no others', async () => {
    have = { ...have, stages: {
      teams: { warnings: ['The two kits found are much alike: perhaps only one team is in view.', "1 goalkeeper without a team: a goalkeeper's kit matches neither team, so set it by hand."] },
      pitch: { warnings: ['Some of the markings the network recognised do not line up with the fit.'] },
    } };
    open(`#/incident/${ID}/offside`);
    fireEvent.click(await within(right()).findByText('Warnings'));
    expect(right()).toHaveTextContent('Teams: The two kits look much alike. Check who is in which team.');
    expect(right()).not.toHaveTextContent(/markings|goalkeeper without/);
  });
});

it('draws the distance of everyone it could be about on the footage, until told not to', async () => {
  vi.stubGlobal('ResizeObserver', class {
    tell: (entries: object[]) => void;
    constructor(tell: (entries: object[]) => void) { this.tell = tell; }
    observe() { this.tell([{ contentRect: { width: 1000, height: 700 } }]); }
    disconnect() {}
  });
  const other = attackerMargin('det_000', -4.2, { classification: 'onside_position' });
  const { point } = other.leading;
  // Standing elsewhere across the pitch.
  const moved = { ...other, leading: { ...other.leading, point: { ...point, world_m: [point.world_m[0], 1.7, 10] as const } } };
  have = { ...have, camera: true, offside: offsideStatus({ result: { ...RESULT, attackers: [RESULT.attackers[0], moved] } }) };
  localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 5, skippedBodies: true }));
  localStorage.setItem('offside.layout', JSON.stringify({ show: 'both' }));
  const page = open(`#/incident/${ID}/offside`);
  await within(right()).findByText('Too close to tell');
  const drawn = () => [...page.container.querySelectorAll('.distance')].map((e) => e.textContent);
  await waitFor(() => expect(drawn()).toEqual(['8 cm', '4.2 m']));
  fireEvent.click(screen.getAllByRole('button', { name: 'What to show' })[0]);
  fireEvent.click(screen.getByRole('checkbox', { name: 'Other attackers’ distances' }));
  expect(drawn()).toEqual(['8 cm']);
});

describe('the flight from the footage into the 3D', () => {
  const flying = () => screen.queryByRole('region', { name: 'Flying into the 3D' });
  const flights = () => JSON.parse(localStorage.getItem(`offside.progress.${ID}`)!).flights;
  it('comes by itself for the first line, and once skipped does not come again', async () => {
    have = { ...have, bodies: 'none', camera: true };
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    open(`#/incident/${ID}/bodies`);
    fireEvent.click(await screen.findByRole('button', { name: 'Go on without them' }));
    await waitFor(() => expect(location.hash).toBe(`#/incident/${ID}/offside`));
    act(() => void window.dispatchEvent(new HashChangeEvent('hashchange')));
    fireEvent.click(await screen.findByRole('button', { name: 'Take off' }));
    expect(flights()).toEqual([]);
    fireEvent.click(screen.getByRole('button', { name: 'Skip' }));
    await waitFor(() => expect(flying()).not.toBeInTheDocument());
  });
  it('is still to come when the first bodies are made, and so is the one for the line', async () => {
    have = { ...have, bodies: 'none', camera: true, video: true };
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    open(`#/incident/${ID}/bodies`);
    fireEvent.click(await screen.findByRole('button', { name: 'Rebuild in 3D' }));
    await waitFor(() => expect(have.bodies).toBe('current'));
    expect(flights()).toEqual(['bodies', 'offside']);
  });
  it('can be asked for with only the footage on screen, and then shows the 3D it lands in', async () => {
    vi.stubGlobal('ResizeObserver', class {
      tell: (entries: object[]) => void;
      constructor(tell: (entries: object[]) => void) { this.tell = tell; }
      observe() { this.tell([{ contentRect: { width: 1000, height: 700 } }]); }
      disconnect() {}
    });
    have = { ...have, camera: true };
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 5, skippedBodies: true }));
    open(`#/incident/${ID}/offside`);
    const button = await screen.findByRole('button', { name: 'Fly in from the footage' });
    await waitFor(() => expect(button).toBeEnabled());
    fireEvent.click(button);
    fireEvent.click(await screen.findByRole('button', { name: 'Take off' }));
    expect(JSON.parse(localStorage.getItem('offside.layout')!).show).toBe('both');
    fireEvent.click(screen.getByRole('button', { name: 'Land' }));
    await waitFor(() => expect(flying()).not.toBeInTheDocument());
    // Now in the 3D's own title bar, and only there.
    expect(screen.getAllByRole('button', { name: 'Fly in from the footage' })).toHaveLength(1);
  });
  it('does not come over an incident that was finished before', async () => {
    have = { ...have, camera: true };
    open(`#/incident/${ID}/offside`);
    await within(right()).findByText('Too close to tell');
    expect(flying()).not.toBeInTheDocument();
  });
});

describe('referees', () => {
  it('taken for a player are marked once the seconds around show them, and stay as the user puts them back', async () => {
    have = { ...have, bodies: 'none', referee: true };
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    const page = open(`#/incident/${ID}/players`);
    fireEvent.click(await screen.findByRole('button', { name: /^REF *Referee/ }));
    expect(calls.filter((c) => c.endsWith('/role'))).toEqual(['PUT ~/detection/detections/det_003/role']);
    expect(right()).toHaveTextContent('This frame alone took them for a player.');
    fireEvent.click(screen.getByRole('button', { name: 'Undo your choice: This is a' }));
    await screen.findByRole('button', { name: /Player 4/ });
    page.unmount();
    open(`#/incident/${ID}/players`);
    await screen.findByRole('button', { name: /Player 4/ });
    await waitFor(() => expect(calls.filter((c) => c === 'GET ~/teams').length).toBeGreaterThan(1));
    expect(calls.filter((c) => c.startsWith('PUT') && c.endsWith('/role'))).toHaveLength(1);
  });
  it('are marked before the bodies are made, however early those were asked for', async () => {
    have = { ...have, bodies: 'none', video: true, made: ['moment'], referee: true };
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    open(`#/incident/${ID}/bodies`);
    fireEvent.click(await screen.findByRole('button', { name: 'Rebuild in 3D' }));
    await waitFor(() => expect(have.bodies).toBe('current'));
    const order = ['POST ^/tracking tracks', 'PUT ~/detection/detections/det_003/role', 'POST ^/reconstruction'];
    expect(calls.filter((c) => order.includes(c))).toEqual(order);
  });
  it('are only pointed out in a finished incident', async () => {
    have = { ...have, referee: true };
    open(`#/incident/${ID}/players`);
    fireEvent.click(await screen.findByRole('button', { name: /Player 4 *Referee\?/ }));
    expect(calls.filter((c) => c.endsWith('/role'))).toEqual([]);
    fireEvent.click(within(right()).getByRole('button', { name: 'Mark as the referee' }));
    await screen.findByRole('button', { name: /^REF *Referee/ });
  });
});

/** Room for the footage and what is written over it: jsdom has no sizes. */
const withRoom = () => vi.stubGlobal('ResizeObserver', class {
  tell: (entries: object[]) => void;
  constructor(tell: (entries: object[]) => void) { this.tell = tell; }
  observe() { this.tell([{ contentRect: { width: 1000, height: 700 } }]); }
  disconnect() {}
});

describe('people', () => {
  const tag = (page: ReturnType<typeof open>, name: string) => page.container.querySelector(`.tag[aria-label="${name}"]`);
  it('have their number once on the footage, also when they are pointed at', async () => {
    withRoom();
    const page = open(`#/incident/${ID}/teams`);
    const row = await screen.findByRole('button', { name: /^4 *Player 4/ });
    await waitFor(() => expect(tag(page, 'Player 4')).toHaveTextContent(/^4$/));
    fireEvent.pointerEnter(row);
    expect(tag(page, 'Player 4')).toHaveTextContent(/^Player 4$/);
    // A name of the user's does not say the number.
    fireEvent.click(row);
    fireEvent.change(within(right()).getByRole('textbox', { name: 'Name' }), { target: { value: 'Silva' } });
    expect(tag(page, 'Silva')).toHaveTextContent(/^4Silva$/);
  });
  it('have their part in the attack beside them in Teams, the attackers too', async () => {
    open(`#/incident/${ID}/teams`);
    expect(await screen.findByRole('button', { name: /Player 1 *Passer$/ })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Player 2 *Attacker$/ })).toBeInTheDocument();
  });
});

it('draws skeletons over the footage until bodies are chosen, whatever was kept before there was that choice', async () => {
  withRoom();
  localStorage.setItem('offside.display', JSON.stringify({ bodies: true }));
  open(`#/incident/${ID}/bodies`);
  expect(await screen.findByRole('button', { name: 'Skeletons' })).toHaveAttribute('aria-pressed', 'true');
  fireEvent.click(screen.getByRole('button', { name: 'Bodies', pressed: false }));
  expect(screen.getByRole('button', { name: 'Skeletons' })).toHaveAttribute('aria-pressed', 'false');
});

it('leaves the footage of the Bodies step bare when nothing is to be drawn, but names whoever is pointed at', async () => {
  withRoom();
  const page = open(`#/incident/${ID}/bodies`);
  const tags = () => [...page.container.querySelectorAll('.picture .tag')].map((t) => t.textContent);
  const none = await screen.findByRole('button', { name: 'None' });
  await waitFor(() => expect(tags()).toHaveLength(4));
  fireEvent.click(none);
  expect(tags()).toEqual([]);
  fireEvent.pointerEnter(screen.getByRole('button', { name: /Player 4/ }));
  expect(tags()).toEqual(['Player 4']);
});

describe('the pitch', () => {
  it('is drawn on the footage until it is hidden, and then only what is pointed at', async () => {
    withRoom();
    const page = open(`#/incident/${ID}/pitch`);
    const drawn = () => page.container.querySelectorAll('.picture svg svg g g').length;
    const hide = await screen.findByRole('button', { name: 'Hide the lines and points' });
    await waitFor(() => expect(drawn()).toBeGreaterThan(5));
    const all = drawn();
    fireEvent.click(hide);
    expect(drawn()).toBe(0);
    const pick = screen.getByRole('combobox', { name: 'Pick a line or corner by name' });
    fireEvent.change(pick, { target: { value: 'left_corner_top' } });
    expect(drawn()).toBe(0);
    fireEvent.click(screen.getByRole('button', { name: 'Show the lines and points' }));
    expect(drawn()).toBe(all);
  });
  it('is marked by picking a corner or a line first, here by its name', async () => {
    open(`#/incident/${ID}/pitch`);
    const pick = await screen.findByRole('combobox', { name: 'Pick a line or corner by name' });
    await within(pick).findByRole('option', { name: 'Left penalty area corner, far' });
    fireEvent.change(pick, { target: { value: 'left_corner_top' } });
    expect(right()).toHaveTextContent('Left penalty area corner, farNow place it on the footage.');
    fireEvent.change(pick, { target: { value: 'left_corner_bottom' } });
    expect(right()).toHaveTextContent('Left penalty area corner, nearNow place it on the footage.');
    fireEvent.change(pick, { target: { value: 'goal_line_left' } });
    expect(right()).toHaveTextContent('Left goal lineNow place it on the footage.');
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(right()).toHaveTextContent('Click a corner or a line, then place it on the footage.');
  });
});

describe('what is running', () => {
  it('opens into everything that runs and follows, and says whether to wait', async () => {
    have = { ...have, bodies: 'none', video: true, made: ['moment'] };
    // The camera is never done, so that what comes after it stays lined up.
    const real = fetch;
    vi.stubGlobal('fetch', vi.fn((input: string, init?: RequestInit) => (init?.method === 'POST' && String(input).endsWith('/tracking') ? new Promise(() => undefined) : real(input, init))));
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    open(`#/incident/${ID}/players`);
    const bar = await screen.findByRole('region', { name: 'What is running' });
    await waitFor(() => expect(bar).toHaveTextContent(/^Following the camera ?about 1 min left, 3 after this/));
    fireEvent.click(within(bar).getByRole('button'));
    expect(bar).toHaveTextContent('No need to wait here');
    expect(within(bar).getAllByRole('listitem').map((l) => (l.querySelector('p') ?? l).firstChild!.textContent)).toEqual(['Following the camera', 'Following the players', 'Working out where everyone ran', 'Following the ball']);
    expect(bar).toHaveTextContent('the rest starts when you come back');
  });
});

describe('the developer tools', () => {
  it('open under the incident at its own address, and follow the app and lead it', async () => {
    location.hash = `#/incident/${ID}/offside/dev`;
    const leave = watchDoor();
    render(<DevDoor><App /></DevDoor>);
    try {
      expect(location.hash).toBe(`#/incident/${ID}/offside`);
      await within(right()).findByText('Too close to tell');
      const tools = await screen.findByRole('region', { name: 'Developer tools' }, { timeout: 10_000 });
      const table = await within(tools).findByRole('table', { name: 'Every opponent' });
      // Whoever is picked there is picked in the app.
      fireEvent.click(within(table).getByRole('button', { name: 'Player 3' }));
      expect(right()).toHaveTextContent('Second-last opponent');
      // Another step in the app, another set of measurements.
      fireEvent.click(screen.getByRole('button', { name: /^Teams/ }));
      act(() => void window.dispatchEvent(new HashChangeEvent('hashchange')));
      expect(await within(tools).findByRole('table', { name: 'Why each has their part' })).toBeInTheDocument();
      expect(within(tools).queryByRole('table', { name: 'Every opponent' })).toBeNull();
      // A layer is drawn on the app's own footage.
      fireEvent.click(within(tools).getByRole('tab', { name: 'Layers' }));
      expect(within(tools).getByRole('checkbox', { name: 'Masks' })).not.toBeChecked();
      fireEvent.click(within(tools).getByRole('checkbox', { name: 'Masks' }));
      expect(within(tools).getByRole('checkbox', { name: 'Masks' })).toBeChecked();
    } finally {
      act(() => closeDoor(true));
      leave();
    }
    expect(screen.queryByRole('region', { name: 'Developer tools' })).toBeNull();
    expect(right()).toBeInTheDocument();
  });

  it('leave the app as it is where nobody asked for them', async () => {
    const leave = watchDoor();
    render(<DevDoor><App /></DevDoor>);
    await screen.findByText('Has an answer');
    fireEvent.keyDown(document.body, { key: 'D', code: 'KeyD', ctrlKey: true, altKey: true, shiftKey: true });
    await act(async () => undefined);
    expect(calls.filter((c) => c.includes('/api/dev'))).toEqual([]);
    expect(screen.queryByRole('region', { name: 'Developer tools' })).toBeNull();
    leave();
  });
});
