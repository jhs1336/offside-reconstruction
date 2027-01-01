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
  stages: Partial<Record<string, { state?: string; reason?: string; warnings?: string[]; models_state?: string }>>;
  /** det_003 is a referee to those who follow them, though this frame has a player. */
  referee: boolean;
  /** What goes wrong, by request: the status and the body answered with. */
  fails: Record<string, [number, unknown]>;
  /** Nobody was found, and no camera was worked out from the pitch. */
  nobody: boolean; flat: boolean;
  /** Something outside the app asked for quick bodies. */
  quick: boolean;
  suggested: { scan_id: string; touch_id: string; frame_index: number; offset: number; confidence: number } | null;
};
let calls: string[];
/** What the backend has saved of the user's names and progress. */
/** The answers it has had, and the jobs that have run. */
let history: object[];
let ran: object[];
/** What the user decided, what projects are called, what is in the trash, and what older models made. */
let verdict: { verdict: object | null; now: object | null; changed: boolean };
/** How good each part is, as the backend judges it (null: it does not say). */
let quality: object | null;
/** What the user confirmed, by what (and whom) it is about. */
let confirmed: string[];
/** What of the pitch and its people is in doubt. */
let doubtful: { pitch: boolean; team: boolean };
let projects: { id: string; name: string; named: boolean; moment: { incident_id: string } }[];
let deleted: object[];
/** When the pitch was saved. */
let pitchAt: string;
/** Whom the pass was for, as the backend's selection has it. */
let receiver: object | null;
/** The scans of the video that are there already. */
let scanned: object | null;
let replaced: object[];
let workspace: { names: Record<string, string>; [key: string]: unknown } | null;
const JOB = { id: 'job_1', kind: 'tracking', state: 'running', cancelling: false, stage: null, stage_id: null, stage_started_at: null, done: 0, total: 1, progress: null as object | null, first_progress: null, first_progress_at: null, error: null, result_url: '' };

const RECEIVER = {
  key: 'det_001', source: 'automatic', automatic_key: 'det_001', probability: 0.91, sure: false, outcome: 'opponent', reached: 'det_003', nobody: 0.02, watched_s: 1.1,
  chances: [{ key: 'det_001', probability: 0.91, angle_deg: 3, miss_m: 0.4, reason: '' }],
};
const DECIDED = { key: 'det_001', margin_m: 0.08, range_m: 0.15, classification: 'indeterminate', line_goal_distance_m: 16.6 };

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
  schema_version: 1, dimensions: DIMENSIONS, camera: have.flat ? null : { position_m: CAMERA.position_m, rotation_world_to_camera: CAMERA.rotation_world_to_camera, focal_px: 1500, image_width: 1280, image_height: 720 }, automatic_ball: null, line: null, settings: {}, warnings: [], receiver,
  kits: [{ team: 0, label: '', colour: '#253270', members: 2, fitted: 2 }, { team: 1, label: '', colour: '#ce3b2e', members: 2, fitted: 2 }],
  ...(have.nobody ? { people: [], ball: null, members: [], attack: { team: null, team_source: 'automatic', automatic_team: null, team_reason: null, direction: null, direction_source: 'automatic', automatic_direction: null, direction_reason: null } } : everyone()),
});
const everyone = () => ({
  people: [person('det_000', 0, 60), person('det_001', 0, 88), person('det_002', 1, 88, { team_uncertain: doubtful.team, confirmed: confirmed.includes('person det_002') ? 'said' : null }), person('det_003', 1, 85, { score: 0.5, ...(have.referee ? { class_name: role.class_name } : null) })],
  ball: { origin: 'detection', detection_id: 'det_009', score: 0.8, image: [610, 290], height_m: 0.11, pitch_m: [61, 30], world_m: [61, 0.11, 30], source: 'automatic', reconstruction: null },
  attack: { team: 0, team_source: 'automatic', automatic_team: 0, team_reason: null, direction: 'right', direction_source: 'automatic', automatic_direction: 'right', direction_reason: null },
  members: [{ key: 'det_000', role: 'passer', source: 'automatic', automatic_role: 'passer', reason: null, depth_m: 45 }, { key: 'det_001', role: 'attacker', source: 'automatic', automatic_role: 'attacker', reason: null, depth_m: 17 }],
});
const selectionStatus = () =>
  have.calibration && have.detections
    ? { state: 'ready', reason: null, corrected_at: null, lost: 0, confirmed: Object.fromEntries(['pitch', 'everyone'].filter((w) => confirmed.includes(w)).map((w) => [w, 'said'])), selection: selection(), missing, inputs: { detections_created_at: peopleAt, detections_corrected_at: null, teams_created_at: 't1', calibration_updated_at: pitchAt, placement: have.placement, ground_positions_created_at: null } }
    : { state: 'unavailable', reason: 'Detect the people first.', corrected_at: null, lost: 0, selection: null, inputs: null };
let role: { class_name: string; source: string };
let missing: { id: string; detection_id: string | null }[] = [];
/** When the people the selection is of were found. */
let peopleAt = 'd1';
const absent = (detection_id: string | null = null) => ({ id: 'miss_7', kind: detection_id === null ? 'hidden' : 'faint', detection_id, class_name: 'player', box: BOX, image: [865, 300], pitch_m: [86, 30], uncertainty_m: 0.2, team: 1, chance: 0.9, before_frames: 1, after_frames: 2 });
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
  frame_url: '', selection: selection(), reprojection: null, components: [], checks: [], bodies: have.quick ? { approach: 'appearance', created_at: 'p1', mesh_url: '/preview.glb', count: 4, preview: true } : null, offside: have.offside,
  world: { dimensions: DIMENSIONS, camera: have.camera ? CAMERA : null, goals: [], approach: null, objects: [], warnings: [] },
});

function answer(method: string, url: string, body: { parts?: string[] } = {}): [number, unknown] {
  const at = url.replace(`/api/incidents/${ID}`, '~').replace('/api/projects/prj_1', '^').split('?')[0];
  const job = { ...JOB, state: 'done' };
  const wrong = have.fails[`${method} ${at}`];
  if (wrong) return wrong;
  const jobs: Record<string, [string, object]> = {
    '~/camera-track': ['camera', { track: { status: 'ok' } }],
    '~/player-tracks': ['tracks', { incident_frame_index: 312, result: { frames: [], observations: have.referee ? [{ track_id: 1, frame_index: 312, detection: { box: BOX } }] : [], tracks: [{ track_id: 1, observations: 150, class_votes: { referee: 80, player: 40 } }] } }],
    '~/ball-track': ['ball', { result: { fps: 25, points: [] } }],
  };
  const scan = (state: string) => ({ scan: { id: 'scan_1', state, progress: { stage_done: 0, stage_total: 0 } }, record: {}, touches: [], cuts: [] });
  if (method === 'PATCH' && at === '~/workspace') {
    const { names, ...rest } = body as { names?: Record<string, string> };
    workspace = { confirmed: 1, skipped_bodies: false, moment_kept: false, referees: [], flights: [], held: false, ...workspace, ...rest, names: { ...workspace?.names, ...names } };
    return [200, workspace];
  }
  if (at === '~/verdict' && method !== 'GET') {
    const { decision, note } = body as { decision?: string; note?: string };
    verdict = { verdict: method === 'DELETE' ? null : { decided_at: '2026-12-20T10:00:00Z', decision, note, answer: DECIDED }, now: null, changed: false };
    return [200, verdict];
  }
  if (at === '^' && method === 'PATCH') {
    const { name } = body as { name: string | null };
    projects = [{ id: 'prj_1', name: name ?? 'match.mkv, 12.48 s', named: name !== null, moment: { incident_id: ID } }];
    return [200, projects[0]];
  }
  if (at === '^/preview' && method === 'DELETE') {
    have.quick = false;
    return [200, {}];
  }
  if (at === '^' && method === 'DELETE') {
    deleted = [{ id: 'gone_1', incident_id: ID, name: 'match.mkv, 0:12.48', size_bytes: 35_000_000, deleted_at: '2026-12-20T10:00:00Z' }];
    return [200, deleted[0]];
  }
  if (at.startsWith('/api/projects/deleted/')) return [200, (deleted = [])];
  if (at.startsWith('~/offside/history/1/return')) {
    have.offside = offsideStatus();
    pitchAt = 'c2';
    return [200, { changed: ['pitch', 'selection'], lost: 1 }];
  }
  if (method !== 'GET') {
    if (at === '~/detection/detections/det_003/role') role = method === 'DELETE' ? { class_name: 'player', source: 'automatic' } : { class_name: 'referee', source: 'corrected' };
    if (at === '~/detection/detections/det_003/role') return [200, detection()];
    if (at === '~/open') return have.video ? [200, { id: 'vid_1', status: 'ready', error: null, details: scanned === null ? null : { width: 1280, height: 720, measured_frame_rate: 25, is_variable_frame_rate: false, warnings: [] } }] : [409, { detail: 'gone' }];
    if (at === '^/tracking') body.parts!.forEach(make);
    if (at === '/api/videos/vid_1/pass-scans') make('moment');
    if (at === '/api/videos/vid_1/pass-scans') return [202, scan('done')];
    if (at === '/api/projects') return [200, { id: 'prj_1' }];
    if (at === '^/reconstruction') have = { ...have, quick: false, bodies: 'current', built: have.built + 1, stages: {} };
    if (at === '^/detection') have.detections = true;
    if (at === '~/detection/by-hand') {
      have = { ...have, detections: true, nobody: true };
      return [200, detection()];
    }
    if (at === '~/selection/confirmed') {
      const { what, key } = body as { what: string; key: string | null };
      confirmed.push(key === null ? what : `${what} ${key}`);
    }
    if (at.startsWith('~/selection/confirmed/')) confirmed = [];
    if (at === '~/selection/missing/miss_7') missing = [];
    if (at === '~/ground-positions') have.placement = 'ground_positions';
    if (at.startsWith('^/')) return [202, job];
    if (at === '~/selection/receiver') receiver = method === 'DELETE' ? RECEIVER : { ...RECEIVER, key: (body as { key: string }).key, source: 'corrected' };
    if (at.startsWith('~/offside/')) have.offside = correctedStatus();
    return [200, selectionStatus()];
  }
  if (jobs[at]) return [200, followed(...jobs[at])];
  switch (at) {
    case '/api/jobs': return [200, url.includes('active=true') ? [] : ran];
    case '~/offside/history': return [200, history];
    case '~/verdict': return [200, verdict];
    case '~/quality': return quality === null ? [404, { detail: 'not found' }] : [200, quality];
    case '/api/projects': return [200, projects];
    case '/api/projects/deleted': return [200, deleted];
    case '/api/models/replaced': return [200, replaced];
    case '/api/dev/session': return [200, { open: true }];
    case '/api/calibration/template': return [200, TEMPLATE];
    case '/api/videos/vid_1/pass-scans': return [200, { scans: scanned === null ? [] : [(scanned as { scan: object }).scan] }];
    case '/api/videos/vid_1/pass-scans/scan_1': return [200, scanned];
    case '~/workspace': return [200, workspace];
    case '~/pipeline': return [200, pipeline()];
    case '~/player-tracks/ground-positions': return [200, { state: 'current', reason: null, record: { incident_id: ID, created_at: 'places made', result: { positions: [], airborne: [{}] } } }];
    case '~/pose-landmarks': return [200, { state: 'current', record: null }];
    case '~/verify': return [200, { status: 'matches', messages: [] }];
    case '/api/videos/vid_1/frames': return [200, { pts: Array.from({ length: 700 }, (_, i) => i), time_base: { numerator: 1, denominator: 25 }, start_pts: 0 }];
    case '/api/incidents': return [200, deleted.length > 0 ? [] : [
      { id: ID, created_at: '2026-12-20T10:00:00Z', file_name: 'match.mkv', pts: 1, time_s: 12.48, frame_index: 312, note_preview: 'Through ball', point_count: 0, name: projects[0]?.named ? projects[0].name : null, decision: (verdict.verdict as { decision?: string } | null)?.decision ?? null },
      { id: 'inc_other', created_at: '2026-12-21T10:00:00Z', file_name: 'cup.mkv', pts: 1, time_s: 61, frame_index: 1525, note_preview: '', point_count: 0 },
    ]];
    case '/api/scenes': return [200, [{ id: ID, calibration: true, detections: true, bodies: ['hybrid'] }]];
    case '~': return [200, {
      id: ID, created_at: '', selection_method: 'manual_frame_selection', video: { video_id: 'vid_1', file_name: 'match.mkv', source_path: 'C:/match.mkv', size_bytes: 38_400_000 },
      timing: { pts: 1, time_s: 12.48, frame_index: 312 }, frame_image: { width: 1280, height: 720 }, annotations: { note: '', points: [] },
    }];
    case '~/calibration': return have.calibration ? [200, { incident_id: ID, method: 'automatic', updated_at: pitchAt, dimensions: DIMENSIONS, points: [], homography_pitch_to_image: H, homography_image_to_pitch: H, lens_k: 0, fit: null, automatic: doubtful.pitch ? { confidence: 'low', hypothesis: 'track', quality: null, corrections: [], line_corrections: [], markings: [], warnings: [], ends: 'found', dimensions_measured: false, camera: null } : null, camera: null, validation: null }] : [404, { detail: 'none' }];
    case '~/detection': return have.detections ? [200, detection()] : [404, { detail: 'none' }];
    case '~/selection': return [200, selectionStatus()];
    case '~/teams': return [200, { state: 'current', record: null }];
    case '~/bodies': return [200, url.includes('appearance') && have.quick ? { state: 'current', approach: 'appearance', record: { created_at: 'p1', people: 'all', landmarks_created_at: 'l1', preview: true, result: { approach: 'appearance', people: [] } }, reason: null } : url.includes('hybrid') ? { state: have.bodies, approach: 'hybrid', record: have.bodies === 'none' ? null : { created_at: `bodies ${have.built}`, people: 'all', landmarks_created_at: 'l1', result: { approach: 'hybrid', people: [] } }, reason: have.bodies === 'stale' ? 'The calibration changed since the bodies were made.' : null } : { state: 'none', approach: 'x', record: null, reason: null }];
    case '~/scene': return [200, { state: 'ready', reason: null, requested: 'auto', scene: scene(), stored_at: null, stored_current: null }];
    default: return [404, { detail: 'not found' }];
  }
}

/** The camera is never done, so that what comes after it stays lined up. */
function neverFollowed() {
  const real = fetch;
  vi.stubGlobal('fetch', vi.fn((input: string, init?: RequestInit) => (init?.method === 'POST' && String(input).endsWith('/tracking') ? new Promise(() => undefined) : real(input, init))));
}
/** The pictures have a size, so that they are drawn. */
function seePictures() {
  vi.stubGlobal('ResizeObserver', class {
    tell: (entries: object[]) => void;
    constructor(tell: (entries: object[]) => void) { this.tell = tell; }
    observe() { this.tell([{ contentRect: { width: 1000, height: 700 } }]); }
    disconnect() {}
  });
}

beforeEach(() => {
  have = { calibration: true, detections: true, placement: 'ground_positions', bodies: 'current', built: 1, offside: offsideStatus(), video: false, camera: false, made: ['moment', 'camera', 'tracks', 'places', 'ball'], stages: {}, fails: {}, nobody: false, flat: false, quick: false, suggested: null, referee: false };
  role = { class_name: 'player', source: 'automatic' };
  calls = [];
  workspace = null;
  history = [];
  ran = [];
  verdict = { verdict: null, now: null, changed: false };
  pitchAt = 'c1';
  quality = null;
  confirmed = [];
  missing = [];
  peopleAt = 'd1';
  doubtful = { pitch: false, team: false };
  [receiver, scanned] = [null, null];
  [projects, deleted, replaced] = [[], [], []];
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
/** What there is to confirm, dropped open over the pictures. */
const asks = () => within(screen.getByRole('group', { name: 'To confirm' }));
const openAsks = async (left: number) => {
  fireEvent.click(await screen.findByRole('button', { name: `Confirm: ${left} to look at` }));
  return asks();
};
const asked = (text: string | RegExp) => within(asks().getByText(text).closest('li')!);
const press = async (find: () => HTMLElement) => {
  await waitFor(() => expect(find()).toBeEnabled());
  fireEvent.click(find());
};

describe('when something does not work', () => {
  const jobThat = (error: string): [number, unknown] => [202, { ...JOB, state: 'failed', error }];
  const about = (code: string, text: string, more = {}) => ({ code, key: null, withholds: 'all', text, ...more });
  /** The answer for det_001, 90 cm beyond the line, with something not settled. */
  const doubted = (...doubts: object[]) => offsideStatus({ result: { ...RESULT, attackers: [attackerMargin('det_001', 0.9, { doubts, chance_beyond: null } as object)] } });

  it('everyone can be placed by hand where nobody can be found', async () => {
    have = { ...have, detections: false, bodies: 'none', fails: { 'POST ^/detection': jobThat('No model here.') } };
    open(`#/incident/${ID}/players`);
    const left = await screen.findByRole('complementary', { name: 'Players' });
    expect(await within(left).findByText('No model here.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Continue to Teams' })).toBeDisabled();
    fireEvent.click(within(left).getByRole('button', { name: 'Place them by hand' }));
    fireEvent.click(await within(left).findByRole('button', { name: 'Add someone' }));
    expect(right()).toHaveAttribute('data-tool', 'add');
    expect(calls).toContain('POST ~/detection/by-hand');
    expect(screen.getByRole('button', { name: 'Continue to Teams' })).toBeEnabled();
    expect(within(left).getByText('Not found: place it')).toBeInTheDocument();
  });
  it('the pitch can be drawn by hand, or tried again, when finding it breaks', async () => {
    have = { ...have, calibration: false, detections: false, bodies: 'none', fails: { 'POST ~/calibration/automatic': [503, { detail: 'The model could not be loaded.' }], 'GET /api/calibration/automatic': [200, { available: true }] } };
    open(`#/incident/${ID}/pitch`);
    expect(await within(right()).findByText('The model could not be loaded.')).toBeInTheDocument();
    const asked = () => calls.filter((c) => c === 'POST ~/calibration/automatic').length;
    const before = asked();
    fireEvent.click(within(right()).getByRole('button', { name: 'Try again' }));
    await waitFor(() => expect(asked()).toBeGreaterThan(before));
    fireEvent.click(await within(right()).findByRole('button', { name: 'Place them by hand' }));
    expect(within(right()).getByRole('button', { name: 'Manual' })).toHaveAttribute('aria-pressed', 'true');
  });
  it('there is no verdict while something it depends on is open, and it is settled where it is said', async () => {
    have.offside = doubted(about('attack_contested', 'det_000 and det_002 are about as near the ball.', { key: 'det_000' }));
    open(`#/incident/${ID}/offside`);
    await within(right()).findByText('Not enough to tell');
    expect(right()).toHaveTextContent('90 cmbeyond the line'); // what was measured is still given
    expect(right()).not.toHaveTextContent('Chance of being offside');
    expect(right()).toHaveTextContent('Player 1 and Player 3 are about as near the ball.');
    fireEvent.click(within(right()).getByRole('button', { name: /^Red attacks$/ }));
    await waitFor(() => expect(calls).toContain('PUT ~/selection/attack/team'));
    await waitFor(() => expect(screen.getByRole('button', { name: 'Matchday view' })).toBeEnabled());
    fireEvent.click(screen.getByRole('button', { name: 'Matchday view' }));
    expect(screen.getByRole('dialog', { name: 'Matchday view' })).toHaveTextContent('Not enough to tell');
  });
  it('an answer too coarse to tell says what to better, and leads there', async () => {
    have.offside = doubted(about('too_coarse', 'The distance could be off by 1.5 m either way, mostly because det_001 is measured without a 3D body.', { key: 'det_001', source: 'pose_estimation' }));
    open(`#/incident/${ID}/offside`);
    await within(right()).findByText('Not enough to tell');
    expect(right()).toHaveTextContent('because Player 2 is measured without a 3D body.');
    fireEvent.click(within(right()).getByRole('button', { name: 'Go to Bodies' }));
    await waitFor(() => expect(location.hash).toBe(`#/incident/${ID}/bodies`));
  });
  it('says how far each part can be relied on, and what the reconstruction is weakest in', async () => {
    const stage = (name: string, score: number, text: string, matters = true) => ({ stage: name, score, level: score >= 75 ? 'good' : score >= 50 ? 'fair' : 'poor', matters, factors: [{ code: 'x', score: score / 100, basis: 'measured', text, key: null }] });
    quality = {
      incident_id: ID, about: 'det_001', verdict: 'limited', score: 37, level: 'poor',
      reasons: [{ stage: 'pitch', code: 'pitch', text: 'The pitch may be fitted to the wrong lines', key: null }],
      losses: [{ stage: 'pitch', share: 0.6, code: 'pitch', text: 'The pitch may be fitted to the wrong lines', key: null }, { stage: 'teams', share: 0.3, code: 'team', text: 'det_001 could be in the other team', key: 'det_001' }, { stage: 'feet', share: 0.1, code: 'error', text: 'It is not exact where det_001 stands', key: 'det_001' }],
      stages: [stage('pitch', 37, 'The lines fit badly'), stage('teams', 97, 'det_001 wears their team’s colours'), stage('tracks', 80, 'followed', false), stage('places', 60, 'det_001 is on the ground', false), { stage: 'ball', score: null, level: null, matters: true, factors: [] }],
    };
    open(`#/incident/${ID}/offside`);
    await waitFor(() => expect(right()).toHaveTextContent('Reconstruction quality37 of 100'));
    expect(right()).toHaveTextContent('What lowers it most: The pitch may be fitted to the wrong lines. Player 2 could be in the other team.');
    expect(within(right()).getByLabelText('37 of 100: The lines fit badly')).toHaveAttribute('data-level', 'poor');
    expect(within(right()).getByLabelText('97 of 100: Player 2 wears their team’s colours')).toBeInTheDocument();
    // Two of the backend's stages are one line here: the weaker counts. One that only helps is set back.
    expect(within(right()).getByLabelText('60 of 100: Player 2 is on the ground')).toHaveAttribute('data-aside', 'true');
    expect(calls.some((c) => c.startsWith('GET ~/quality?about=det_001'))).toBe(true);
  });
  const judged = (...checks: object[]) => ({ incident_id: ID, about: 'det_001', verdict: 'enough', score: 60, level: 'fair', reasons: [], losses: [], stages: [], checks });
  it('what the app doubts and the user can see is confirmed over the pictures, not in the side bar', async () => {
    quality = judged(
      { what: 'person', key: 'det_002', text: 'det_002 is a player in Team B.', narrows: false }, { what: 'unseen', key: null, text: 'Only the goalkeeper is out of the picture, nearer the goal.', narrows: false },
      { what: 'pitch', key: null, text: 'The drawn lines sit on the painted ones.', narrows: false }, { what: 'everyone', key: null, text: 'Every defending player in the picture is marked.', narrows: false },
    );
    open(`#/incident/${ID}/offside`);
    // Three at most, by name.
    await openAsks(3);
    expect(asks().queryByText(/Every defending player/)).not.toBeInTheDocument();
    expect(right()).not.toHaveTextContent('Player 3 is a player in Red.');
    await press(() => asked('Player 3 is a player in Red.').getByRole('button', { name: 'Confirm' }));
    await waitFor(() => expect(confirmed).toEqual(['person det_002']));
    // It can be taken back in the same place.
    await asks().findByText('Player 3, Red');
    await press(() => asked('Player 3, Red').getByRole('button', { name: 'Undo' }));
    await waitFor(() => expect(calls.some((c) => c.startsWith('DELETE ~/selection/confirmed/person'))).toBe(true));
    await press(() => asked('Only the goalkeeper is out of the picture, nearer the goal.').getByRole('button', { name: 'Confirm' }));
    await waitFor(() => expect(calls).toContain('PUT ~/selection/opponents-out-of-view'));
    await press(() => asked('The drawn lines sit on the painted ones.').getByRole('button', { name: 'Go to Pitch' }));
    await waitFor(() => expect(location.hash).toBe(`#/incident/${ID}/pitch`));
    expect(screen.queryByRole('group', { name: 'To confirm' })).not.toBeInTheDocument();
  });
  it('nothing is asked twice, nor about anyone else’s answer', async () => {
    quality = judged({ what: 'pitch', key: null, text: 'The drawn lines sit on the painted ones.', narrows: false });
    have.offside = offsideStatus({ result: { ...RESULT, attackers: [attackerMargin('det_001', 0.9, { classification: 'offside_position' })], doubts: [about('pitch_low', 'The pitch is uncertain.', { withholds: 'none' })] as never } });
    const { unmount } = open(`#/incident/${ID}/offside`);
    await waitFor(() => expect(right()).toHaveTextContent('Reconstruction quality60 of 100'));
    expect(screen.queryByRole('button', { name: /^Confirm: / })).not.toBeInTheDocument();
    fireEvent.click(within(right()).getByRole('button', { name: 'Confirm pitch' }));
    await waitFor(() => expect(confirmed).toEqual(['pitch']));
    unmount();
    have.offside = offsideStatus();
    quality = { ...judged({ what: 'pitch', key: null, text: 'The drawn lines sit on the painted ones.', narrows: false }), about: 'det_000' };
    open(`#/incident/${ID}/offside`);
    await waitFor(() => expect(right()).toHaveTextContent('Reconstruction quality60 of 100'));
    expect(screen.queryByRole('button', { name: /^Confirm: / })).not.toBeInTheDocument();
  });
  it('a pitch in doubt is confirmed in its step, and only there', async () => {
    doubtful.pitch = true;
    open(`#/incident/${ID}/pitch`);
    await waitFor(() => expect(within(right()).getByRole('button', { name: 'Confirm pitch' })).toBeEnabled());
    fireEvent.click(within(right()).getByRole('button', { name: 'Confirm pitch' }));
    expect(await within(right()).findByText('Confirmed by you')).toBeInTheDocument();
    expect(calls).not.toContain('PUT ~/calibration'); // it was saved already
    await waitFor(() => expect(within(right()).getByRole('button', { name: 'Undo confirmation' })).toBeEnabled());
    fireEvent.click(within(right()).getByRole('button', { name: 'Undo confirmation' }));
    expect(await within(right()).findByRole('button', { name: 'Confirm pitch' })).toBeInTheDocument();
    // Going on without a word confirms nothing.
    const said = [...confirmed];
    fireEvent.click(screen.getByRole('button', { name: 'Continue to Players' }));
    await waitFor(() => expect(location.hash).toBe(`#/incident/${ID}/players`));
    expect(confirmed).toEqual(said);
  });
  it('a pitch that is not in doubt can be confirmed all the same', async () => {
    open(`#/incident/${ID}/pitch`);
    await waitFor(() => expect(within(right()).getByRole('button', { name: 'Confirm pitch' })).toBeEnabled());
    fireEvent.click(within(right()).getByRole('button', { name: 'Confirm pitch' }));
    await waitFor(() => expect(confirmed).toEqual(['pitch']));
  });
  it('that everyone is found, and the ball, is confirmed over the pictures in Players', async () => {
    open(`#/incident/${ID}/players`);
    await openAsks(2);
    expect(within(right()).queryByRole('button', { name: /confirm/i })).not.toBeInTheDocument();
    await press(() => asked(/^Every player you can see has a label/).getByRole('button', { name: 'Confirm' }));
    await waitFor(() => expect(confirmed).toEqual(['everyone']));
    await asks().findByText('Everyone has a label');
    await press(() => asked('Everyone has a label').getByRole('button', { name: 'Undo' }));
    await waitFor(() => expect(confirmed).toEqual([]));
    await asks().findByText(/^Every player you can see has a label/);
    await press(() => asked('The ball’s ring is on the ball.').getByRole('button', { name: 'Confirm' }));
    await waitFor(() => expect(calls).toContain('PUT ~/selection/ball'));
  });
  it('someone the frames around show can be added, or said not to be there, over the pictures in Players', async () => {
    missing = [absent()];
    open(`#/incident/${ID}/players`);
    await openAsks(3);
    await press(() => asked(/hidden in the dashed box/).getByRole('button', { name: 'Add them' }));
    await waitFor(() => expect(calls).toContain('POST ~/selection/missing/miss_7'));
    await waitFor(() => expect(asks().queryByText(/dashed box/)).not.toBeInTheDocument());
  });
  it('whose team is not known is added to the one the user says', async () => {
    missing = [{ ...absent(), team: null } as never];
    open(`#/incident/${ID}/players`);
    await openAsks(3);
    expect(asked(/hidden in the dashed box/).queryByRole('button', { name: 'Add them' })).not.toBeInTheDocument();
    await press(() => asked(/hidden in the dashed box/).getByRole('button', { name: 'Add to Red' }));
    await waitFor(() => expect(calls).toContain('POST ~/selection/missing/miss_7'));
  });
  it('someone seen faintly in the frame itself is brought in with their outline', async () => {
    [missing, have.referee] = [[absent('det_003')], true];
    open(`#/incident/${ID}/players`);
    await openAsks(3);
    await press(() => asked(/with no label in the dashed box/).getByRole('button', { name: 'Add them' }));
    await waitFor(() => expect(calls).toContain('PUT ~/detection/detections/det_003/role'));
    expect(calls).not.toContain('POST ~/selection/missing/miss_7');
  });
  it('someone brought back by following the players is read with the people again', async () => {
    peopleAt = 'd2';
    open(`#/incident/${ID}/players`);
    await waitFor(() => expect(calls.filter((c) => c === 'GET ~/detection').length).toBeGreaterThan(1));
  });
  it('a verdict that waits for someone who may be missing is settled beside it', async () => {
    missing = [absent()];
    have.offside = doubted(about('missing_person', 'The frames around this one show a player who has no label here.', { key: 'miss_7', withholds: 'beyond' }));
    open(`#/incident/${ID}/offside`);
    fireEvent.click(await within(right()).findByRole('button', { name: 'Nobody is there' }));
    await waitFor(() => expect(calls).toContain('DELETE ~/selection/missing/miss_7'));
  });
  it('what there is to confirm makes way for a tool, comes back after it, and closes with Esc', async () => {
    open(`#/incident/${ID}/players`);
    await openAsks(2);
    await press(() => asked(/^Every player you can see has a label/).getByRole('button', { name: 'Add someone' }));
    expect(right()).toHaveAttribute('data-tool', 'add');
    expect(screen.queryByRole('group', { name: 'To confirm' })).not.toBeInTheDocument();
    fireEvent.keyDown(document.body, { key: 'Escape' });
    expect(right()).not.toHaveAttribute('data-tool');
    expect(screen.getByRole('group', { name: 'To confirm' })).toBeInTheDocument();
    fireEvent.keyDown(document.body, { key: 'Escape' });
    expect(screen.queryByRole('group', { name: 'To confirm' })).not.toBeInTheDocument();
  });
  it('who is on which team is confirmed over the pictures in Teams, who is out of the picture under its setting', async () => {
    quality = { ...judged(), raises: [{ what: 'person', key: 'det_002', text: 'det_002 is a player in Team B.', narrows: false, score: 64 }] };
    open(`#/incident/${ID}/teams`);
    await openAsks(1);
    await press(() => asked('Player 3 is a player in Red.').getByRole('button', { name: 'Show them' }));
    expect(await within(right()).findByText(/The offside line depends on it\./)).toBeInTheDocument();
    await press(() => asked('Player 3 is a player in Red.').getByRole('button', { name: 'Confirm' }));
    await waitFor(() => expect(confirmed).toEqual(['person det_002']));
    expect(await screen.findByRole('button', { name: 'Confirmed' })).toBeInTheDocument();
    await press(() => within(right()).getByRole('button', { name: /^Confirm (none|only the goalkeeper)$/ }));
    await waitFor(() => expect(calls).toContain('PUT ~/selection/opponents-out-of-view'));
  });
  it('who attacks is settled over the pictures in Teams while it is a guess', async () => {
    have.offside = offsideStatus({ result: { ...RESULT, doubts: [about('attack_contested', 'det_000 and det_002 are about as near the ball.', { key: 'det_000' })] as never } });
    open(`#/incident/${ID}/teams`);
    await openAsks(1);
    expect(right()).not.toHaveTextContent('about as near the ball');
    await press(() => asked('Player 1 and Player 3 are about as near the ball.').getByRole('button', { name: 'Red attacks' }));
    await waitFor(() => expect(calls).toContain('PUT ~/selection/attack/team'));
  });
  it('whether the chosen frame is right is asked over the pictures too', async () => {
    have = { ...have, video: true, suggested: { frame_index: 310, offset: -2, scan_id: 'scan_1', touch_id: 't1', confidence: 0.9 }, stages: { moment: { state: 'improvable', reason: 'The ball is touched 2 frames earlier.' } } };
    open(`#/incident/${ID}/moment`);
    await openAsks(1);
    expect(right()).not.toHaveTextContent('Is this the frame?');
    await press(() => asked('The ball is touched 2 frames earlier.').getByRole('button', { name: 'Mine is right' }));
    await waitFor(() => expect(screen.queryByRole('group', { name: 'To confirm' })).not.toBeInTheDocument());
    await waitFor(() => expect(workspace).toMatchObject({ moment_kept: true }));
  });
  it('what lowers the score leads to what can be confirmed', async () => {
    quality = {
      ...judged(), losses: [{ stage: 'pitch', share: 0.6, code: 'pitch', text: 'The pitch lines are not certain', key: null }],
      raises: [{ what: 'pitch', key: null, text: 'The drawn lines sit on the painted ones.', narrows: false, score: 64 }],
    };
    open(`#/incident/${ID}/offside`);
    fireEvent.click(await within(right()).findByRole('button', { name: 'Show what to confirm' }));
    expect(asked('The drawn lines sit on the painted ones.').getByRole('button', { name: 'Go to Pitch' })).toBeInTheDocument();
    await press(() => asked('The drawn lines sit on the painted ones.').getByRole('button', { name: 'Confirm' }));
    await waitFor(() => expect(confirmed).toEqual(['pitch']));
    expect(await asks().findByText('The pitch')).toBeInTheDocument();
  });
  it('a close call between the teams is asked about only where the line depends on it', async () => {
    doubtful.team = true;
    const { unmount } = open(`#/incident/${ID}/teams`);
    const pick = async () => fireEvent.click(await within(screen.getByRole('complementary', { name: 'Teams' })).findByRole('button', { name: /Player 3/ }));
    await pick();
    expect(right()).toHaveTextContent('their kit is nearly as close to the other team’s.');
    expect(screen.queryByRole('button', { name: /^Confirm: / })).not.toBeInTheDocument();
    unmount();
    quality = judged({ what: 'person', key: 'det_002', text: 'det_002 is a player in Team B.', narrows: false });
    open(`#/incident/${ID}/teams`);
    await pick();
    await openAsks(1);
    await press(() => asked('Player 3 is a player in Red.').getByRole('button', { name: 'Confirm' }));
    expect(await asks().findByText('Player 3, Red')).toBeInTheDocument();
    expect(right()).not.toHaveTextContent('nearly as close');
  });
  it('a ball that is hard to see but does not decide the line is asked about over the pictures', async () => {
    have.offside = offsideStatus({ result: { ...RESULT, attackers: [attackerMargin('det_001', 0.9, { classification: 'offside_position' })], doubts: [about('faint_ball', 'The ball is barely visible in this frame.', { withholds: 'none' })] as never } });
    open(`#/incident/${ID}/offside`);
    await openAsks(1);
    expect(right()).not.toHaveTextContent('Worth a look');
    await press(() => asked(/barely visible/).getByRole('button', { name: 'Confirm' }));
    await waitFor(() => expect(calls).toContain('PUT ~/selection/ball'));
  });
  it('a missing ball can be placed right beside the answer that lacks it', async () => {
    have.offside = doubted(about('no_ball', 'The ball was not found.', { key: 'ball', withholds: 'beyond' }));
    open(`#/incident/${ID}/offside`);
    fireEvent.click(await within(right()).findByRole('button', { name: 'Place the ball' }));
    expect(right()).toHaveAttribute('data-tool', 'ball');
  });
  it('a barely visible ball can be confirmed or moved beside the answer', async () => {
    have.offside = doubted(about('faint_ball', 'The ball is barely visible in this frame.', { key: 'ball' }));
    open(`#/incident/${ID}/offside`);
    fireEvent.click(await within(right()).findByRole('button', { name: 'It is right' }));
    await waitFor(() => expect(calls).toContain('PUT ~/selection/ball'));
    const move = () => within(within(right()).getByText('The ball is barely visible in this frame.').closest('li')!).getByRole('button', { name: 'Move the ball' });
    await waitFor(() => expect(move()).toBeEnabled());
    fireEvent.click(move());
    expect(right()).toHaveAttribute('data-tool', 'ball');
  });
  it('an uncertain pitch is said beside the answer too, which stands', async () => {
    have.offside = offsideStatus({ result: { ...RESULT, attackers: [attackerMargin('det_001', 0.9, { classification: 'offside_position' })], doubts: [about('pitch_low', 'The pitch is uncertain.', { withholds: 'none' })] as never } });
    open(`#/incident/${ID}/offside`);
    await within(right()).findByText('Offside position');
    expect(right()).toHaveTextContent('Worth a look');
    expect(right()).toHaveTextContent('PitchUncertain');
    fireEvent.click(within(right()).getByRole('button', { name: 'Go to Pitch' }));
    await waitFor(() => expect(location.hash).toBe(`#/incident/${ID}/pitch`));
  });
  it('a defender who may be out of the picture is to be checked, and the verdict stands', async () => {
    const answered = (classification: string) => offsideStatus({ result: { ...RESULT, attackers: [attackerMargin('det_001', 0.9, { classification } as object)], doubts: [about('unseen_more', 'Less than a quarter of the pitch between det_000 and the goal is in the picture.', { key: 'det_000', withholds: 'none' })] as never } });
    have.offside = answered('offside_position');
    const { unmount } = open(`#/incident/${ID}/offside`);
    await within(right()).findByText('Offside position');
    expect(right()).toHaveTextContent('Check before relying on this');
    expect(right()).toHaveTextContent('between Player 1 and the goal');
    expect(within(right()).getByRole('button', { name: 'Count another defender' })).toBeEnabled();
    fireEvent.click(within(right()).getByRole('button', { name: 'Count only the goalkeeper' }));
    await waitFor(() => expect(calls).toContain('PUT ~/selection/opponents-out-of-view'));
    unmount();
    // It could not change this one.
    have.offside = answered('onside_position');
    open(`#/incident/${ID}/offside`);
    await within(right()).findByText('Onside position');
    expect(right()).not.toHaveTextContent('Check before relying on this');
  });
  it('bodies that cannot be made again do not keep the answer from being reached', async () => {
    have = { ...have, bodies: 'stale', fails: { 'POST ^/reconstruction': jobThat('The graphics card is out of memory.') } };
    open(`#/incident/${ID}/bodies`);
    fireEvent.click(await screen.findByRole('button', { name: 'Rebuild in 3D' }));
    expect(await within(right()).findByText('The graphics card is out of memory.')).toBeInTheDocument();
    expect(within(right()).getByRole('button', { name: 'Use Geometric' })).toBeInTheDocument();
    fireEvent.click(within(right()).getByRole('button', { name: 'Go on without them' }));
    await waitFor(() => expect(location.hash).toBe(`#/incident/${ID}/offside`));
    expect(calls).toContain('PUT ~/offside/bodies');
  });
  it('bodies are not offered where there can be none', async () => {
    have = { ...have, bodies: 'none', flat: true };
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    open(`#/incident/${ID}/bodies`);
    expect(await within(right()).findByText(/No camera could be worked out from the pitch/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Continue without bodies' }));
    await waitFor(() => expect(location.hash).toBe(`#/incident/${ID}/offside`));
    expect(calls).not.toContain('POST ^/reconstruction');
  });
  it('the play is followed all the same when nobody’s feet can be found', async () => {
    have = { ...have, bodies: 'none', placement: 'boxes', video: true, made: ['moment'], fails: { 'POST ~/ground-positions': [503, { detail: 'No pose model.' }] } };
    open(`#/incident/${ID}/players`);
    expect(await within(right()).findByText('Their feet could not be found')).toBeInTheDocument();
    await waitFor(() => expect(have.made).toContain('ball'));
  });
  it('an incident that could not be read can be opened again', async () => {
    have.fails = { 'GET ~/selection': [500, { detail: 'It broke.' }] };
    open(`#/incident/${ID}/offside`);
    expect(await screen.findByText('It broke.')).toBeInTheDocument();
    have.fails = {};
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    await within(right()).findByText('Too close to tell');
  });
});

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
  const started = () => calls.filter((c) => c.startsWith('POST ')).map((c) => c.slice(5)).filter((c) => /track|pass-scans|preparation|reconstruction/.test(c));
  it('is found by itself, each part after what helps it, and the bodies wait for it', async () => {
    have = { ...have, bodies: 'none', video: true, made: [] };
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    open(`#/incident/${ID}/bodies`);
    await screen.findByRole('button', { name: 'Continue to Offside' });
    await waitFor(() => expect(have.bodies).toBe('current'));
    // Its work begins beside the ball, when it is known who is in the air.
    expect(started()).toEqual(['/api/videos/vid_1/pass-scans', '^/tracking camera', '^/tracking tracks', '^/tracking places', '^/tracking ball', '^/preparation', '^/reconstruction']);
  });
  it('does the first rebuild ahead while the user is at Teams, and shows nothing of it', async () => {
    have = { ...have, bodies: 'none', video: true, camera: true };
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 3 }));
    open(`#/incident/${ID}/teams`);
    await waitFor(() => expect(started()).toEqual(['^/preparation']));
    expect(screen.queryByLabelText('3D reconstruction')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Offside' })).toBeDisabled();
    for (const name of ['Both', '3D']) expect(screen.getByRole('button', { name })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Continue to Bodies' }));
    act(() => void window.dispatchEvent(new HashChangeEvent('hashchange')));
    await screen.findByRole('button', { name: 'Continue to Offside' });
    expect(started()).toEqual(['^/preparation', '^/reconstruction']);
  });
  it('goes on without that where it cannot be done, and says nothing of it', async () => {
    have = { ...have, bodies: 'none', video: true, made: ['moment'], fails: { 'POST ^/preparation': [409, { detail: 'This takes a graphics card.' }] } };
    open(`#/incident/${ID}/players`);
    await waitFor(() => expect(started()).toContain('^/preparation'));
    await waitFor(() => expect(have.made).toContain('ball'));
    expect(started().filter((c) => c === '^/preparation')).toHaveLength(1);
    expect(document.body).not.toHaveTextContent('graphics card');
  });
  it('does nothing ahead for a finished answer, nor once the user has stopped everything', async () => {
    have = { ...have, video: true };
    const page = open(`#/incident/${ID}/players`);
    await screen.findByRole('button', { name: /Player 4/ });
    page.unmount();
    have = { ...have, bodies: 'none', made: ['moment'] };
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    workspace = { names: {}, confirmed: 4, skipped_bodies: false, moment_kept: false, referees: [], flights: [], held: true };
    open(`#/incident/${ID}/bodies`);
    expect(await screen.findByRole('button', { name: 'Rebuild in 3D' })).toBeEnabled();
    expect(started()).toEqual([]);
  });
  it('neither shows nor counts quick bodies that something else made, and removes them when going on without any', async () => {
    seePictures();
    localStorage.setItem('offside.layout', JSON.stringify({ show: 'both' }));
    have = { ...have, bodies: 'none', video: true, made: ['moment'], quick: true };
    neverFollowed();
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    open(`#/incident/${ID}/bodies`);
    const without = await screen.findByRole('button', { name: 'Go on without them' });
    expect(screen.queryByLabelText('3D reconstruction')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Offside' })).toBeDisabled();
    fireEvent.click(without);
    await waitFor(() => expect(calls).toContain('DELETE ^/preview'));
  });
  it('does not start a rebuild again that the user called off', async () => {
    have = { ...have, bodies: 'none', video: true, made: ['moment'] };
    neverFollowed();
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    open(`#/incident/${ID}/bodies`);
    fireEvent.click(await screen.findByRole('button', { name: 'Do not rebuild' }));
    expect(await screen.findByRole('button', { name: 'Rebuild in 3D' })).toBeEnabled();
    expect(started()).not.toContain('^/reconstruction');
    expect(screen.queryByRole('button', { name: 'Do not rebuild' })).not.toBeInTheDocument();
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
    await waitFor(() => expect(calls.some((c) => c.startsWith('GET ~/scene'))).toBe(true));
    calls.length = 0;
    fireEvent.click(screen.getByRole('button', { name: 'Mine is right' }));
    await waitFor(() => expect(screen.queryByText(/3 frames earlier/)).not.toBeInTheDocument());
    // The ± is worked out again without it, once the backend knows.
    await waitFor(() => expect(calls.some((c) => c.startsWith('GET ~/scene'))).toBe(true));
    expect(calls.indexOf('PATCH ~/workspace')).toBeGreaterThanOrEqual(0);
    expect(calls.indexOf('PATCH ~/workspace')).toBeLessThan(calls.findIndex((c) => c.startsWith('GET ~/scene')));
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
  const flights = (are: string[]) => waitFor(() => expect(workspace?.flights).toEqual(are));
  it('comes by itself for the first line, and once skipped does not come again', async () => {
    have = { ...have, bodies: 'none', camera: true, video: true, made: ['moment'] };
    neverFollowed();
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    open(`#/incident/${ID}/bodies`);
    fireEvent.click(await screen.findByRole('button', { name: 'Go on without them' }));
    await waitFor(() => expect(location.hash).toBe(`#/incident/${ID}/offside`));
    act(() => void window.dispatchEvent(new HashChangeEvent('hashchange')));
    fireEvent.click(await screen.findByRole('button', { name: 'Take off' }));
    await flights([]);
    fireEvent.click(screen.getByRole('button', { name: 'Skip' }));
    await waitFor(() => expect(flying()).not.toBeInTheDocument());
  });
  it('is still to come when the first bodies are made, and so is the one for the line', async () => {
    have = { ...have, bodies: 'none', camera: true, video: true };
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    open(`#/incident/${ID}/bodies`);
    await waitFor(() => expect(have.bodies).toBe('current'));
    await flights(['bodies', 'offside']);
  });
  it('can be asked for with only the footage on screen, and then shows the 3D it lands in', async () => {
    seePictures();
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
  it('are marked before the bodies are made', async () => {
    have = { ...have, bodies: 'none', video: true, made: ['moment'], referee: true };
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    open(`#/incident/${ID}/bodies`);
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
    neverFollowed();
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

describe('names and progress', () => {
  const KANE = { names: { det_001: 'Kane', team0: '' }, confirmed: 5, skipped_bodies: false, moment_kept: false, referees: [], flights: [], held: false };
  it('are opened as they were left, in any browser', async () => {
    workspace = { ...KANE, names: { det_001: 'Kane' } };
    open(`#/incident/${ID}/offside`);
    expect(await within(right()).findByRole('heading', { name: 'Kane' })).toBeInTheDocument();
    expect(calls.filter((c) => c.startsWith('PATCH'))).toEqual([]); // looking changes nothing
  });
  it('are saved with the incident a moment after they are given, once', async () => {
    open(`#/incident/${ID}/players`);
    fireEvent.click(await screen.findByRole('button', { name: /^2 *Player 2/ }));
    const field = within(right()).getByRole('textbox', { name: 'Name' });
    for (const text of ['K', 'Ka', 'Kane']) fireEvent.change(field, { target: { value: text } });
    expect(workspace).toBeNull();
    await waitFor(() => expect(workspace?.names).toEqual({ det_001: 'Kane' }));
    expect(calls.filter((c) => c.startsWith('PATCH'))).toHaveLength(1);
    expect(localStorage.getItem(`offside.names.${ID}`)).toBeNull();
  });
  it('kept in this browser before are handed over, and nothing the backend has is lost', async () => {
    workspace = { ...KANE, names: { det_001: 'Kane' }, confirmed: 3 };
    localStorage.setItem(`offside.names.${ID}`, JSON.stringify({ det_001: 'Old', det_002: 'Upamecano' }));
    localStorage.setItem(`offside.progress.${ID}`, JSON.stringify({ confirmed: 4 }));
    open(`#/incident/${ID}/offside`);
    await waitFor(() => expect(workspace).toMatchObject({ names: { det_001: 'Kane', det_002: 'Upamecano' }, confirmed: 4 }));
    await waitFor(() => expect(localStorage.getItem(`offside.names.${ID}`)).toBeNull());
    expect(localStorage.getItem(`offside.progress.${ID}`)).toBeNull();
  });
  it('that cannot be saved are said so, stay on screen and in the browser that had them', async () => {
    localStorage.setItem(`offside.names.${ID}`, JSON.stringify({ det_001: 'Kane' }));
    const real = fetch;
    vi.stubGlobal('fetch', vi.fn(async (input: string, init?: RequestInit) => (init?.method === 'PATCH' ? { ok: false, status: 500, statusText: '', json: async () => ({ detail: 'The disk is full.' }) } : real(input, init))));
    open(`#/incident/${ID}/offside`);
    expect(await screen.findByText(/not saved yet: The disk is full/)).toBeInTheDocument();
    expect(within(right()).getByRole('heading', { name: 'Kane' })).toBeInTheDocument();
    expect(localStorage.getItem(`offside.names.${ID}`)).not.toBeNull();
  });
});

describe('what it had before', () => {
  const past = (number: number, margin: number, more: object) => ({
    number, made_at: '2026-12-20T10:00:00Z', approach: 'hybrid', line_goal_distance_m: 19.7, line_set_by: 'second_last_opponent', line_key: 'det_003', corrections: [], changes: [], current: false, back_to: null, corrected: 'same',
    margins: [{ key: 'det_001', margin_m: margin, range_m: 0.15, classification: margin > 0.15 ? 'offside_position' : 'indeterminate', chance_beyond: 0.8 }], ...more,
  });
  it('is shown beside the answer it has now, with what changed it', async () => {
    history = [past(3, 0.08, { current: true, changes: ['The bodies were rebuilt.', 'det_003 is the second-last opponent.', 'The boundary is at x 88.20 m.'] }), past(1, 0.31, {})];
    open(`#/incident/${ID}/offside`);
    fireEvent.click(await within(right()).findByText('Earlier answers'));
    const [now, first] = within(within(right()).getByText('Earlier answers').closest('details')!).getAllByRole('listitem').filter((li) => li.querySelector('header'));
    expect(now).toHaveTextContent('Now+8 cm±15 cmToo close to tell. Line 19.70 m from the goal.The bodies were rebuilt.Player 4 is the second-last opponent.You moved the line.');
    expect(first).toHaveTextContent('+31 cm±15 cmOffside position. Line 19.70 m from the goal.The first answer');
  });
  it('can be gone back to, and the bodies are then made for it again', async () => {
    history = [past(3, 0.08, { current: true, back_to: '2026-12-19T09:00:00Z' }), past(2, 0.2, { corrected: 'unknown' }), past(1, 0.31, { corrected: 'other' })];
    open(`#/incident/${ID}/offside`);
    fireEvent.click(await within(right()).findByText('Earlier answers'));
    expect(within(right()).getByText(/^You went back to 19 Dec|^You went back to Dec 19/)).toBeInTheDocument();
    // Only where there is something to go back to, and it is known what.
    const button = within(right()).getByRole('button', { name: 'Go back to this' });
    have.bodies = 'stale';
    have.stages = { bodies: { state: 'outdated' } };
    await waitFor(() => expect(button).toBeEnabled());
    fireEvent.click(button);
    await waitFor(() => expect(calls).toContain(`POST ~/offside/history/1/return?made_at=${encodeURIComponent('2026-12-20T10:00:00Z')}`));
    await waitFor(() => expect(calls).toContain('POST ^/reconstruction'));
    await waitFor(() => expect(right()).toHaveTextContent('1 correction could not be put back'));
  });
  it('is not mentioned while there is only the one answer', async () => {
    history = [past(1, 0.08, { current: true })];
    open(`#/incident/${ID}/offside`);
    await waitFor(() => expect(calls).toContain('GET ~/offside/history'));
    expect(within(right()).queryByText('Earlier answers')).not.toBeInTheDocument();
  });
  it('lists what has run, how long it took and what went wrong', async () => {
    const at = (s: number) => `2026-12-20T10:00:${String(s).padStart(2, '0')}Z`;
    ran = [
      { ...JOB, id: 'c', kind: 'reconstruction', state: 'failed', error: 'The graphics card ran out of memory.', created_at: at(20), started_at: at(20), finished_at: at(52), stages: [{ label: 'Telling the teams apart', id: 'teams', started_at: at(20), finished_at: at(22) }, { label: 'Rebuilding everyone in 3D', id: 'bodies', started_at: at(22), finished_at: null }] },
      { ...JOB, id: 'b', kind: 'tracking', state: 'done', created_at: at(1), started_at: at(1), finished_at: at(9), stages: [{ label: 'Following the camera', id: 'camera', started_at: at(1), finished_at: at(9) }] },
    ];
    open(`#/incident/${ID}/bodies`);
    fireEvent.click(await within(right()).findByText('What has run'));
    const [bodies, camera] = await waitFor(() => {
      const all = within(within(right()).getByText('What has run').closest('details')!).getAllByRole('listitem');
      expect(all).toHaveLength(2);
      return all;
    });
    expect(bodies).toHaveTextContent('Rebuilding in 3D32 s');
    expect(bodies).toHaveTextContent('Did not work. The graphics card ran out of memory.');
    expect(bodies.dataset.tip).toBe('Telling the teams apart: 2.0 s. Rebuilding everyone in 3D: not finished');
    expect(camera).toHaveTextContent('Following the camera8.0 s');
  });
});

describe('the models', () => {
  it('that have been replaced since are said so, and what they made can be made again', async () => {
    have.stages = { people: { models_state: 'current' }, ball: { models_state: 'unknown' }, landmarks: { models_state: 'replaced' } };
    open(`#/incident/${ID}/bodies`);
    fireEvent.click(await within(right()).findByText('Model versions'));
    const fold = within(right()).getByText('Model versions').closest('details')!;
    expect(fold).toHaveTextContent('Model versions1 olderPlayers and ballCurrentFollowing the ballNot recordedHeads, hands and feetOlder');
    const again = within(fold).getByRole('button', { name: 'Make them again' });
    await waitFor(() => expect(again).toBeEnabled());
    calls = [];
    fireEvent.click(again);
    await waitFor(() => expect(calls).toContain('POST ^/refresh'));
    // Everything is read again when it is done.
    await waitFor(() => expect(calls).toEqual(expect.arrayContaining(['GET ~/calibration', 'GET ~/detection', 'GET ~/selection', 'GET ~/camera-track', 'GET ~/scene?approach=auto'])));
  });
  it('are not mentioned where nothing is known of them', async () => {
    open(`#/incident/${ID}/bodies`);
    await within(right()).findByText('What has run');
    await waitFor(() => expect(calls).toContain('GET ~/pipeline'));
    expect(within(right()).queryByText('Model versions')).not.toBeInTheDocument();
  });
});

describe('the user’s decision', () => {
  it('is made on an attacker, with a reason, and can be changed or removed', async () => {
    open(`#/incident/${ID}/offside`);
    const mark = await within(right()).findByRole('button', { name: 'Mark as decided' });
    expect(mark).toBeDisabled();
    fireEvent.click(await within(right()).findByRole('button', { name: 'Onside' }));
    fireEvent.change(within(right()).getByRole('textbox', { name: 'Why' }), { target: { value: 'Level at best.' } });
    fireEvent.click(mark);
    expect(await within(right()).findByRole('button', { name: 'Save report (PDF)' })).toBeEnabled();
    expect(right()).toHaveTextContent('OnsidePlayer 2, +8 cmLevel at best.');
    fireEvent.click(within(right()).getByRole('button', { name: 'Change' }));
    expect(within(right()).getByRole('textbox', { name: 'Why' })).toHaveValue('Level at best.');
    fireEvent.click(within(right()).getByRole('button', { name: 'Cancel' }));
    fireEvent.click(within(right()).getByRole('button', { name: 'Remove' }));
    await within(right()).findByRole('button', { name: 'Mark as decided' });
  });
  it('has to be made again before a report once the answer is another', async () => {
    verdict = { verdict: { decided_at: '2026-12-20T10:00:00Z', decision: 'offside', note: '', answer: { ...DECIDED, margin_m: 0.4 } }, now: DECIDED, changed: true };
    open(`#/incident/${ID}/offside`);
    await within(right()).findByText('The answer has changed since');
    expect(right()).toHaveTextContent('It is now +8 cm for Player 2. You decided on +40 cm.');
    expect(within(right()).queryByRole('button', { name: 'Save report (PDF)' })).not.toBeInTheDocument();
    fireEvent.click(within(right()).getByRole('button', { name: 'Decide again' }));
    expect(within(right()).getByRole('button', { name: 'Offside' })).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(within(right()).getByRole('button', { name: 'Mark as decided' }));
    await within(right()).findByRole('button', { name: 'Save report (PDF)' });
  });
});

describe('a project', () => {
  it('is renamed where it is open, and goes by that name', async () => {
    open(`#/incident/${ID}/offside`);
    fireEvent.click(await screen.findByRole('button', { name: 'Project' }));
    fireEvent.click(screen.getByRole('button', { name: 'Rename' }));
    const field = screen.getByRole('textbox', { name: 'Name of the project' });
    fireEvent.change(field, { target: { value: 'Cup final' } });
    fireEvent.blur(field);
    await screen.findByRole('heading', { name: 'Cup final' });
    await waitFor(() => expect(document.title).toMatch(/^Cup final/));
  });
  it('is not deleted without being asked about', async () => {
    open(`#/incident/${ID}/offside`);
    fireEvent.click(await screen.findByRole('button', { name: 'Project' }));
    fireEvent.click(screen.getByRole('button', { name: 'Delete project' }));
    const ask = () => screen.getByRole('alertdialog', { name: 'Delete project' });
    fireEvent.click(within(ask()).getByRole('button', { name: 'Keep it' }));
    expect(calls).not.toContain('DELETE ^');
    fireEvent.click(screen.getByRole('button', { name: 'Project' }));
    fireEvent.click(screen.getByRole('button', { name: 'Delete project' }));
    fireEvent.click(within(ask()).getByRole('button', { name: 'Delete' }));
    await waitFor(() => expect(location.hash).toBe('#/'));
    expect(calls).toContain('DELETE ^');
  });
  it('is renamed and deleted from the list, and comes back from there', async () => {
    verdict = { verdict: { decision: 'onside' }, now: null, changed: false };
    open('#/');
    await screen.findByText('Decided: Onside');
    const menu = () => screen.getByRole('button', { name: /^Change .*(0:12\.48|Cup final)/ });
    fireEvent.click(menu());
    fireEvent.click(screen.getByRole('button', { name: 'Rename' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Name of the project' }), { target: { value: 'Cup final' } });
    fireEvent.submit(screen.getByRole('textbox', { name: 'Name of the project' }));
    await screen.findByText('Cup final');
    fireEvent.click(menu());
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    fireEvent.click(within(screen.getByRole('alertdialog')).getByRole('button', { name: 'Delete' }));
    const undo = await screen.findByRole('button', { name: 'Undo' });
    await screen.findByText('Recently deleted');
    expect(screen.queryByText('Cup final')).not.toBeInTheDocument();
    fireEvent.click(undo);
    await waitFor(() => expect(calls).toContain('POST /api/projects/deleted/gone_1/restore'));
    await screen.findByText('Cup final');
    expect(screen.queryByText('Recently deleted')).not.toBeInTheDocument();
  });
  it('made with older models can be found', async () => {
    replaced = [{ incident_id: ID, replaced: ['feet'] }];
    open('#/');
    fireEvent.click(await screen.findByRole('button', { name: 'Older models (1)' }));
    expect(screen.getByText('Made with older models')).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: /^cup/ })).not.toBeInTheDocument();
  });
});

describe('a project as one file', () => {
  it('is exported with what was typed last, and with the video only when that is there', async () => {
    const saved: string[] = [];
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) { saved.push(`${workspace?.names.det_001} ${this.getAttribute('href')}`); });
    open(`#/incident/${ID}/players`);
    fireEvent.click(await screen.findByRole('button', { name: /^2 *Player 2/ }));
    fireEvent.change(within(right()).getByRole('textbox', { name: 'Name' }), { target: { value: 'Kane' } });
    fireEvent.click(screen.getByRole('button', { name: 'Project' }));
    expect(screen.getByRole('button', { name: 'Export with video (38 MB)' })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Export project' }));
    await waitFor(() => expect(saved).toEqual(['Kane /api/projects/prj_1/export?video=false']));
  });
  const importing = async (answered: [number, object]) => {
    const real = fetch;
    vi.stubGlobal('fetch', vi.fn(async (input: string, init?: RequestInit) => (input === '/api/projects/import' ? { ok: answered[0] < 400, status: answered[0], statusText: '', json: async () => answered[1] } : real(input, init))));
    open('#/');
    fireEvent.change(await screen.findByLabelText('A project’s file'), { target: { files: [new File(['x'], 'final.offside.zip')] } });
  };
  const MADE = { project_id: 'prj_2', incident_id: ID, name: 'Final', copy_of_one_here: false, video_found: true, left_out: [] };
  it('is opened at once when it has come in whole', async () => {
    await importing([201, MADE]);
    await waitFor(() => expect(location.hash).toBe(`#/incident/${ID}`));
  });
  it('says first what there is to know', async () => {
    await importing([201, { ...MADE, copy_of_one_here: true, video_found: false }]);
    const said = (await screen.findByText('Imported Final')).parentElement!;
    expect(said).toHaveTextContent('a second one beside it');
    expect(said).toHaveTextContent('Its video is not on this computer.');
    fireEvent.click(within(said).getByRole('button', { name: 'Open it' }));
    expect(location.hash).toBe(`#/incident/${ID}`);
  });
  it('says why one was not taken', async () => {
    await importing([422, { detail: 'This is not a project saved by this app.' }]);
    expect(await screen.findByText('This is not a project saved by this app.')).toBeInTheDocument();
  });
});

describe('whom the pass was for', () => {
  const setting = () => screen.getByRole('combobox', { name: 'Pass meant for' });
  it('is suggested in Teams with how likely and why, and can be put right', async () => {
    receiver = RECEIVER;
    open(`#/incident/${ID}/teams`);
    expect(await screen.findByText(/Player 4 got the ball\. By the way it was played, Player 2 was perhaps meant\./)).toBeInTheDocument();
    expect(setting()).toHaveTextContent('Found: Player 2, 91%');
    expect(screen.getByRole('button', { name: /Player 2.*Likely receiver/ })).toBeInTheDocument();
  });
  it('says when the passer kept the ball, and suggests nobody', async () => {
    receiver = { ...RECEIVER, key: null, automatic_key: null, probability: null, sure: false, outcome: 'kept', reached: null, chances: [] };
    open(`#/incident/${ID}/teams`);
    expect(await screen.findByText(/Player 1 had the ball next, so this may not be the moment of the pass/)).toBeInTheDocument();
    expect(setting()).toHaveTextContent('Not known');
  });
  it('is whose answer is shown first, only when it is likely enough', async () => {
    receiver = { ...RECEIVER, key: 'det_000', automatic_key: 'det_000', outcome: 'received', reached: 'det_000', sure: true };
    const { unmount } = open(`#/incident/${ID}/offside`);
    await waitFor(() => expect(within(right()).getByRole('heading', { name: 'Player 1' })).toBeInTheDocument());
    unmount();
    receiver = { ...receiver, sure: false };
    open(`#/incident/${ID}/offside`);
    await waitFor(() => expect(within(right()).getByRole('heading', { name: 'Player 2' })).toBeInTheDocument());
  });
});

describe('who counts for the line', () => {
  it('can be set for a defender in view, and for one left out for standing off the pitch', async () => {
    const status = offsideStatus();
    have.offside = { ...status, inputs: { ...status.inputs!, opponents: [status.inputs!.opponents[0]], off_pitch: ['det_003'] } };
    open(`#/incident/${ID}/offside`);
    fireEvent.click(await screen.findByRole('button', { name: /Player 4.*Not counted/ }));
    expect(within(right()).getByText(/A defender who left it without the referee’s permission still counts/)).toBeInTheDocument();
    expect(within(right()).getByRole('combobox', { name: 'Counts for the line' })).toHaveTextContent('No');
    fireEvent.click(screen.getByRole('button', { name: /Player 3.*Second-last/ }));
    expect(within(right()).getByRole('combobox', { name: 'Counts for the line' })).toHaveTextContent('Yes');
  });
});

describe('the passes of a search', () => {
  const person = (x: number) => ({ box: [x, 200, x + 30, 290], last_box: [x + 5, 200, x + 35, 290], last_frame_index: 330, team: 0, colour: '#ce3b2e' });
  const touch = (frame: number, more: object = {}) => ({
    id: `t${frame}`, frame_index: frame, contact_time: frame, confidence: 0.4, shown: true, kind: 'pass', part: 'left_foot', point: [100, 280], toucher_box: null, refinement: null, action: null, ...more,
  });
  it('come first, each with what came of it, and other touches when asked', async () => {
    have.video = true;
    scanned = {
      scan: { id: 'scan_1', state: 'done', first_time_s: 0, last_time_s: 20, whole_video: false, progress: { done_frames: 1, total_frames: 1, remaining_s: null }, shown: 2, passes: 1 },
      record: { warnings: [] }, cuts: [], touches: [touch(312), touch(340, { kind: 'touch' })],
      passes: [{ id: 'p312', touch_id: 't312', frame_index: 312, time_s: 12.48, end_frame_index: 330, end_time_s: 13.2, outcome: 'opponent', confidence: 0.92, shown: true, passer: person(100), receiver: person(400), receiver_probability: 0.81, ball: [{ frame_index: 313, point: [110, 280], at_contact: [110, 280] }, { frame_index: 330, point: [390, 285], at_contact: [390, 285] }] }],
    };
    open(`#/incident/${ID}/moment`);
    const found = await screen.findByRole('button', { name: /Pass, left foot.*an opponent got it, 92% sure/ });
    expect(screen.queryByText('Touch, left foot')).not.toBeInTheDocument();
    fireEvent.click(found);
    expect(await within(right()).findByText('the player marked, 81%')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'See where it goes' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Back to the pass' }));
    fireEvent.click(screen.getByRole('button', { name: 'Show 1 other touch' }));
    expect(screen.getByText('Touch, left foot')).toBeInTheDocument();
  });
  it('says how far the search is, and first that it is getting ready', async () => {
    have.video = true;
    const searching = (progress: object) => ({
      scan: { id: 'scan_1', state: 'running', first_time_s: 0, last_time_s: 20, whole_video: false, progress: { done_frames: 0, total_frames: 250, stage: null, stage_done: 0, stage_total: 0, remaining_s: null, share: null, ...progress }, shown: 0, passes: 0 },
      record: { warnings: [] }, cuts: [], touches: [], passes: [],
    });
    scanned = searching({});
    open(`#/incident/${ID}/moment`);
    expect(await screen.findByRole('progressbar', { name: 'Getting ready' })).not.toHaveAttribute('value');
    scanned = searching({ stage: 'people', stage_done: 5, stage_total: 10, share: 0.62, remaining_s: 40 });
    const bar = await screen.findByRole('progressbar', { name: 'Looking for passes' }, { timeout: 4000 });
    expect(bar).toHaveAttribute('value', '0.62');
    expect(screen.getByText('40 seconds left')).toBeInTheDocument();
  });
  it('can be searched for again in a video that was searched before, here or elsewhere', async () => {
    have.video = true;
    scanned = {
      scan: { id: 'scan_1', state: 'done', first_time_s: 0, last_time_s: 20, whole_video: false, progress: { done_frames: 1, total_frames: 1, remaining_s: null }, shown: 0, passes: 0 },
      record: { warnings: [] }, cuts: [], touches: [], passes: [],
    };
    open(`#/incident/${ID}/moment`);
    expect(await screen.findByText('No pass was found there.')).toBeInTheDocument();
    const searches = () => calls.filter((c) => c === 'POST /api/videos/vid_1/pass-scans').length;
    const before = searches();
    fireEvent.click(screen.getByRole('button', { name: 'Search again' }));
    await waitFor(() => expect(searches()).toBe(before + 1));
    await waitFor(() => expect(screen.getByRole('button', { name: 'Search again' })).toBeEnabled());
    fireEvent.click(screen.getByRole('button', { name: 'Search again' }));
    await waitFor(() => expect(searches()).toBe(before + 2));
  });
  it('one whose ball could not be followed says so, and offers no way to nowhere', async () => {
    have.video = true;
    scanned = {
      scan: { id: 'scan_1', state: 'done', first_time_s: 0, last_time_s: 20, whole_video: false, progress: { done_frames: 1, total_frames: 1, remaining_s: null }, shown: 1, passes: 1 },
      record: { warnings: [] }, cuts: [], touches: [touch(312)],
      passes: [{ id: 'p312', touch_id: 't312', frame_index: 312, time_s: 12.48, end_frame_index: 312, end_time_s: 12.48, outcome: 'opponent', confidence: 0.92, shown: true, passer: person(100), receiver: null, receiver_probability: null, ball: [] }],
    };
    open(`#/incident/${ID}/moment`);
    fireEvent.click(await screen.findByRole('button', { name: /Pass, left foot/ }));
    expect(await within(right()).findByText('The ball could not be followed from here.')).toBeInTheDocument();
    expect(right()).not.toHaveTextContent('Ball followed for');
    expect(screen.queryByRole('button', { name: 'See where it goes' })).not.toBeInTheDocument();
  });
});

describe('a version of the app that offers less', () => {
  const offers = (more: object) => {
    have.fails = { 'GET /api/features': [200, { edition: 'website', open_local_files: true, uploads: true, keeps_projects: true, longest_search_s: null, ball_action_spotter: false, developer_tools: true, ...more }] };
  };
  const WORKBENCH = /^Workbench/;
  const GOES = /deleted at the end of your visit/;
  it('leaves nothing out when the backend does not say', async () => {
    open('#/');
    expect(await screen.findByRole('link', { name: WORKBENCH })).toBeInTheDocument();
    expect(screen.queryByText(GOES)).toBeNull();
    location.hash = '#/new';
    expect(await screen.findByRole('textbox', { name: 'Or give the file’s path' })).toBeInTheDocument();
    expect(calls).toContain('GET /api/videos');
  });
  it('says that nothing is kept, and does not lead to the workbench', async () => {
    offers({ keeps_projects: false, developer_tools: false });
    open('#/');
    expect(await screen.findByText(GOES)).toBeInTheDocument();
    expect(await screen.findByText('Through ball')).toBeInTheDocument();
    expect(screen.queryByRole('link', { name: WORKBENCH })).toBeNull();
  });
  it('does not ask for the videos of a computer it cannot open them from', async () => {
    offers({ open_local_files: false, largest_video_mb: 200, longest_video_s: 30 });
    open('#/new');
    expect(await screen.findByRole('button', { name: 'Choose a file' })).toBeInTheDocument();
    expect(screen.getByText(/up to 30 seconds and 200 MB/)).toBeInTheDocument();
    expect(screen.queryByRole('textbox')).toBeNull();
    expect(calls).not.toContain('GET /api/videos');
  });
  it('searches the whole video only when it is short enough', async () => {
    have.video = true; // 700 frames, 28 seconds
    scanned = { scan: { id: 'scan_1', state: 'done', first_time_s: 0, last_time_s: 20, whole_video: false, progress: { done_frames: 1, total_frames: 1, remaining_s: null }, shown: 0, passes: 0 }, record: { warnings: [] }, cuts: [], touches: [], passes: [] };
    const where = async () => [...(await screen.findByRole('combobox', { name: 'Where to look' })).querySelectorAll('option')].map((o) => o.textContent);
    const either = ['5 seconds either side', '15 seconds either side'];
    offers({ longest_search_s: 30 });
    const { unmount } = open(`#/incident/${ID}/moment`);
    expect(await where()).toEqual([...either, 'The whole video']);
    unmount();
    offers({ longest_search_s: 20 });
    open(`#/incident/${ID}/moment`);
    await waitFor(async () => expect(await where()).toEqual(either));
  });
});
