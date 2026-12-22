import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { IncidentRecord } from '../video/incidents-api';
import { sceneBall, sceneFigures, scenePitch, sourceCameraView, yawOfFacing, yawTowards } from '../scene/incident-scene';
import type { OffsideSelection, ScenePerson, SelectionMember, SelectionStatus } from './selection-api';
import type { BallReconstruction, WorldObject, WorldScene } from '../world/world-api';
import type { OffsideStatus } from '../offside/offside-api';
import { BALL_KEY, byRole, pickAt, ROLE_COLOUR } from './selection';
import { chanceText, plusMinusCm, signedCm } from '../offside/margins';
import { SelectionOverlay } from './SelectionOverlay';
import { SelectionEditor } from './SelectionView';
import { correctedStatus, offsideInputs, offsideStatus } from '../test/offside';

// WebGL is not available in jsdom: the 3D scene is a list of its objects,
// each a button that picks it, as a click in the scene would.
vi.mock('../scene/IncidentScene', () => ({
  IncidentScene: ({ selection, onPick, plane }: { selection: OffsideSelection; onPick: (key: string) => void; plane: number | null }) => (
    <div aria-label="3D scene" data-plane={plane}>
      {selection.people.map((p) => (
        <button key={p.key} type="button" onClick={() => onPick(p.key)}>
          3D {p.key}
        </button>
      ))}
      {selection.ball ? (
        <button type="button" onClick={() => onPick('ball')}>
          3D ball
        </button>
      ) : null}
    </div>
  ),
}));

const ID = 'inc_' + 'd'.repeat(32);
const INCIDENT = {
  id: ID,
  video: { file_name: 'match.mkv' },
  timing: { pts: 3003, frame_index: 30 },
  frame_image: { width: 1280, height: 720, pixel_sha256: 'x' },
} as unknown as IncidentRecord;

const DIMENSIONS = {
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

function person(key: string, x: number, team: 0 | 1 | null, over: Partial<ScenePerson> = {}): ScenePerson {
  const u = 100 + x * 10;
  return {
    key,
    origin: 'detection',
    class_name: 'player',
    score: 0.9,
    box: { x_min: u - 10, y_min: 300, x_max: u + 10, y_max: 360 },
    team,
    team_source: 'automatic',
    automatic_team: team,
    team_uncertain: false,
    image: [u, 360],
    pitch_m: [x, 30],
    method: 'feet',
    placement_source: 'automatic',
    automatic_pitch_m: null,
    uncertainty_m: 0.2,
    ...over,
  };
}

const member = (key: string, role: SelectionMember['role'], depth: number, over: Partial<SelectionMember> = {}) => ({
  key,
  role,
  source: 'automatic' as const,
  automatic_role: role,
  reason: role ? `reason for ${key}` : null,
  depth_m: depth,
  ...over,
});

function selection(over: Partial<OffsideSelection> = {}): OffsideSelection {
  return {
    schema_version: 1,
    dimensions: DIMENSIONS,
    camera: null,
    kits: [
      { team: 0, label: 'Team A', colour: '#ff0000', members: 2, fitted: 2 },
      { team: 1, label: 'Team B', colour: '#0000ff', members: 2, fitted: 2 },
    ],
    people: [
      person('det_000', 60, 0),
      person('det_001', 90, 0),
      person('det_002', 88, 1),
      person('det_003', 85, 1),
      person('det_004', 70, null, { class_name: 'referee' }),
    ],
    ball: {
      origin: 'detection',
      detection_id: 'det_009',
      score: 0.8,
      image: [700, 365],
      height_m: 0.11,
      pitch_m: [61, 30],
      world_m: [61, 0.11, 30],
      source: 'automatic',
    },
    automatic_ball: null,
    attack: {
      team: 0,
      team_source: 'automatic',
      automatic_team: 0,
      team_reason: "the passer's (det_000) team",
      direction: 'right',
      direction_source: 'automatic',
      automatic_direction: 'right',
      direction_reason: 'the players stand in the right half (mean x 78.6 m)',
    },
    members: [
      member('det_000', 'passer', 45),
      member('det_001', 'attacker', 15),
      member('det_002', 'defender', 17),
      member('det_003', 'defender', 20),
      member('det_004', null, 35),
    ],
    line: { by: 'second_last_opponent', key: 'det_003', x_m: 85, depth_m: 20 },
    settings: { passer_radius_m: 2, margin_m: 2, keeper_zone_m: 30 },
    warnings: [],
    ...over,
  };
}

const ready = (s: OffsideSelection, over: Partial<SelectionStatus> = {}): SelectionStatus => ({
  state: 'ready',
  reason: null,
  inputs: {
    detections_created_at: '2026-12-01T10:00:00Z',
    detections_corrected_at: null,
    teams_created_at: '2026-12-01T10:00:01Z',
    calibration_updated_at: '2026-12-01T09:00:00Z',
    placement: 'ground_positions',
    ground_positions_created_at: '2026-12-01T10:00:02Z',
  },
  corrected_at: null,
  lost: 0,
  selection: s,
  ...over,
});

describe('selection helpers', () => {
  it('picks the ball, then the smallest box, then a person added by hand', () => {
    const s = selection({
      people: [
        person('big', 50, 0, { box: { x_min: 0, y_min: 0, x_max: 400, y_max: 400 } }),
        person('small', 50, 1, { box: { x_min: 90, y_min: 90, x_max: 110, y_max: 130 } }),
        person('man_000', 50, 1, { origin: 'manual', box: null, image: [600, 600] }),
      ],
    });
    expect(pickAt(s, { x: 702, y: 366 })).toBe(BALL_KEY);
    expect(pickAt(s, { x: 100, y: 100 })).toBe('small');
    expect(pickAt(s, { x: 300, y: 300 })).toBe('big');
    expect(pickAt(s, { x: 608, y: 604 })).toBe('man_000');
    expect(pickAt(s, { x: 900, y: 650 })).toBeNull();
  });

  it('lists each role nearest the attacked goal first', () => {
    const groups = byRole(selection());
    expect(groups.passer.map((m) => m.key)).toEqual(['det_000']);
    expect(groups.attacker.map((m) => m.key)).toEqual(['det_001']);
    expect(groups.defender.map((m) => m.key)).toEqual(['det_002', 'det_003']);
  });
});

describe('incident scene', () => {
  it('stands each person at their pitch point, facing the ball, in their role', () => {
    const figures = sceneFigures(selection(), 'det_002');
    const f = figures.find((x) => x.key === 'det_001')!;
    expect(f.position).toEqual([90, 0, 30]);
    expect(f.role).toBe('attacker');
    expect(f.roleColour).toBe(ROLE_COLOUR.attacker);
    // The ball is towards -x: a player facing +z turns by -π/2.
    expect(f.rotation[1]).toBeCloseTo(-Math.PI / 2);
    expect(figures.find((x) => x.key === 'det_002')!.selected).toBe(true);
    expect(figures.find((x) => x.key === 'det_004')!.role).toBeNull();
    expect(yawTowards([0, 0], [0, 1])).toBeCloseTo(0);
    expect(sceneBall(selection(), BALL_KEY)).toEqual({
      position: [61, 0.11, 30], selected: true, raised: false, path: null, airborne: false,
    });
  });

  it('draws every object where the world scene puts it', () => {
    const at = (key: string, kind: 'person' | 'ball', position: [number, number, number], over: Partial<WorldObject> = {}): WorldObject => ({
      key, kind, class_name: null, team: null, image: null, source_frame: 'image', method: 'feet', to_world: null,
      alignment: { root: 'ground_contact', before_m: position, target_pitch_m: null, offset_m: 0, mode: 'exact', applied_m: [0, 0, 0] },
      corrections: [], position_m: position, pitch_m: [position[0], position[2]], height_m: position[1], facing_deg: null,
      uncertainty_m: null, body: null, notes: [], ...over,
    });
    const world: WorldScene = {
      schema_version: 1, dimensions: DIMENSIONS, projection: 'camera', camera: null, align: 'ground', approach: 'appearance',
      objects: [
        at('det_001', 'person', [90.5, 0, 30.2]),
        at('det_002', 'person', [88.3, 0.02, 31], {
          body: { approach: 'appearance', mesh: 'det_002', source_frame: 'camera', to_world: null, scene_offset_m: [0.3, 0, -0.1], stature_m: 1.8, scale: 1, quality: 0.7 },
        }),
        at('ball', 'ball', [61.2, 0.5, 30.1]),
      ],
      warnings: [],
    };
    const geometry = { positions: new Float32Array(3), normals: null, indices: new Uint32Array(3), confidence: null };
    const bodies = new Map([['det_002', { geometry, support: [88, 31] as const, quality: 0.7 }]]);
    const figures = new Map(sceneFigures(selection(), null, bodies, world).map((f) => [f.key, f]));
    expect(figures.get('det_001')!.position).toEqual([90.5, 0, 30.2]);
    expect(figures.get('det_001')!.bodyOffset).toEqual([0, 0, 0]);
    expect(figures.get('det_002')!.position).toEqual([88.3, 0.02, 31]);
    expect(figures.get('det_002')!.bodyOffset).toEqual([0.3, 0, -0.1]);
    // Not in the world scene yet: their pitch point.
    expect(figures.get('det_003')!.position).toEqual([85, 0, 30]);
    // A body the world scene (built with bodies) left out is not drawn: the
    // person stands where the world puts them, not where a stale mesh is.
    const withBodies: WorldScene = { ...world, objects: world.objects.map((o) => (o.key === 'det_002' ? { ...o, body: null } : o)) };
    const left = sceneFigures(selection(), null, bodies, withBodies).find((f) => f.key === 'det_002')!;
    expect(left.body).toBeNull();
    expect(left.position).toEqual([88.3, 0.02, 31]);
    // A world placement of a body that is not drawn is not used.
    expect(sceneFigures(selection(), null, null, world).find((f) => f.key === 'det_002')!.position).toEqual([88, 0, 30]);
    expect(sceneBall(selection(), null, world)).toEqual({
      position: [61.2, 0.5, 30.1], selected: false, raised: true, path: null, airborne: false,
    });
  });

  it('keeps a jumping player over their ground projection and draws the ball in the air on its path', () => {
    const jump: WorldObject = {
      key: 'det_001', kind: 'person', class_name: 'player', team: 0, image: null, source_frame: 'image', method: 'temporal',
      to_world: null,
      alignment: { root: 'ground_contact', before_m: [90, 0.4, 30], target_pitch_m: [90, 30], offset_m: 0, mode: 'exact', applied_m: [0, 0, 0] },
      corrections: [], position_m: [90, 0.4, 30], pitch_m: [90, 30], height_m: 0.4, facing_deg: 180, uncertainty_m: 0.3,
      body: null, notes: [],
      ground: { pitch_m: [90, 30], image: null, method: 'temporal', uncertainty_m: 0.3, airborne: true, airborne_height_m: 0.4 },
    };
    const path = [[60, 1.8, 30], [61.2, 2.3, 30.1], [62.4, 2.6, 30.2]] as [number, number, number][];
    const ball: WorldObject = {
      ...jump, key: 'ball', kind: 'ball', method: 'trajectory', position_m: [61.2, 2.3, 30.1], pitch_m: [61.2, 30.1],
      height_m: 2.3, facing_deg: null, ground: null,
      ball: {
        state: 'airborne', method: 'trajectory', height_m: 2.3, sigma_m: 0.3, automatic_state: 'airborne',
        automatic_height_m: 2.3, automatic_sigma_m: 0.3, hypotheses: [], notes: [],
        trajectory: {
          model: 'ballistic', pieces: ['ballistic', 'ballistic'], break_s: 0, frames: [99, 101], observations: 3,
          rms_px: 1, outliers: 0, flight_evidence: 40, position_m: [61.2, 2.3, 30.1], velocity_m_s: [30, 10, 2.5],
          speed_m_s: 31.7,
          path: path.map((q, i) => ({ frame_index: 99 + i, time_s: (i - 1) * 0.04, position_m: q, observed: true, error_px: 1 })),
        },
      },
    };
    const world: WorldScene = {
      schema_version: 1, dimensions: DIMENSIONS, projection: 'camera', camera: null, align: 'image', approach: null,
      objects: [jump, ball], warnings: [],
    };
    const f = sceneFigures(selection(), null, null, world).find((x) => x.key === 'det_001')!;
    expect(f.position).toEqual([90, 0.4, 30]);
    expect(f.airborne).toBe(true);
    // Its estimated facing, towards -x, wins over facing the ball.
    expect(f.rotation[1]).toBeCloseTo(yawOfFacing(180));
    expect(yawOfFacing(90)).toBeCloseTo(0);
    expect(sceneBall(selection(), null, world)).toEqual({
      position: [61.2, 2.3, 30.1], selected: false, raised: true, path, airborne: true,
    });
  });

  it('uses the calibration pitch size', () => {
    const p = scenePitch({ ...DIMENSIONS, length: 100, width: 64 });
    expect([p.length, p.width, p.penaltyAreaDepth, p.goalHeight]).toEqual([100, 64, 16.5, 2.44]);
  });

  it('looks through the calibrated camera', () => {
    // Behind the near touchline, 20 m up, looking across (-z) and 45° down.
    const s = Math.SQRT1_2;
    const view = sourceCameraView({
      position_m: [52.5, 20, 100],
      rotation_world_to_camera: [
        [1, 0, 0],
        [0, -s, s],
        [0, -s, -s],
      ],
      focal_px: 360,
      image_width: 1280,
      image_height: 720,
    });
    expect(view.target[0]).toBeCloseTo(52.5);
    expect(view.target[1]).toBeCloseTo(0);
    expect(view.target[2]).toBeCloseTo(80);
    expect(view.fov).toBeCloseTo(90);
    expect(view.aspect).toBeCloseTo(16 / 9);
    // The world scene's camera, when loaded: its own target and field of view.
    const camera = { position_m: [52.5, 20, 100] as const, rotation_world_to_camera: [[1, 0, 0], [0, -s, s], [0, -s, -s]] as const, focal_px: 360, image_width: 1280, image_height: 720 };
    const fromWorld = sourceCameraView(camera, {
      ...camera, forward: [0, -s, -s], up: [0, s, -s], right: [1, 0, 0], target_m: [52, 0, 81], lens_k: 0, fov_deg: [121, 89],
    });
    expect(fromWorld.target).toEqual([52, 0, 81]);
    expect(fromWorld.fov).toBe(89);
  });
});

describe('selection overlay', () => {
  it('tags the selected roles on the frame', () => {
    render(<SelectionOverlay width={1280} height={720} selection={selection()} selectedKey={null} />);
    const tagged = screen.getAllByTestId('selection-person').filter((g) => g.getAttribute('data-role'));
    expect(tagged.map((g) => g.getAttribute('data-key'))).toEqual(['det_000', 'det_001', 'det_002', 'det_003']);
    expect(screen.getByText('PASS det_000')).toBeInTheDocument();
    expect(screen.getByText('DEF det_002')).toBeInTheDocument();
    expect(screen.getByTestId('selection-ball')).toBeInTheDocument();
  });
});

let calls: string[] = [];
let bodies: unknown[] = [];
/** The offside answer once something of the calculation is corrected. */
let corrected: OffsideStatus | null = null;

function mockApi(initial: SelectionStatus) {
  calls = [];
  bodies = [];
  corrected = null;
  let current = initial;
  const reply = (body: unknown, code = 200) => ({ ok: code < 400, status: code, statusText: '', json: async () => body });
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: string, init?: RequestInit) => {
      const key = `${init?.method ?? 'GET'} ${String(input).split('?')[0]}`;
      calls.push(key);
      if (init?.body) bodies.push(JSON.parse(String(init.body)));
      const role = /^PUT \/api\/incidents\/[^/]+\/selection\/members\/([^/]+)\/role$/.exec(key);
      if (role && current.selection) {
        const body = JSON.parse(String(init!.body)) as { role: SelectionMember['role'] };
        current = ready({
          ...current.selection,
          members: current.selection.members.map((m) =>
            m.key === role[1] ? { ...m, role: body.role, source: 'corrected' } : m,
          ),
        });
        return reply(current);
      }
      if (/^(PUT|DELETE) \/api\/incidents\/[^/]+\/offside\//.test(key)) {
        corrected = key.startsWith('PUT') ? correctedStatus() : null;
        current = ready({ ...current.selection! });
        return reply(current);
      }
      switch (key) {
        case `GET /api/incidents/${ID}/teams`:
          return reply({ state: 'current', record: null });
        case `GET /api/incidents/${ID}/selection`:
          return reply(current);
        case `GET /api/incidents/${ID}/offside`: {
          const said = current.selection?.opponents_out_of_view ?? null;
          return reply(corrected ?? offsideStatus({ inputs: offsideInputs(said ?? 1, said !== null) }));
        }
        case `PUT /api/incidents/${ID}/selection/opponents-out-of-view`:
          current = ready({
            ...current.selection!,
            opponents_out_of_view: (JSON.parse(String(init!.body)) as { count: number }).count,
          });
          return reply(current);
        case `GET /api/incidents/${ID}/world`:
          return reply({ state: 'unavailable', reason: 'not in this test', scene: null, stored_at: null, stored_current: null });
        case `PUT /api/incidents/${ID}/selection/ball`:
        case `DELETE /api/incidents/${ID}/selection/ball/height`:
          return reply(current);
        case `PUT /api/incidents/${ID}/selection/attack/direction`:
          current = ready({
            ...current.selection!,
            attack: { ...current.selection!.attack, direction: 'left', direction_source: 'corrected' },
          });
          return reply(current);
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

describe('selection editor', () => {
  it('shows the suggestion: attack, roles and ball', async () => {
    mockApi(ready(selection()));
    render(<SelectionEditor incident={INCIDENT} />);
    const passer = await screen.findByRole('list', { name: 'Passer' });
    expect(within(passer).getByText('det_000')).toBeInTheDocument();
    const defenders = screen.getByRole('list', { name: 'Potentially relevant defenders' });
    expect(within(defenders).getAllByRole('button').map((b) => b.textContent)).toEqual([
      expect.stringContaining('det_002'),
      expect.stringContaining('det_003'),
    ]);
    const team = screen.getByRole('group', { name: 'Attacking team' });
    expect(within(team).getByRole('button', { name: /Team A/ })).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByText(/Suggested: the passer's \(det_000\) team/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Detected \(det_009\)/ })).toBeInTheDocument();
    expect(screen.getByText(/second-last opponent \(det_003\) at x 85.0 m/)).toBeInTheDocument();
  });

  it('picks the same person from the 3D scene and corrects their role', async () => {
    mockApi(ready(selection()));
    render(<SelectionEditor incident={INCIDENT} />);
    fireEvent.click(await screen.findByRole('button', { name: '3D det_003' }));
    const inspector = screen.getByRole('region', { name: 'Selected person det_003' });
    expect(within(inspector).getByText(/Suggested DEF: reason for det_003/)).toBeInTheDocument();
    fireEvent.click(within(inspector).getByRole('button', { name: /^None$/ }));
    await waitFor(() => expect(calls).toContain(`PUT /api/incidents/${ID}/selection/members/det_003/role`));
    expect(bodies).toContainEqual({ role: null });
    await waitFor(() =>
      expect(within(screen.getByRole('list', { name: 'Potentially relevant defenders' })).queryByText('det_003')).toBeNull(),
    );
    // The keyboard: A makes the selected person an attacker.
    fireEvent.keyDown(document, { key: 'a' });
    await waitFor(() => expect(bodies).toContainEqual({ role: 'attacker' }));
    expect(
      await within(screen.getByRole('list', { name: 'Attacking players' })).findByText('det_003'),
    ).toBeInTheDocument();
  });

  it('shows each attacker’s margin with its uncertainty and what can be said of it', async () => {
    mockApi(ready(selection()));
    render(<SelectionEditor incident={INCIDENT} />);
    const panel = await screen.findByRole('region', { name: 'Offside margins' });
    const shown = within(panel).getByRole('group', { name: 'Margin of det_001' });
    expect(shown).toHaveTextContent(/Indeterminate.*Estimated offside position\+8 cm.*Estimated uncertainty±15 cm.*85%/);
    expect(shown).toHaveTextContent(/Most forward: head, 1\.70 m up\. An arm reaches 31 cm further, and does not count/);
    expect(within(shown).getByRole('row', { name: /left foot/ })).toHaveTextContent('−12 cm');
    expect(within(shown).getByRole('row', { name: /Pitch calibration/ })).toHaveTextContent('±4.7 cm');
    expect(within(panel).getByText(/not a decision that an offence happened/)).toBeInTheDocument();
    expect(within(panel).getByText(/assumes one more opponent/)).toBeInTheDocument();
    expect(screen.getByLabelText('3D scene')).toHaveAttribute('data-plane', '88.4');
    // Another attacker's margin, by picking them.
    fireEvent.click(within(panel).getByRole('button', { name: /det_000.*−28\.4 m ±15 cm · Onside position/ }));
    expect(within(panel).getByRole('group', { name: 'Margin of det_000' })).toHaveTextContent('under 1%');
  });

  it('corrects the calculation in a folded section, and keeps the system’s estimate beside it', async () => {
    mockApi(ready(selection()));
    render(<SelectionEditor incident={INCIDENT} />);
    const summary = await screen.findByText('Correct the calculation by hand');
    expect(summary.closest('details')).not.toHaveAttribute('open');
    expect(screen.queryByRole('group', { name: 'The system’s estimate and yours' })).toBeNull();
    fireEvent.click(summary);
    // 16.6 m from the right goal line, 40 cm nearer to it.
    const distance = screen.getByLabelText('Boundary, metres from the goal line');
    expect(distance).toHaveValue(16.6);
    fireEvent.change(distance, { target: { value: '16.2' } });
    fireEvent.click(screen.getByRole('button', { name: 'Set' }));
    await waitFor(() => expect(bodies).toContainEqual({ x_m: 88.8 }));
    const both = await screen.findByRole('group', { name: 'The system’s estimate and yours' });
    expect(within(both).getByRole('row', { name: /^det_001/ })).toHaveTextContent(
      /\+8 cm ±15 cm, indeterminate.*−32 cm ±15 cm, onside position/,
    );
    expect(within(both).getByRole('row', { name: /^Boundary/ })).toHaveTextContent(/16\.60 m.*16\.20 m/);
    expect(within(both).getByText('The boundary is at x 88.80 m.')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Back to the calculated boundary' }));
    await waitFor(() => expect(calls).toContain(`DELETE /api/incidents/${ID}/offside/boundary`));
    await waitFor(() => expect(screen.queryByRole('group', { name: 'The system’s estimate and yours' })).toBeNull());
  });

  it('names the second-last opponent, the bodies and the part measured', async () => {
    mockApi(ready(selection()));
    render(<SelectionEditor incident={INCIDENT} />);
    fireEvent.click(await screen.findByText('Correct the calculation by hand'));
    fireEvent.change(screen.getByLabelText('Second-last opponent'), { target: { value: 'det_003' } });
    await waitFor(() => expect(bodies).toContainEqual({ key: 'det_003' }));
    const on = screen.getByLabelText('Everyone measured on');
    expect(within(on).getAllByRole('option').map((o) => o.textContent)).toEqual([
      'Automatic', 'Hybrid bodies', 'Appearance bodies', 'No bodies: where they stand',
    ]);
    await waitFor(() => expect(on).toBeEnabled());
    fireEvent.change(on, { target: { value: 'appearance' } });
    await waitFor(() => expect(bodies).toContainEqual({ bodies: 'appearance' }));
    // The attacker shown, until someone measured is picked.
    const part = screen.getByLabelText('det_001 measured at');
    await waitFor(() => expect(part).toBeEnabled());
    fireEvent.change(part, { target: { value: 'left foot' } });
    await waitFor(() => expect(calls).toContain(`PUT /api/incidents/${ID}/offside/parts/det_001`));
    expect(bodies).toContainEqual({ part: 'left foot' });
    fireEvent.click(screen.getByRole('button', { name: '3D det_003' }));
    expect(screen.getByLabelText('det_003 measured at')).toBeInTheDocument();
    // Marking waits for a click on the frame, and Escape leaves it.
    const mark = screen.getByRole('button', { name: 'Mark the left foot on the frame' });
    await waitFor(() => expect(mark).toBeEnabled());
    fireEvent.click(mark);
    expect(screen.getByRole('button', { name: /Click it on the frame/ })).toHaveAttribute('aria-pressed', 'true');
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.getByRole('button', { name: 'Mark the left foot on the frame' })).toHaveAttribute('aria-pressed', 'false');
  });

  it('writes margins in centimetres with their sign', () => {
    expect([0.124, -0.04, 0.004, -0.004, 12].map(signedCm)).toEqual(['+12 cm', '−4 cm', '0 cm', '0 cm', '+12.0 m']);
    expect([plusMinusCm(0.15), plusMinusCm(0.151)]).toEqual(['±15 cm', '±16 cm']);
    expect([0.999, 0.5, 0.001].map(chanceText)).toEqual(['over 99%', '50%', 'under 1%']);
  });

  it('shows the second-last opponent and the ball, and takes how many opponents are out of view', async () => {
    mockApi(ready(selection()));
    render(<SelectionEditor incident={INCIDENT} />);
    const panel = await screen.findByRole('region', { name: 'Second-last opponent and ball' });
    const list = await within(panel).findByRole('list', { name: 'Opponents from the goal line' });
    const rows = () => within(list).getAllByRole('button').map((b) => b.textContent);
    expect(rows()).toEqual([
      expect.stringMatching(/det_0022nd last.*16\.60 m · left foot, 0\.40 m up/),
      expect.not.stringContaining('2nd last'),
    ]);
    expect(within(panel).getByText(/assuming a goalkeeper out of view/)).toBeInTheDocument();
    expect(within(panel).getByText(/1\.92 m up · in the air/)).toBeInTheDocument();
    expect(within(panel).getByText(/27\.29 m further from the goal line/)).toBeInTheDocument();
    // Picking an opponent selects them everywhere.
    fireEvent.click(within(list).getByRole('button', { name: /det_003/ }));
    expect(screen.getByRole('region', { name: 'Selected person det_003' })).toBeInTheDocument();
    // Nobody out of view: the other one is second-last, measured again.
    const choice = within(panel).getByRole('group', { name: 'Opponents out of view behind them' });
    fireEvent.click(within(choice).getByRole('button', { name: '0' }));
    await waitFor(() => expect(rows()[1]).toContain('2nd last'));
    expect(bodies).toContainEqual({ count: 0 });
    expect(within(panel).getByText(/Set by you \(system: 1/)).toBeInTheDocument();
    expect(within(panel).queryByText(/assuming a goalkeeper/)).toBeNull();
  });

  it('gives a referee no role and sends the direction', async () => {
    mockApi(ready(selection()));
    render(<SelectionEditor incident={INCIDENT} />);
    fireEvent.click(await screen.findByRole('button', { name: '3D det_004' }));
    expect(screen.getByText(/A referee takes no offside role/)).toBeInTheDocument();
    expect(screen.queryByRole('group', { name: 'Role of det_004' })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: '← Left goal' }));
    await waitFor(() => expect(bodies).toContainEqual({ direction: 'left' }));
    expect(await screen.findByText(/Set by you \(system: the right goal/)).toBeInTheDocument();
  });

  it('selects the ball and says what is missing', async () => {
    mockApi(ready(selection(), { lost: 2 }));
    render(<SelectionEditor incident={INCIDENT} />);
    fireEvent.click(await screen.findByRole('button', { name: '3D ball' }));
    expect(screen.getByRole('region', { name: 'Selected ball' })).toBeInTheDocument();
    expect(screen.getByLabelText('Ball height in metres')).toHaveValue(0.11);
    expect(screen.getByText(/2 corrections no longer match/)).toBeInTheDocument();
  });

  it('shows the ball in the air, its readings, and lets its height be set', async () => {
    const reading: BallReconstruction = {
      state: 'airborne', method: 'trajectory', height_m: 2.31, sigma_m: 0.3, automatic_state: 'airborne',
      automatic_height_m: 2.31, automatic_sigma_m: 0.3, trajectory: null,
      hypotheses: [
        { kind: 'ground_plane', height_m: 0.11, sigma_m: 0, position_m: null, detail: 'On the pitch.' },
        { kind: 'ballistic', height_m: 2.31, sigma_m: 0.3, position_m: null, detail: 'In flight.' },
      ],
      notes: ['A note on the reading.'],
    };
    const s = selection();
    mockApi(ready({ ...s, ball: { ...s.ball!, height_m: 2.31, reconstruction: reading } }));
    render(<SelectionEditor incident={INCIDENT} />);
    fireEvent.click(await screen.findByRole('button', { name: '3D ball' }));
    const panel = screen.getByRole('region', { name: 'Selected ball' });
    expect(within(panel).getByText(/In the air, 2.31 ± 0.30 m up/)).toBeInTheDocument();
    expect(within(panel).getByText('A note on the reading.')).toBeInTheDocument();
    const readings = within(panel).getByRole('list', { name: "Readings of the ball's height" });
    // Back onto the pitch with the ground reading's "Use".
    fireEvent.click(within(within(readings).getByText('On the pitch').closest('li')!).getByRole('button', { name: 'Use' }));
    await waitFor(() => expect(calls).toContain(`PUT /api/incidents/${ID}/selection/ball`));
    expect(bodies.at(-1)).toEqual({ height_m: 0.11 });
    // The slider and the number move together.
    fireEvent.change(within(panel).getByLabelText('Ball height slider'), { target: { value: '3.5' } });
    expect(within(panel).getByLabelText('Ball height in metres')).toHaveValue(3.5);
    expect(within(panel).getByRole('button', { name: 'Click the pitch under the ball' })).toBeInTheDocument();
  });

  it('goes back to the system height after the user set one', async () => {
    const reading: BallReconstruction = {
      state: 'airborne', method: 'manual', height_m: 1.5, sigma_m: null, automatic_state: 'ground',
      automatic_height_m: 0.11, automatic_sigma_m: null, trajectory: null, hypotheses: [], notes: [],
    };
    const s = selection();
    mockApi(ready({ ...s, ball: { ...s.ball!, height_m: 1.5, source: 'corrected', reconstruction: reading } }));
    render(<SelectionEditor incident={INCIDENT} />);
    fireEvent.click(await screen.findByRole('button', { name: '3D ball' }));
    const panel = screen.getByRole('region', { name: 'Selected ball' });
    expect(within(panel).getByText('Height set by you: 1.50 m.')).toBeInTheDocument();
    expect(within(panel).getByText(/The system reads 0.11 m/)).toBeInTheDocument();
    fireEvent.click(within(panel).getByRole('button', { name: 'Back to the system’s height' }));
    await waitFor(() => expect(calls).toContain(`DELETE /api/incidents/${ID}/selection/ball/height`));
  });

  it('says why there is no selection yet', async () => {
    mockApi({ state: 'unavailable', reason: 'Calibrate the incident frame first.', inputs: null, corrected_at: null, lost: 0, selection: null });
    render(<SelectionEditor incident={INCIDENT} />);
    expect(await screen.findByRole('alert')).toHaveTextContent('Calibrate the incident frame first.');
  });
});
