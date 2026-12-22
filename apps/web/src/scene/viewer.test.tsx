import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { OffsideSelection } from '../selection/selection-api';
import type { FinalScene, FinalSceneStatus, SceneListEntry } from '../world/scene-api';
import type { WorldObject, WorldScene } from '../world/world-api';
import type { OffsideStatus } from '../offside/offside-api';
import { correctedStatus, offsideStatus } from '../test/offside';
import type { ScenePlane } from './IncidentScene';
import { Viewer } from './Viewer';

// WebGL is not available in jsdom: the 3D scene is a list of its objects
// (each a button that picks it, as a click in the scene would) and the
// props it was given.
vi.mock('./IncidentScene', () => ({
  IncidentScene: ({
    selection,
    onPick,
    plane,
    offside,
    bodies,
    fitHeight,
    corner,
  }: {
    selection: OffsideSelection;
    onPick: (key: string) => void;
    plane: number | null;
    offside: ScenePlane;
    bodies: ReadonlyMap<string, unknown> | null;
    fitHeight: string;
    corner: React.ReactNode;
  }) => (
    <div
      aria-label="3D scene"
      data-plane={plane ?? 'none'}
      data-label={offside.label}
      data-band={offside.band ?? 'none'}
      data-system={offside.systemX ?? 'none'}
      data-distances={offside.distances.filter((d) => d.shown).map((d) => `${d.key} ${d.text}`).join('; ')}
      data-bodies={bodies?.size ?? 0}
      data-fit={fitHeight}
    >
      {corner}
      <button type="button" onClick={() => onPick('offside_line')}>
        3D plane
      </button>
      {selection.people.map((p) => (
        <button key={p.key} type="button" onClick={() => onPick(p.key)}>
          3D {p.key}
        </button>
      ))}
    </div>
  ),
}));

const ID = 'inc_' + 'a'.repeat(32);

const ENTRY: SceneListEntry = {
  id: ID, file_name: 'match.mkv', time_s: 12.5, frame_index: 312, calibration: true, detections: true,
  camera_track: true, player_tracks: true, ball_track: true, bodies: ['hybrid'], stored_at: null,
};

function person(key: string, x: number): WorldObject {
  return {
    key, kind: 'person', class_name: 'player', team: 0, image: [100, 100], source_frame: 'image', method: 'feet',
    to_world: null, alignment: { root: 'ground_contact', before_m: [x, 0, 30], target_pitch_m: [x, 30], offset_m: 0, mode: 'exact', applied_m: [0, 0, 0] },
    corrections: [], position_m: [x, 0, 30], pitch_m: [x, 30], height_m: 0, facing_deg: 90, uncertainty_m: 0.3,
    body: null, notes: [],
  } as unknown as WorldObject;
}

/** What the scene's calibration knows of the pitch (undefined: an older scene). */
let pitchKnowledge: unknown = undefined;
/** The scene's offside estimate (undefined: stored before it was kept). */
let offsideOf: OffsideStatus | null | undefined = undefined;

function scene(): FinalScene {
  const world = {
    schema_version: 1, dimensions: { length: 105, width: 68 }, pitch: pitchKnowledge, projection: 'camera', camera: null, goals: [],
    align: 'image', approach: null, objects: [person('det_000', 20), person('det_001', 25)], warnings: [],
  } as unknown as WorldScene;
  const selection = {
    people: [
      { key: 'det_000', class_name: 'player', team: 0, box: { x1: 90, y1: 40, x2: 110, y2: 100 }, image: [100, 100], pitch_m: [20, 30] },
      { key: 'det_001', class_name: 'player', team: 1, box: { x1: 190, y1: 40, x2: 210, y2: 100 }, image: [200, 100], pitch_m: [25, 30] },
    ],
    ball: null,
    members: [{ key: 'det_001', role: 'defender' }],
    line: { by: 'second_last_opponent', key: 'det_001', x_m: 25, depth_m: 25 },
    kits: [],
    attack: { direction: 'left' },
  } as unknown as OffsideSelection;
  return {
    schema_version: 1,
    incident: { id: ID, video_file_name: 'match.mkv', frame_index: 312, time_s: 12.5, frame_width: 1280, frame_height: 720, selection_method: 'manual_frame_selection' },
    frame_url: `/api/incidents/${ID}/frame`,
    selection,
    world,
    reprojection: null,
    bodies: null,
    components: [
      { name: 'camera', label: 'Camera model', state: 'ok', detail: '13.5 m up.' },
      { name: 'bodies', label: 'Body models', state: 'missing', detail: 'No current body reconstruction.' },
      { name: 'offside_reference', label: 'Offside boundary', state: 'ok', detail: '16.60 m from the right goal line.' },
    ],
    offside: offsideOf,
    checks: [{ kind: 'overlap', severity: 'warning', keys: ['det_000', 'det_001'], value: 0.2, detail: 'det_000 and det_001 stand 0.20 m apart.' }],
  };
}

let calls: string[] = [];

function mockApi() {
  calls = [];
  let stored: string | null = null;
  const reply = (body: unknown, code = 200) => ({ ok: code < 400, status: code, statusText: '', json: async () => body });
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: string, init?: RequestInit) => {
      const url = String(input);
      calls.push(`${init?.method ?? 'GET'} ${url}`);
      if (url === '/api/scenes') return reply([ENTRY]);
      if (url.startsWith(`/api/incidents/${ID}/scene?`)) {
        if (init?.method === 'POST') {
          stored = '2026-12-07T12:00:00Z';
          return reply({ schema_version: 1, incident_id: ID, created_at: stored, scene: scene() });
        }
        const status: FinalSceneStatus = { state: 'ready', reason: null, requested: 'auto', scene: scene(), stored_at: stored, stored_current: stored !== null };
        return reply(status);
      }
      return reply({ detail: 'not found' }, 404);
    }),
  );
}

class LoadingImage {
  onload: (() => void) | null = null;
  set src(_: string) {
    queueMicrotask(() => this.onload?.());
  }
}

beforeEach(() => {
  pitchKnowledge = undefined;
  offsideOf = offsideStatus();
  mockApi();
  vi.stubGlobal('Image', LoadingImage);
});
afterEach(() => vi.unstubAllGlobals());

describe('3D viewer', () => {
  it('loads an incident’s final scene with what it is made of and its checks', async () => {
    render(<Viewer />);
    fireEvent.click(await screen.findByRole('button', { name: /match\.mkv/ }));
    const parts = await screen.findByRole('region', { name: 'What the scene is made of' });
    expect(within(parts).getByText('Camera model')).toBeInTheDocument();
    expect(within(parts).getByText('No current body reconstruction.')).toBeInTheDocument();
    // The plane is at the calculated boundary, not at the selection's rough line.
    const view = screen.getByLabelText('3D scene');
    expect(view).toHaveAttribute('data-plane', '88.4');
    expect(view).toHaveAttribute('data-label', 'Offside boundary · det_002, left foot');
    expect(view).toHaveAttribute('data-distances', 'det_001 +8 cm ±15 cm');
    expect(view).toHaveAttribute('data-band', '0.15');
    expect(view).toHaveAttribute('data-system', 'none');
    expect(screen.getByText('x 88.40 m')).toBeInTheDocument();
    // With the margins and what can be said of them.
    const margins = screen.getByRole('region', { name: 'Offside margins' });
    expect(within(margins).getByRole('group', { name: 'Margin of det_001' })).toHaveTextContent(/Indeterminate.*±15 cm/);
    expect(screen.getByText(/1 warning/)).toBeInTheDocument();
    expect(calls).toContain(`GET /api/incidents/${ID}/scene?approach=auto`);
  });

  it('inspects what is picked in 3D or from a check', async () => {
    render(<Viewer />);
    fireEvent.click(await screen.findByRole('button', { name: /match\.mkv/ }));
    fireEvent.click(await screen.findByRole('button', { name: '3D det_001' }));
    const inspector = screen.getByRole('region', { name: 'Selected object' });
    expect(within(inspector).getByText('Defender')).toBeInTheDocument();
    expect(within(inspector).getByText(/x 25\.00 · y 0\.00 · z 30\.00 m/)).toBeInTheDocument();
    expect(within(inspector).getByText('det_000 and det_001 stand 0.20 m apart.')).toBeInTheDocument();
    fireEvent.click(within(inspector).getByRole('button', { name: 'Clear' }));
    fireEvent.click(screen.getByRole('button', { name: 'det_000 and det_001 stand 0.20 m apart.' }));
    expect(within(screen.getByRole('region', { name: 'Selected object' })).getByText('det_000')).toBeInTheDocument();
  });

  it('selects the plane, and shows the system’s boundary beside a corrected one', async () => {
    offsideOf = correctedStatus();
    render(<Viewer />);
    fireEvent.click(await screen.findByRole('button', { name: /match\.mkv/ }));
    fireEvent.click(await screen.findByRole('button', { name: '3D plane' }));
    const inspector = screen.getByRole('region', { name: 'Selected object' });
    expect(within(inspector).getByText('placed by you')).toBeInTheDocument();
    expect(within(inspector).getByText('x 88.40 m, det_002, left foot')).toBeInTheDocument();
    expect(screen.getByLabelText('3D scene')).toHaveAttribute('data-system', '88.4');
    expect(screen.getByRole('group', { name: 'The system’s estimate and yours' })).toBeInTheDocument();
    // Hidden, it is no longer selected.
    fireEvent.click(within(screen.getByRole('region', { name: 'Display' })).getByLabelText('Offside plane'));
    expect(screen.queryByRole('region', { name: 'Selected object' })).toBeNull();
  });

  it('draws no plane without an estimate, and says why', async () => {
    offsideOf = undefined;
    render(<Viewer />);
    fireEvent.click(await screen.findByRole('button', { name: /match\.mkv/ }));
    expect(await screen.findByText(/stored before the offside estimate was kept/)).toBeInTheDocument();
    expect(screen.getByLabelText('3D scene')).toHaveAttribute('data-plane', 'none');
  });

  it('builds the live scene again on coming back to the tab', async () => {
    const { rerender } = render(<Viewer active />);
    fireEvent.click(await screen.findByRole('button', { name: /match\.mkv/ }));
    await screen.findByLabelText('3D scene');
    const loads = () => calls.filter((c) => c.includes('/scene?approach=auto')).length;
    expect(loads()).toBe(1);
    rerender(<Viewer active={false} />);
    offsideOf = correctedStatus();
    rerender(<Viewer active />);
    await waitFor(() => expect(screen.getByLabelText('3D scene')).toHaveAttribute('data-plane', '88.8'));
    expect(loads()).toBe(2);
  });

  it('moves the plane, asks for other bodies and stores the scene', async () => {
    render(<Viewer />);
    fireEvent.click(await screen.findByRole('button', { name: /match\.mkv/ }));
    await screen.findByLabelText('3D scene');
    fireEvent.change(screen.getByLabelText('Offside plane x'), { target: { value: '30' } });
    const view = screen.getByLabelText('3D scene');
    expect(view).toHaveAttribute('data-plane', '30');
    // Moved, it is not the boundary, and nothing is measured to it.
    expect(view).toHaveAttribute('data-label', 'Plane at x 30.00 m, not the boundary');
    expect(view).toHaveAttribute('data-distances', '');
    expect(view).toHaveAttribute('data-band', 'none');
    fireEvent.click(screen.getByRole('button', { name: 'To the boundary' }));
    expect(view).toHaveAttribute('data-plane', '88.4');
    fireEvent.click(screen.getByLabelText(/Every attacker’s distance/));
    expect(view.getAttribute('data-distances')).toContain('det_000 −28.4 m');
    fireEvent.click(screen.getByLabelText('Distances to the plane'));
    expect(view).toHaveAttribute('data-distances', '');
    fireEvent.click(within(screen.getByRole('region', { name: 'Display' })).getByLabelText('Offside plane'));
    expect(screen.getByLabelText('3D scene')).toHaveAttribute('data-plane', 'none');

    fireEvent.change(screen.getByLabelText('Bodies'), { target: { value: 'none' } });
    await waitFor(() => expect(calls).toContain(`GET /api/incidents/${ID}/scene?approach=none`));
    fireEvent.click(await screen.findByRole('button', { name: 'Store this scene' }));
    await waitFor(() => expect(calls).toContain(`POST /api/incidents/${ID}/scene?approach=none`));
    expect(await screen.findByText('Stored scene is current')).toBeInTheDocument();
  });

  it('fills the page with the 3D scene, and goes back with Esc', async () => {
    render(<Viewer />);
    fireEvent.click(await screen.findByRole('button', { name: /match\.mkv/ }));
    const scene = await screen.findByLabelText('3D scene');
    fireEvent.click(screen.getByRole('button', { name: 'Fill the page with the 3D scene' }));
    expect(scene.parentElement).toHaveClass('viewer-page__view--expanded');
    expect(scene).toHaveAttribute('data-fit', 'calc(100vh - 72px)');
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(scene.parentElement).not.toHaveClass('viewer-page__view--expanded');
    fireEvent.click(screen.getByRole('button', { name: 'Fill the page with the 3D scene' }));
    fireEvent.click(screen.getByRole('button', { name: 'Back to the page' }));
    expect(scene).toHaveAttribute('data-fit', '68vh');
  });
});

describe('a pitch whose length is not known', () => {
  it('says the length is assumed and which goal line positions are exact from', async () => {
    pitchKnowledge = { length_known: false, width_known: true, anchor_end: 'right' };
    render(<Viewer />);
    fireEvent.click(await screen.findByRole('button', { name: /match\.mkv/ }));
    expect(await screen.findByTestId('assumed-length')).toHaveTextContent(
      /105 m is assumed: positions are exact from the right goal line/,
    );
  });

  it('says nothing when the length is known', async () => {
    pitchKnowledge = { length_known: true, width_known: true, anchor_end: 'right' };
    render(<Viewer />);
    fireEvent.click(await screen.findByRole('button', { name: /match\.mkv/ }));
    await screen.findByRole('region', { name: 'What the scene is made of' });
    expect(screen.queryByTestId('assumed-length')).toBeNull();
  });
});
