import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { useState } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { framePixel } from '../../scene/virtual-camera';
import type { TrackedFrame } from '../../video/camera-track-api';
import type { WorldCamera } from '../../world/world-api';
import type { Work } from '../incident/work';
import { DevDoor } from './DevDoor';
import { closeDoor, reloadApp, watchDoor, withoutDev } from './door';
import { MomentLayers, throughFrame } from './MomentLayers';
import { fillPath, operationsOf, sample, type OpenApi } from './openapi';
import { DevSlot, fillSlots } from './slots';
import { NOTHING_SAVED, setDev } from './store';
import { Json } from './ui';
import { widened } from './WorldLayers';

vi.mock('./Dock', () => ({ default: () => <p>The tools</p> }));

const ID = `inc_${'a'.repeat(32)}`;
const KEYS = { key: 'D', code: 'KeyD', ctrlKey: true, altKey: true, shiftKey: true };
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

let unwatch: (() => void) | null = null;
beforeEach(() => {
  localStorage.clear();
  location.hash = '';
});
afterEach(() => {
  unwatch?.();
  unwatch = null;
  act(() => closeDoor(true));
  vi.restoreAllMocks();
});

describe('the address', () => {
  it('can end in /dev on every screen, and is then the app’s own again', () => {
    expect(withoutDev(`#/incident/${ID}/dev`)).toBe(`#/incident/${ID}`);
    expect(withoutDev(`#/incident/${ID}/pitch/dev`)).toBe(`#/incident/${ID}/pitch`);
    for (const hash of ['', '#/', '#/new?video=C%3A%2Fdev', `#/incident/${ID}`, `#/incident/${ID}/devices`]) expect(withoutDev(hash)).toBeNull();
  });

  it('never reaches the app with /dev on it', () => {
    history.replaceState(null, '', `#/incident/${ID}/teams/dev`);
    unwatch = watchDoor();
    expect(location.hash).toBe(`#/incident/${ID}/teams`);
    const seen: string[] = [];
    const app = () => seen.push(location.hash);
    window.addEventListener('hashchange', app);
    for (const hash of ['#/dev', '#/new/dev']) {
      history.replaceState(null, '', hash);
      act(() => void window.dispatchEvent(new HashChangeEvent('hashchange')));
    }
    window.removeEventListener('hashchange', app);
    expect(seen).toEqual(['#/', '#/new']);
  });
});

describe('the door', () => {
  const serve = (session: () => Response, key?: (body: { key: string }) => Response) =>
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_, init) => (init?.method === 'POST' ? key!(JSON.parse(String(init.body)) as { key: string }) : session()));
  function Counter() {
    const [n, setN] = useState(0);
    return <button type="button" onClick={() => setN(n + 1)}>Pressed {n}</button>;
  }
  const app = () => render(<DevDoor><Counter /></DevDoor>);
  const ask = () => {
    history.replaceState(null, '', '#/dev');
    act(() => void window.dispatchEvent(new HashChangeEvent('hashchange')));
  };

  it('is nothing until it is asked for, and the keys alone do not ask', async () => {
    const fetched = serve(() => json({}));
    unwatch = watchDoor();
    app();
    fireEvent.keyDown(document.body, KEYS);
    await act(async () => undefined);
    expect(fetched).not.toHaveBeenCalled();
    expect(document.body.textContent).toBe('Pressed 0');
  });

  it('says nothing where there are no developer tools', async () => {
    const fetched = serve(() => json({ detail: 'Not Found' }, 404));
    unwatch = watchDoor();
    app();
    ask();
    await waitFor(() => expect(fetched).toHaveBeenCalled());
    await act(async () => undefined);
    expect(document.body.textContent).toBe('Pressed 0');
    expect(screen.queryByLabelText('Key')).toBeNull();
  });

  it('asks for the key without a word, and opens under the app as it is', async () => {
    serve(() => json({ detail: 'Locked.' }, 401), ({ key }) => (key === 'right' ? json({ open: true }) : json({ detail: 'That is not the key.' }, 403)));
    unwatch = watchDoor();
    app();
    fireEvent.click(screen.getByText('Pressed 0'));
    ask();
    const field = await screen.findByLabelText('Key');
    expect(document.body.textContent).toBe('Pressed 1');
    fireEvent.change(field, { target: { value: 'wrong' } });
    fireEvent.submit(field.closest('form')!);
    expect(await screen.findByRole('alert')).toHaveTextContent('That is not the key.');
    fireEvent.change(field, { target: { value: 'right' } });
    fireEvent.submit(field.closest('form')!);
    expect(await screen.findByText('The tools')).toBeInTheDocument();
    // The app was not drawn anew, until it is asked to read everything again.
    expect(screen.getByText('Pressed 1')).toBeInTheDocument();
    act(() => reloadApp());
    expect(screen.getByText('Pressed 0')).toBeInTheDocument();
    expect(screen.getByText('The tools')).toBeInTheDocument();
    // From now on the keys close and open it, with nothing said when the browser is no longer let in.
    fireEvent.keyDown(document.body, KEYS);
    expect(screen.queryByText('The tools')).toBeNull();
    fireEvent.keyDown(document.body, { ...KEYS, altKey: false });
    fireEvent.keyDown(document.body, KEYS);
    await act(async () => undefined);
    expect(document.body.textContent).toBe('Pressed 0');
    expect(screen.queryByLabelText('Key')).toBeNull();
  });
});

describe('the slots in the app', () => {
  it('are empty unless the tools fill them', () => {
    render(<main><DevSlot name="footage" work={{ id: ID } as Work} u={2} /></main>);
    expect(screen.getByRole('main')).toBeEmptyDOMElement();
    let empty = () => {};
    act(() => { empty = fillSlots({ footage: ({ work, u }) => <p>{work.id} at {u}</p> }); });
    expect(screen.getByText(`${ID} at 2`)).toBeInTheDocument();
    act(() => empty());
    expect(screen.getByRole('main')).toBeEmptyDOMElement();
  });
});

/** Beside the pitch and turned towards a goal, with a lens that bends. */
const turn = (pan: number, tilt: number): WorldCamera['rotation_world_to_camera'] => {
  const [cp, sp, ct, st] = [Math.cos(pan), Math.sin(pan), Math.cos(tilt), Math.sin(tilt)];
  return [[cp, 0, sp], [-sp * st, -ct, cp * st], [sp * ct, -st, -cp * ct]];
};
const CAMERA = {
  position_m: [48, 13, 98], rotation_world_to_camera: turn(-0.5, 0.2), focal_px: 2400, image_width: 1280, image_height: 720, lens_k: 0.03, principal_point_px: [640, 360],
} as unknown as WorldCamera;

describe('what is drawn through a camera', () => {
  it('lands where the app’s own drawing does, for a frame of the video', () => {
    const { rotation_world_to_camera, focal_px, lens_k } = CAMERA;
    const map = throughFrame({ rotation_world_to_camera, focal_px, lens_k } as unknown as TrackedFrame, [48, 13, 98], 1280, 720);
    for (const [x, z] of [[16.5, 40], [5.5, 25], [30, 60]]) {
      const [mine, theirs] = [map(x, z)!, framePixel(CAMERA, [x, 0, z])!];
      expect(mine[0]).toBeCloseTo(theirs[0], 6);
      expect(mine[1]).toBeCloseTo(theirs[1], 6);
    }
    expect(map(48, 140)).toBeNull(); // behind it
  });

  it('keeps the frame where it was on a canvas of another shape', () => {
    const canvas = { width: 1100, height: 400 };
    const wide = widened(CAMERA, canvas);
    expect(wide.image_width / wide.image_height).toBeCloseTo(1100 / 400);
    const [dx, dy] = [(wide.image_width - 1280) / 2, (wide.image_height - 720) / 2];
    for (const p of [[16.5, 0, 40], [0, 2.44, 30], [30, 1.8, 60]] as const) {
      const [a, b] = [framePixel(CAMERA, p)!, framePixel(wide, p)!];
      expect(b[0] - dx).toBeCloseTo(a[0], 5);
      expect(b[1] - dy).toBeCloseTo(a[1], 5);
    }
  });
});

describe('the frames round the incident', () => {
  const box = { x_min: 10, y_min: 20, x_max: 40, y_max: 90 };
  const tracks = {
    result: {
      observations: [{ track_id: 7, frame_index: 12, detection: { id: 'det_1', box } }, { track_id: 8, frame_index: 13, detection: { id: 'det_1', box } }],
      untracked: [{ frame_index: 12, detection: { id: 'det_2', box } }],
    },
  };
  const draw = (frame: number) => render(<svg><MomentLayers moment={{ frame } as never} u={1} /></svg>);
  afterEach(() => act(() => setDev({ saved: NOTHING_SAVED, layers: {}, picking: null, person: null })));

  it('show who was followed in the frame on screen, and take a click on them', () => {
    setDev({ saved: { ...NOTHING_SAVED, tracks: tracks as never }, layers: { tracks: true } });
    const { container, unmount } = draw(12);
    expect([...container.querySelectorAll('text')].map((t) => t.textContent)).toEqual(['7']);
    // Those on no track are only there to be put on one.
    act(() => setDev({ picking: 'track' }));
    expect([...container.querySelectorAll('text')].map((t) => t.textContent)).toEqual(['7', 'no track']);
    fireEvent.pointerDown(container.querySelectorAll('rect[fill="transparent"]')[0]);
    expect(container.querySelector('rect[stroke="#fff"]')).not.toBeNull();
    unmount();
    expect(draw(14).container.querySelectorAll('rect')).toHaveLength(0);
  });
});

describe('the API tab', () => {
  const api: OpenApi = {
    paths: {
      '/api/things/{thing_id}/files/{name:path}': {
        put: {
          tags: ['things'], description: 'Change it.',
          parameters: [{ name: 'thing_id', in: 'path', required: true }, { name: 'size', in: 'query', schema: { default: 3 } }, { name: 'x-secret', in: 'header' }],
          requestBody: { content: { 'application/json': { schema: { $ref: '#/components/schemas/Change' } } } },
        },
      },
      '/api/things': { get: { summary: 'List', tags: ['things'] } },
    },
    components: { schemas: {
      Change: { type: 'object', required: ['kind', 'point', 'maybe', 'deep'], properties: { kind: { enum: ['a', 'b'] }, point: { type: 'array', prefixItems: [{ type: 'number' }, { type: 'number' }] }, maybe: { anyOf: [{ type: 'null' }, { type: 'string' }] }, deep: { $ref: '#/components/schemas/Change' }, left: { type: 'string' } } },
    } },
  };

  it('lists every route with a body to start from', () => {
    const [put, list] = operationsOf(api);
    expect([put.id, list.id]).toEqual(['put /api/things/{thing_id}/files/{name:path}', 'get /api/things']);
    expect(put.parameters.map((p) => p.name)).toEqual(['thing_id', 'size']);
    expect(list.body).toBeNull();
    const body = sample(put.body!, api) as Record<string, unknown>;
    expect(body).toMatchObject({ kind: 'a', point: [0, 0], maybe: '' });
    expect('left' in body).toBe(false); // and a record that holds itself comes to an end
  });

  it('fills in the address', () => {
    const [put] = operationsOf(api);
    expect(fillPath(put.path, put.parameters, { thing_id: 'a/b', name: 'c d', size: '' })).toBe('/api/things/a%2Fb/files/c%20d');
    expect(fillPath(put.path, put.parameters, { thing_id: '1', name: 'x', size: '5' })).toBe('/api/things/1/files/x?size=5');
  });
});

describe('JSON', () => {
  it('draws only what is opened, and long lists a part at a time', () => {
    render(<Json value={{ note: 'here', by: new Map([['det_001', { team: 1 }]]), act: () => 0, list: Array.from({ length: 450 }, (_, i) => i) }} />);
    expect(screen.getByText('"here"')).toBeInTheDocument();
    expect(screen.getByText('function')).toBeInTheDocument();
    expect(screen.queryByText('449')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: /^by/ }));
    expect(screen.getByRole('button', { name: /det_001/ })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /list/ }));
    const items = () => within(screen.getByRole('button', { name: /list/ }).closest('li')!).getAllByRole('listitem').length;
    expect(items()).toBe(201);
    act(() => screen.getByRole('button', { name: /Show more/ }).click());
    expect(items()).toBe(401);
  });
});
