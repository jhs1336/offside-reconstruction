import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { nextToLabel, placePoint, viewRegion, type PointLabel } from './pose-labels-api';
import { PoseLabelView } from './PoseLabelView';

const ORDER = ['head_top', 'nose', 'neck', 'left_ankle', 'right_ankle'];

describe('pose label helpers', () => {
  it('places a point once, in landmark order', () => {
    let points: PointLabel[] = [];
    points = placePoint(points, ORDER, { name: 'left_ankle', u: 1, v: 2, visible: true });
    points = placePoint(points, ORDER, { name: 'head_top', u: 3, v: 4, visible: true });
    points = placePoint(points, ORDER, { name: 'left_ankle', u: 5, v: 6, visible: false });
    expect(points).toEqual([
      { name: 'head_top', u: 3, v: 4, visible: true },
      { name: 'left_ankle', u: 5, v: 6, visible: false },
    ]);
  });

  it('moves on to the next landmark neither placed nor left out, wrapping', () => {
    const placed: PointLabel[] = [{ name: 'nose', u: 0, v: 0, visible: true }];
    expect(nextToLabel(ORDER, placed, 'head_top')).toBe('neck');
    expect(nextToLabel(ORDER, placed, 'right_ankle')).toBe('head_top');
    expect(nextToLabel(ORDER, placed, 'head_top', new Set(['neck', 'left_ankle']))).toBe('right_ankle');
    const all = ORDER.map((name) => ({ name, u: 0, v: 0, visible: true }));
    expect(nextToLabel(ORDER, all, 'nose')).toBeNull();
  });

  it('shows the box padded around, at least 0.8 as wide as tall', () => {
    expect(viewRegion([100, 100, 120, 200])).toEqual({ x: 46, y: 70, w: 128, h: 160 });
  });
});

describe('PoseLabelView', () => {
  let puts: { status: string; points: PointLabel[] }[] = [];
  let personGets = 0;
  let listGets = 0;
  const task = {
    id: 'p001',
    incident_id: 'inc_a',
    detection_id: 'det_000',
    class_name: 'player',
    box: [100, 100, 140, 200],
    overlap: 0.3,
    crowded: true,
  };

  beforeEach(() => {
    puts = [];
    personGets = 0;
    listGets = 0;
    const reply = (body: unknown) => ({ ok: true, status: 200, statusText: '', json: async () => body });
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: string, init?: RequestInit) => {
        const url = String(input);
        if (init?.method === 'PUT') {
          const body = JSON.parse(String(init.body));
          puts.push(body);
          return reply({ task, labels: { ...body, updated_at: 'now' } });
        }
        if (url.endsWith('/api/labels/pose')) {
          listGets += 1;
          return reply({
            landmarks: [...ORDER],
            created_at: 'then',
            tasks: [{ task, status: 'todo', points: 0, visible: 0 }],
          });
        }
        personGets += 1;
        return reply({
          task,
          labels: { schema_version: 1, task_id: 'p001', status: 'todo', points: [], note: '', updated_at: null },
        });
      }),
    );
    // jsdom has no layout: the canvas maps screen to frame pixels by a fixed offset.
    Object.defineProperty(SVGSVGElement.prototype, 'getScreenCTM', {
      configurable: true,
      value: () => ({ inverse: () => ({ a: 1, b: 0, c: 0, d: 1, e: 100, f: 100 }) }),
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('places landmarks in order, hidden with shift, leaves one out and marks the person done', async () => {
    render(<PoseLabelView active />);
    const canvas = await screen.findByTestId('pose-label-canvas');
    expect(screen.getByText(/crowded \(30% covered\)/)).toBeInTheDocument();

    fireEvent.pointerDown(canvas, { button: 0, clientX: 20, clientY: 1 });
    // A save, and the list refresh after it, do not reload the person and lose what follows.
    await waitFor(() => expect(puts).toHaveLength(1));
    await screen.findByText(/Saved\./);
    await waitFor(() => expect(listGets).toBe(2));
    await new Promise((resolve) => setTimeout(resolve, 20));
    fireEvent.pointerDown(canvas, { button: 0, clientX: 21, clientY: 8, shiftKey: true });
    fireEvent.keyDown(window, { key: 'x' });
    fireEvent.pointerDown(canvas, { button: 0, clientX: 15, clientY: 99 });
    expect(within(canvas).getAllByTestId('pose-label-point')).toHaveLength(3);
    fireEvent.keyDown(window, { key: 'Enter' });

    await waitFor(() => expect(puts.at(-1)?.status).toBe('done'));
    expect(puts.at(-1)?.points).toEqual([
      { name: 'head_top', u: 120, v: 101, visible: true },
      { name: 'nose', u: 121, v: 108, visible: false },
      { name: 'left_ankle', u: 115, v: 199, visible: true },
    ]);
    expect(personGets).toBe(1);
  });
});
