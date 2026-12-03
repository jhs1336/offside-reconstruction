import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import {
  addSeen,
  adjacentFrame,
  adjacentLabel,
  markContact,
  nearestSuggestion,
  pendingSuggestions,
  removeContact,
  seenCount,
  updateContact,
  type ContactLabel,
  type ContactSuggestion,
} from './contact-labels-api';
import { ContactLabelOverlay } from './ContactLabelOverlay';
import { ContactLabelView } from './ContactLabelView';

const label = (frame: number, change: Partial<ContactLabel> = {}): ContactLabel => ({
  frame,
  kind: 'foot',
  visible_contact: true,
  sure: true,
  gt_track_id: null,
  ...change,
});

describe('contact label editing', () => {
  it('marks a new contact in frame order', () => {
    const out = markContact([label(30), label(10)], 20, 'head');
    expect(out.map((l) => l.frame)).toEqual([10, 20, 30]);
    expect(out[1]).toMatchObject({ kind: 'head', sure: true, visible_contact: true, gt_track_id: null });
  });

  it('changes the kind of an existing contact and keeps its flags', () => {
    const out = markContact([label(20, { sure: false, gt_track_id: 7 })], 20, 'body');
    expect(out).toEqual([label(20, { kind: 'body', sure: false, gt_track_id: 7 })]);
  });

  it('removes and updates one frame only', () => {
    const labels = [label(1), label(2)];
    expect(removeContact(labels, 1)).toEqual([label(2)]);
    expect(updateContact(labels, 2, { sure: false })).toEqual([label(1), label(2, { sure: false })]);
  });

  it('finds the next and previous contact', () => {
    const labels = [label(5), label(50), label(500)];
    expect(adjacentLabel(labels, 50, 1)).toBe(500);
    expect(adjacentLabel(labels, 50, -1)).toBe(5);
    expect(adjacentLabel(labels, 500, 1)).toBeNull();
    expect(adjacentLabel(labels, 0, -1)).toBeNull();
  });
});

describe('ContactLabelOverlay', () => {
  it('draws the people, the ball and the contact tag', () => {
    render(
      <ContactLabelOverlay
        width={1920}
        height={1080}
        frame={1}
        ball={[[100, 100], [110, 100], null, [130, 100]]}
        people={[
          { track_id: 4, class_name: 'player', team: 'left', box: [80, 40, 120, 140] },
          { track_id: 9, class_name: 'player', team: 'right', box: [300, 40, 340, 140] },
        ]}
        label={label(1, { gt_track_id: 4, sure: false })}
        trail
      />,
    );
    expect(screen.getAllByTestId('label-person')).toHaveLength(2);
    expect(screen.getByTestId('label-ball')).toBeTruthy();
    expect(screen.getByText('CONTACT foot?')).toBeTruthy();
    expect(screen.getByText('#4')).toBeTruthy();
  });

  it('draws no ball where none is annotated', () => {
    render(<ContactLabelOverlay width={1920} height={1080} frame={2} ball={[null, null, null]} people={[]} label={null} trail />);
    expect(screen.queryByTestId('label-ball')).toBeNull();
  });
});

const suggestion = (frame: number, change: Partial<ContactSuggestion> = {}): ContactSuggestion => ({
  frame,
  confidence: 0.8,
  shown: true,
  kind: 'pass',
  part: 'right_foot',
  onset: false,
  ...change,
});

describe('suggestions and seen frames', () => {
  it('keeps the suggestions not dismissed and with no label near', () => {
    const all = [suggestion(10), suggestion(30), suggestion(60)];
    const pending = pendingSuggestions(all, [label(12)], [60], 3);
    expect(pending.map((s) => s.frame)).toEqual([30]);
    expect(pendingSuggestions(all, [label(14)], [], 3).map((s) => s.frame)).toEqual([10, 30, 60]);
  });

  it('finds the nearest suggestion within the radius', () => {
    const pending = [suggestion(10), suggestion(16)];
    expect(nearestSuggestion(pending, 12, 3)?.frame).toBe(10);
    expect(nearestSuggestion(pending, 14, 3)?.frame).toBe(16);
    expect(nearestSuggestion(pending, 40, 3)).toBeNull();
  });

  it('steps between any marks', () => {
    expect(adjacentFrame([5, 40, 20], 20, 1)).toBe(40);
    expect(adjacentFrame([5, 40, 20], 20, -1)).toBe(5);
  });

  it('merges the frames looked at into ranges', () => {
    let seen = addSeen([], 0);
    for (const f of [1, 2, 5, 3, 4, 9]) seen = addSeen(seen, f);
    expect(seen).toEqual([
      [0, 5],
      [9, 9],
    ]);
    expect(seenCount(seen, 8)).toBe(6);
  });
});

class LoadingImage {
  complete = false;
  naturalWidth = 0;
  private listeners: (() => void)[] = [];
  addEventListener(_type: string, fn: () => void) {
    this.listeners.push(fn);
  }
  removeEventListener() {}
  set src(_value: string) {
    queueMicrotask(() => {
      this.complete = true;
      this.naturalWidth = 1;
      for (const fn of this.listeners) fn();
    });
  }
}

describe('ContactLabelView', () => {
  let puts: { labels: ContactLabel[]; dismissed: number[] }[] = [];

  beforeEach(() => {
    puts = [];
    vi.stubGlobal('Image', LoadingImage);
    const reply = (body: unknown) => ({ ok: true, status: 200, statusText: '', json: async () => body });
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: string, init?: RequestInit) => {
        const url = String(input);
        if (init?.method === 'PUT') {
          const body = JSON.parse(String(init.body));
          puts.push(body);
          return reply({ split: 'valid', clip: 'SNGS-021', frames_labelled: 50, ...body });
        }
        if (url.endsWith('/clips'))
          return reply([
            { split: 'valid', clip: 'SNGS-021', match: null, frames_labelled: 50, labels: 0, complete: false, seen_frames: 0 },
          ]);
        const frame = /\/frames\/(\d+)$/.exec(url);
        if (frame) return reply({ frame: Number(frame[1]), people: [], ball: null });
        return reply({
          split: 'valid',
          clip: 'SNGS-021',
          match: null,
          fps: 25,
          width: 1920,
          height: 1080,
          frames_labelled: 50,
          ball: Array(50).fill(null),
          labels: { split: 'valid', clip: 'SNGS-021', frames_labelled: 50, complete: false, labels: [], dismissed: [], seen: [] },
          suggestions: [suggestion(10), suggestion(30, { confidence: 0.2, shown: false, kind: 'touch' })],
          suggestions_source: null,
          suggestion_radius: 3,
        });
      }),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('steps to suggestions, takes one up with a label and dismisses another', async () => {
    render(<ContactLabelView active />);
    const select = await screen.findByRole('combobox', { name: /valid/ });
    await screen.findByRole('option', { name: /SNGS-021/ });
    fireEvent.change(select, { target: { value: 'SNGS-021' } });
    await screen.findByText(/2 of 2 still to check/);

    fireEvent.keyDown(window, { key: 'n' });
    await screen.findByText(/position 10\).*suggested: pass, right foot, 80% \(here\)/);
    fireEvent.keyDown(window, { key: 'ArrowRight' });
    await screen.findByText(/position 11\).*\(1 frame earlier\)/);
    fireEvent.keyDown(window, { key: 'f' });
    await waitFor(() => expect(puts.at(-1)?.labels.map((l) => l.frame)).toEqual([11]));
    await screen.findByText(/1 of 2 still to check/);

    fireEvent.keyDown(window, { key: 'n' });
    await screen.findByText(/position 30\)/);
    fireEvent.keyDown(window, { key: 'x' });
    await waitFor(() => expect(puts.at(-1)?.dismissed).toEqual([30]));
    expect(puts.at(-1)?.labels.map((l) => l.frame)).toEqual([11]);
    await screen.findByText(/0 of 2 still to check/);
  });
});
