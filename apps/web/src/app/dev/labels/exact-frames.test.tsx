import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { nextOpen, type ExactAnswer, type ExactMoment } from '../../../labels/exact-labels-api';
import { ExactFrames } from './ExactFrames';

const moment = (id: string, first: number, answer: ExactAnswer | null = null): ExactMoment => ({ id, first, last: first + 8, width: 1920, height: 1080, at: [900, 500], answer });
let kept: ExactMoment[];
let sent: string[];
let goal: number | null;
let refuse = false;
beforeEach(() => {
  kept = [moment('x001', 100, { verdict: 'frame', frame: 103 }), moment('x002', 200), moment('x003', 300)];
  sent = [];
  goal = null;
  refuse = false;
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} });
  vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
    if (init?.method === 'PUT') {
      if (refuse) return new Response(JSON.stringify({ detail: 'The disk is full.' }), { status: 500, headers: { 'Content-Type': 'application/json' } });
      const answer = JSON.parse(String(init.body)) as ExactAnswer;
      const [id, set] = url.split('/').at(-1)!.split('?set=');
      sent.push(`${set === 'train' ? '' : `${set}: `}${id} ${answer.verdict} ${answer.frame}`);
      kept = kept.map((m) => (id === m.id ? { ...m, answer } : m));
    }
    return new Response(JSON.stringify({ moments: kept, goal }), { headers: { 'Content-Type': 'application/json' } });
  }));
});
afterEach(() => {
  cleanup(); // while there is still something to draw with
  vi.unstubAllGlobals();
});
const press = (key: string, more: object = {}) => fireEvent.keyDown(document.body, { key, ...more });
const here = () => screen.getAllByRole('button', { name: /^Frame \d+$/ }).findIndex((b) => b.getAttribute('aria-pressed') === 'true') + 1;

describe('marking exact frames', () => {
  it('goes on where it was left, a few keys to each, until all are done', async () => {
    render(<ExactFrames active />);
    expect(await screen.findByText('1 of 3')).toBeInTheDocument();
    expect(here()).toBe(5);
    press('ArrowRight');
    press('ArrowLeft', { shiftKey: true });
    expect(here()).toBe(1);
    press('ArrowRight');
    press('Enter');
    expect(await screen.findByText('2 of 3')).toBeInTheDocument();
    expect(here()).toBe(5);
    press('n');
    expect(await screen.findByText('All of them are marked.')).toBeInTheDocument();
    expect(sent).toEqual(['x002 frame 201', 'x003 nobody null']);
  });
  it('goes back to one, which says what was answered, and can be answered again', async () => {
    render(<ExactFrames active />);
    await screen.findByText('1 of 3');
    press('Backspace');
    expect(screen.getByText('You said: frame 4.')).toBeInTheDocument();
    expect(here()).toBe(4);
    expect(screen.queryByRole('button', { name: 'Back to the one before' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Cannot tell' }));
    await waitFor(() => expect(sent).toEqual(['x001 unclear null']));
  });
  it('stays where it is when an answer could not be saved', async () => {
    render(<ExactFrames active />);
    await screen.findByText('1 of 3');
    refuse = true;
    press('Enter');
    expect(await screen.findByText(/Not saved: The disk is full/)).toBeInTheDocument();
    expect(screen.getByText('1 of 3')).toBeInTheDocument();
    refuse = false;
    press('Enter');
    await waitFor(() => expect(sent).toEqual(['x002 frame 204']));
  });
  it('leaves the keys alone while another tool is open, and says when there is nothing to mark', async () => {
    const { rerender } = render(<ExactFrames active />);
    await screen.findByText('1 of 3');
    rerender(<ExactFrames active={false} />);
    press('Enter');
    await act(async () => undefined);
    expect(sent).toEqual([]);
    kept = [];
    render(<ExactFrames active />);
    expect(await screen.findByText(/There are none to mark yet/)).toBeInTheDocument();
  });
  it('says when enough are marked, and goes on with the rest', async () => {
    goal = 2;
    render(<ExactFrames active />);
    expect(await screen.findByText('1 of 2')).toBeInTheDocument();
    expect(screen.queryByText('That is enough.')).not.toBeInTheDocument();
    press('Enter');
    expect(await screen.findByText('That is enough.')).toBeInTheDocument();
    expect(screen.getByText(/1 more are there/)).toBeInTheDocument();
    press('Enter');
    expect(await screen.findByText('All of them are marked.')).toBeInTheDocument();
    expect(screen.getByRole('progressbar', { name: 'Passes marked' })).toHaveValue(2);
    expect(screen.queryByText('That is enough.')).not.toBeInTheDocument();
  });
  it('keeps the passes to learn from and those to check with apart', async () => {
    render(<ExactFrames active />);
    await screen.findByText('1 of 3');
    expect(screen.getByRole('button', { name: 'Training' })).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(screen.getByRole('button', { name: 'Checking' }));
    expect(await screen.findByText(/It never learns from them/)).toBeInTheDocument();
    await screen.findByText('1 of 3');
    press('Enter');
    await waitFor(() => expect(sent).toEqual(['score: x002 frame 204']));
  });
  it('finds the next open one, from the start again if need be', () => {
    const [a, b, c] = kept;
    expect(nextOpen([a, b, c], 0)).toBe(1);
    expect(nextOpen([b, a, { ...c, answer: a.answer }], 2)).toBe(0);
    expect(nextOpen([a], 0)).toBeNull();
  });
});
