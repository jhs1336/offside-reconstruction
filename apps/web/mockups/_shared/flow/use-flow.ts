/**
 * The process the newer mockups share: six steps in order. A step opens once
 * the ones before it are done, and changing something in an earlier step
 * marks the later ones out of date. `#bodies` in the address opens at a step
 * with everything before it done.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { attackers, people, steps, useMock, type StepId } from '../data';

export type StepState = 'done' | 'open' | 'locked' | 'stale';
export type Picture = 'footage' | '3d';
export interface Layout {
  readonly show: Picture | 'both';
  /** How two pictures share the space: stacked, side by side, or one in a window over the other. */
  readonly arrange: 'stacked' | 'side' | 'window';
  /** The large (or first) picture when both show. */
  readonly main: Picture;
  /** The first picture's share when they share the space. */
  readonly split: number;
  /** The window: where it sits in the free space (0 to 1 each way) and its width in pixels. */
  readonly window: { readonly x: number; readonly y: number; readonly width: number };
}

const indexOf = (id: StepId) => steps.findIndex((s) => s.id === id);
const BODIES = indexOf('bodies');
const LAST = steps.length - 1;
const startStep = () => Math.max(0, steps.findIndex((s) => `#${s.id}` === location.hash));

export function useFlow(withBodies: Pick<Layout, 'arrange' | 'main'>) {
  const m = useMock('behind');
  const { setStep, setSelected } = m;
  const [at, setAt] = useState(startStep);
  /** Steps confirmed so far; the one after them is open. */
  const [done, setDone] = useState(startStep);
  /** The first out-of-date step, and what was changed. */
  const [stale, setStale] = useState<{ readonly from: number; readonly what: string } | null>(null);
  const [built, setBuilt] = useState(() => startStep() > BODIES);
  /** People rebuilt so far, while the bodies are being made. */
  const [building, setBuilding] = useState<number | null>(null);
  const [person, setPersonKey] = useState('det_010');
  const [layout, setLayout] = useState<Layout>({
    show: 'both',
    split: 0.5,
    window: { x: 1, y: 1, width: 400 },
    ...withBodies,
  });
  const timer = useRef(0);

  useEffect(() => {
    setStep(steps[at].id);
    history.replaceState(null, '', `#${steps[at].id}`);
    // Only when the step changes: setStep also goes back to the chosen frame.
  }, [at]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => clearInterval(timer.current), []);

  const stateOf = (i: number): StepState =>
    i > done ? 'locked' : stale !== null && i >= stale.from && i <= done ? 'stale' : i < done ? 'done' : 'open';
  const isStale = stateOf(at) === 'stale';
  const redo = stale !== null && stale.from < at ? `Update ${steps[stale.from].name} to ${steps[at].name}` : `Update ${steps[at].name}`;

  /** Bodies take a while: count people until everyone is there. */
  const build = useCallback((upTo: number = BODIES) => {
    clearInterval(timer.current);
    setBuilding(0);
    let n = 0;
    timer.current = window.setInterval(() => {
      n += 1;
      setBuilding(n);
      if (n < people.length) return;
      clearInterval(timer.current);
      setBuilding(null);
      setBuilt(true);
      setStale((s) => (s && s.from <= upTo ? { ...s, from: upTo + 1 } : s));
    }, 330);
  }, []);
  const stop = () => {
    clearInterval(timer.current);
    setBuilding(null);
  };
  /** Redo what is out of date, from the first such step up to this one. */
  const refresh = () => {
    if (stale !== null && stale.from <= BODIES && at >= BODIES) build(at);
    else setStale((s) => (s && at + 1 <= done ? { ...s, from: at + 1 } : null));
  };
  /** Something in this step was changed by hand. */
  const change = (what: string) => {
    // A new body method leaves the bodies themselves out of date; the others only what follows.
    const from = at === BODIES ? at : at + 1;
    if (at < done || (at === BODIES && built)) setStale((s) => ({ from: Math.min(s?.from ?? Infinity, from), what }));
  };

  const needsBuild = at === BODIES && !built;
  return {
    ...m,
    at,
    done,
    stateOf,
    stale,
    isStale,
    /** What the button that redoes it says. */
    redo,
    built,
    building,
    build: () => build(),
    stop,
    refresh,
    change,
    needsBuild,
    /** What to draw on the footage: no skeletons until the bodies exist. */
    overlay: (building !== null || (steps[at].id === 'bodies' && !built) ? 'teams' : steps[at].id) as StepId,
    last: at === LAST,
    canNext: !needsBuild && building === null && !isStale && at < LAST,
    go: (i: number) => {
      if (i >= 0 && i <= done && building === null) setAt(i);
    },
    next: () => {
      if (stale !== null && stale.from > done) setStale(null);
      setDone((d) => Math.max(d, at + 1));
      setAt(at + 1);
    },
    person,
    setPerson: (key: string) => {
      setPersonKey(key);
      if (attackers.some((a) => a.key === key)) setSelected(key);
    },
    layout,
    setLayout: (part: Partial<Layout>) => setLayout((l) => ({ ...l, ...part })),
    /** What can be shown now: the 3D exists only once the bodies do. */
    shown: (built && building === null ? layout.show : 'footage') as Layout['show'],
  };
}
export type Flow = ReturnType<typeof useFlow>;
