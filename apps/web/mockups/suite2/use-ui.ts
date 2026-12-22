/** What the screen itself remembers, over the process: what is pointed at, tools, names and display choices. */
import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import { people, type Kit } from '../_shared/data';
import { plainName } from '../_shared/flow/facts';
import type { Flow } from '../_shared/flow/use-flow';
import type { P2 } from './markings';

/** Where the pointer is on the pitch. Kept outside React's tree: only its readers redraw. */
let point: P2 | null = null;
const readers = new Set<() => void>();
export const setPoint = (p: P2 | null) => {
  if (p === point) return;
  point = p;
  readers.forEach((r) => r());
};
const subscribe = (r: () => void) => {
  readers.add(r);
  return () => void readers.delete(r);
};
export const usePoint = () => useSyncExternalStore(subscribe, () => point);

/** A choice kept for next time. */
function useKept<T>(key: string, first: T): [T, (value: T) => void] {
  const [value, setValue] = useState<T>(() => {
    try {
      return { ...(first as object), ...JSON.parse(localStorage.getItem(`suite2.${key}`)!) } as T;
    } catch {
      return first;
    }
  });
  return [value, useCallback((v: T) => { setValue(v); localStorage.setItem(`suite2.${key}`, JSON.stringify(v)); }, [key])];
}

export const LINE_COLOURS = [['Amber', '#ffb224'], ['Red', '#ff5c4d'], ['Cyan', '#3dd3e8'], ['White', '#ffffff']] as const;
export const KITS: Readonly<Record<Kit, string>> = { blue: '#4a6ff0', gold: '#dcab52', keeper: '#a7abb3' };
export const KIT_INK: Readonly<Record<Kit, string>> = { blue: '#ffffff', gold: '#261b00', keeper: '#17181a' };

export interface Display {
  readonly plane: boolean;
  readonly distance: boolean;
  readonly numbers: boolean;
  readonly grass: boolean;
  readonly lineColour: string;
  /** The 3D view buttons without their names. */
  readonly smallViews: boolean;
  /** Bodies over the footage, rather than skeletons. */
  readonly bodies: boolean;
  readonly left: boolean;
  readonly right: boolean;
}
export type Tool = 'mark' | 'line';
export interface Segment {
  readonly id: number;
  readonly from: P2;
  readonly to: P2;
}

export function useUi(flow: Flow) {
  const [hover, setHover] = useState<string | null>(null);
  const [marking, setMarking] = useState<string | null>(null);
  const [tool, setTool] = useState<Tool | null>(null);
  const [lines, setLines] = useState<readonly Segment[]>([]);
  const [marks, setMarks] = useState<readonly (Segment & { readonly frame: number })[]>([]);
  const [names, setNames] = useState<Readonly<Record<string, string>>>({});
  const [zoomTo, setZoomTo] = useState<{ readonly key: string } | null>(null);
  const [display, setDisplay] = useKept<Display>('display', {
    plane: true, distance: true, numbers: true, grass: true, lineColour: LINE_COLOURS[0][1], smallViews: false, bodies: true, left: true, right: true,
  });
  const { step } = flow;
  useEffect(() => {
    setTool(null);
    setHover(null);
    setMarking(null);
    setPoint(null);
  }, [step]);
  const nameOf = useCallback((key: string) => names[key]?.trim() || plainName(key), [names]);
  return {
    hover, setHover, marking, setMarking, tool, setTool, zoomTo, setZoomTo, nameOf,
    rename: (key: string, name: string) => setNames((n) => ({ ...n, [key]: name })),
    lines,
    addLine: (from: P2, to: P2) => {
      setLines((l) => [...l, { id: Date.now(), from, to }]);
      flow.change('the pitch lines');
    },
    removeLine: (id: number) => {
      setLines((l) => l.filter((s) => s.id !== id));
      flow.change('the pitch lines');
    },
    marks,
    addMark: (at: P2) => setMarks((m) => [...m, { id: Date.now(), from: at, to: at, frame: flow.frame }]),
    removeMark: (id: number) => setMarks((m) => m.filter((s) => s.id !== id)),
    display,
    show: (part: Partial<Display>) => setDisplay({ ...display, ...part }),
    /** Who the details are about. */
    current: step === 'offside' ? flow.selected : flow.person,
  };
}
export type Ui = ReturnType<typeof useUi>;

/** The number everyone keeps through every step. */
export const badgeOf = (key: string) => (plainName(key) === 'Goalkeeper' ? 'GK' : plainName(key).replace('Player ', ''));
const numbered = [...people].sort((a, b) => Number(badgeOf(a.key)) - Number(badgeOf(b.key)) || 0);
export const byNumber = [...numbered.filter((p) => p.kit !== 'keeper'), ...numbered.filter((p) => p.kit === 'keeper')];

/** Before the teams are known, nobody has a colour. */
export function useKitColours(flow: Flow) {
  const early = flow.at < 3;
  return useMemo(
    () => ({
      fill: (kit: Kit) => (early ? '#e4e6e9' : KITS[kit]),
      ink: (kit: Kit) => (early ? '#17181a' : KIT_INK[kit]),
    }),
    [early],
  );
}
export type KitColours = ReturnType<typeof useKitColours>;
