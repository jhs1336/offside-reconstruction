/** The Pitch step's keys: nudging what is picked, removing it, undoing, and going on to the next corner or line. */
import { useEffect, useRef } from 'react';
import type { P2 } from '../pitch';
import type { End } from './use-pitch';
import type { Work } from './work';

const ARROWS: Readonly<Record<string, P2>> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

/** `end`: the end of the picked line last taken hold of (null: all of it). */
export function usePitchKeys(work: Work, end: End | null) {
  const latest = useRef({ work, end });
  useEffect(() => {
    latest.current = { work, end };
  });
  const active = work.step.id === 'pitch';
  useEffect(() => {
    if (!active) return;
    const key = (e: KeyboardEvent) => {
      if ((e.target as Element).closest?.('input, select, textarea') || e.altKey) return;
      const { work: { pitch, tool, setTool }, end: held } = latest.current;
      const letter = e.key.toLowerCase();
      if (e.ctrlKey || e.metaKey) {
        const act = letter === 'z' ? (e.shiftKey ? pitch.redo : pitch.undo) : letter === 'y' ? pitch.redo : undefined;
        if (act === undefined) return;
        e.preventDefault();
        act?.();
        return;
      }
      if (letter === 'n' && (tool?.id === 'line' || tool?.id === 'corner') && tool.is !== undefined) {
        const next = pitch.after(tool.id === 'line' ? 'line' : 'point', tool.is, true);
        if (next !== null) setTool({ id: tool.id, is: next });
        return;
      }
      const n = pitch.picked;
      if (n === null) return;
      const by = ARROWS[e.key];
      if (by) {
        e.preventDefault();
        const far = e.shiftKey ? 10 : 1;
        // Held down, the key repeats: that is one step to go back.
        pitch.move(n, held?.n === n ? held.end : null, ([x, y]) => [x + by[0] * far, y + by[1] * far], !e.repeat);
      } else if (e.key === 'Delete' || e.key === 'Backspace') {
        e.preventDefault();
        pitch.remove(n);
      }
    };
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
  }, [active]);
}
