/**
 * The small bar over every mockup: which one this is, and the way to the
 * others. It finds them by their folders, so deleting a folder is enough.
 */
import { useEffect, useState } from 'react';
import './mock-bar.css';

export interface Meta {
  readonly title: string;
  readonly idea: string;
  readonly look: string;
  readonly madeWith: 'Conventional' | 'Design skill';
  readonly order: number;
  /** Left out: the main application screen. */
  readonly section?: 'Landing pages';
}
const FOUND = import.meta.glob<Meta>('../*/meta.ts', { eager: true, import: 'meta' });
export const mockups = Object.entries(FOUND)
  .map(([path, meta]) => ({ ...meta, folder: path.split('/')[1], url: `/mockups/${path.split('/')[1]}/` }))
  .sort((a, b) => a.order - b.order);

const OPEN = mockups.find((m) => location.pathname.startsWith(m.url));
/** Those of the same section: [ and ] stay among them. */
const AROUND = mockups.filter((m) => m.section === OPEN?.section);

export function MockBar() {
  const at = AROUND.findIndex((m) => m === OPEN);
  const step = (by: number) => AROUND[(at + by + AROUND.length) % AROUND.length].url;
  const [note, setNote] = useState(false);
  useEffect(() => {
    let timer = 0;
    // Buttons that would leave this screen are marked data-later.
    const onClick = (e: MouseEvent) => {
      if (!(e.target as Element).closest?.('[data-later]')) return;
      setNote(true);
      clearTimeout(timer);
      timer = window.setTimeout(() => setNote(false), 2200);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === '[') location.href = step(-1);
      if (e.key === ']') location.href = step(1);
    };
    document.addEventListener('click', onClick);
    document.addEventListener('keydown', onKey);
    return () => {
      clearTimeout(timer);
      document.removeEventListener('click', onClick);
      document.removeEventListener('keydown', onKey);
    };
  });
  if (at < 0) return null;
  return (
    <nav className="mock-bar" aria-label="Mockups">
      <a href={step(-1)} aria-label="Previous mockup" title="Previous mockup ([)">‹</a>
      <a href="/mockups/">{note ? 'Not wired up in this mockup' : `${AROUND[at].title}, ${at + 1} of ${AROUND.length}`}</a>
      <a href={step(1)} aria-label="Next mockup" title="Next mockup (])">›</a>
    </nav>
  );
}
