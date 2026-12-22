/** The small parts everything else is made of. */
import { useEffect, useRef, useState, type ReactNode } from 'react';
import type { View } from '../_shared/data';
import type { KitColours } from './use-ui';
import { badgeOf } from './use-ui';
import { personOf } from '../_shared/data';

const PATHS = {
  back: 'M9.500 3.500 5 8l4.500 4.500',
  next: 'M6.500 3.500 11 8l-4.500 4.500',
  down: 'M4 6.500 8 10.500l4-4',
  check: 'M3.500 8.500 6.500 11.500 12.500 5',
  redo: 'M12.800 8a4.800 4.800 0 1 1-1.500-3.500M12.800 2.500v2.800H10',
  plus: 'M8 3.500v9M3.500 8h9',
  minus: 'M3.500 8h9',
  fit: 'M2.500 5.500v-3h3M10.500 2.500h3v3M13.500 10.500v3h-3M5.500 13.500h-3v-3',
  close: 'M4 4l8 8M12 4l-8 8',
  line: 'M3.800 12.200l8.400-8.400M2.500 13.500a1 1 0 1 0 1.400-1.400 1 1 0 0 0-1.400 1.400M12.100 3.900a1 1 0 1 0 1.400-1.400 1 1 0 0 0-1.400 1.400',
  mark: 'M8 14s4.300-4.200 4.300-7.500a4.300 4.300 0 0 0-8.600 0C3.700 9.800 8 14 8 14ZM8 7.800a1.300 1.300 0 1 0 0-2.600 1.300 1.300 0 0 0 0 2.600',
  target: 'M8 12.500a4.500 4.500 0 1 0 0-9 4.500 4.500 0 0 0 0 9M8 1.500v3M8 11.500v3M1.500 8h3M11.500 8h3',
  move: 'M8 2v12M2 8h12M6.300 3.700 8 2l1.700 1.700M6.300 12.300 8 14l1.700-1.700M3.700 6.300 2 8l1.700 1.700M12.300 6.300 14 8l-1.700 1.700',
  remove: 'M3 4.500h10M6.500 4.500V3h3v1.500M4.300 4.500l.6 8.500h6.200l.6-8.500',
  show: 'M2.500 5h6M11.500 5h2M2.500 11h2M7.500 11h6M10 6.500a1.500 1.500 0 1 0 0-3 1.500 1.500 0 0 0 0 3M6 12.500a1.500 1.500 0 1 0 0-3 1.500 1.500 0 0 0 0 3',
  left: 'M2.500 3h11v10h-11zM6 3v10',
  right: 'M2.500 3h11v10h-11zM10 3v10',
  narrow: 'M8.500 4.500 5 8l3.500 3.500M12 4.500 8.500 8l3.500 3.500',
  wide: 'M4 4.500 7.500 8 4 11.500M7.500 4.500 11 8l-3.500 3.500',
  search: 'M7 11.500a4.500 4.500 0 1 0 0-9 4.500 4.500 0 0 0 0 9M10.300 10.300l3.200 3.200',
  camera: 'M2 5h7.500v6H2zM9.500 7.500 14 5v6L9.500 8.500',
  behind: 'M1.500 12.500h13M4 12.500 6.500 6h3l2.500 6.500M8 6v6.500',
  along: 'M2 13.500 8 3l6 10.500M8 3v10.500',
  side: 'M1.500 12.500h13M8 3v9.500M3 7.500h10M5 5.500l-2 2 2 2M11 5.500l2 2-2 2',
  top: 'M2 3.500h12v9H2zM8 3.500v9M8 9.500a1.500 1.500 0 1 0 0-3 1.500 1.500 0 0 0 0 3',
} as const;
export type IconName = keyof typeof PATHS;
export const VIEW_ICON: Readonly<Record<View, IconName>> = { camera: 'camera', behind: 'behind', line: 'along', side: 'side', top: 'top' };
export const Icon = ({ name }: { readonly name: IconName }) => (
  <svg className="s2-svg" width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d={PATHS[name]} /></svg>
);

/** An icon button. Its name shows as a tip, with the key that does the same. */
export function IconButton({ icon, label, tip = label, keys, on, children, ...rest }: {
  readonly icon: IconName;
  readonly label: string;
  readonly tip?: string;
  readonly keys?: string;
  readonly on?: boolean;
  readonly disabled?: boolean;
  readonly later?: boolean;
  readonly onClick?: () => void;
  readonly children?: ReactNode;
}) {
  const { later, ...button } = rest;
  return (
    <button type="button" className="s2-icon" aria-label={label} data-tip={tip} data-keys={keys} aria-pressed={on} data-later={later || undefined} {...button}>
      <Icon name={icon} />
      {children}
    </button>
  );
}

/** One tip for the whole screen: it follows whatever has `data-tip`. */
export function Tips() {
  const [tip, setTip] = useState<{ readonly text: string; readonly keys?: string; readonly x: number; readonly y: number; readonly below: boolean } | null>(null);
  useEffect(() => {
    let timer = 0;
    const hide = () => {
      clearTimeout(timer);
      setTip(null);
    };
    const over = (e: Event) => {
      const at = (e.target as Element).closest?.<HTMLElement>('[data-tip]');
      hide();
      if (!at) return;
      timer = window.setTimeout(() => {
        const r = at.getBoundingClientRect();
        const below = r.top < 160;
        const half = Math.min(120, (at.dataset.tip!.length * 7 + (at.dataset.keys ? 34 : 0)) / 2 + 10);
        const x = Math.min(Math.max(r.left + r.width / 2, half + 6), window.innerWidth - half - 6);
        setTip({ text: at.dataset.tip!, keys: at.dataset.keys, x, y: below ? r.bottom + 7 : r.top - 7, below });
      }, 380);
    };
    document.addEventListener('pointerover', over);
    document.addEventListener('focusin', over);
    document.addEventListener('pointerdown', hide);
    return () => {
      hide();
      document.removeEventListener('pointerover', over);
      document.removeEventListener('focusin', over);
      document.removeEventListener('pointerdown', hide);
    };
  }, []);
  if (tip === null) return null;
  return (
    <div className="s2-tip" role="tooltip" data-below={tip.below || undefined} style={{ left: tip.x, top: tip.y }}>
      {tip.text}
      {tip.keys ? <kbd>{tip.keys}</kbd> : null}
    </div>
  );
}

/** A button that opens a small panel beside it. Esc or a click elsewhere closes it. */
export function Menu({ button, label, side = 'right', children }: {
  readonly button: ReactNode;
  readonly label: string;
  readonly side?: 'right' | 'below';
  readonly children: ReactNode;
}) {
  const [at, setAt] = useState<{ readonly left: number; readonly top: number } | null>(null);
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (at === null) return;
    const away = (e: Event) => {
      if (e instanceof KeyboardEvent ? e.key === 'Escape' : !root.current!.contains(e.target as Node)) setAt(null);
    };
    document.addEventListener('pointerdown', away);
    document.addEventListener('keydown', away);
    return () => {
      document.removeEventListener('pointerdown', away);
      document.removeEventListener('keydown', away);
    };
  }, [at]);
  const open = () => {
    const r = root.current!.getBoundingClientRect();
    const WIDTH = 216;
    setAt(at ? null : side === 'right' ? { left: Math.min(r.right + 8, innerWidth - WIDTH - 8), top: Math.min(r.top, innerHeight - 270) } : { left: Math.max(8, r.right - WIDTH), top: r.bottom + 6 });
  };
  return (
    <div className="s2-menu" ref={root}>
      <button type="button" className="s2-icon" aria-label={label} data-tip={at ? undefined : label} aria-expanded={at !== null} onClick={open}>{button}</button>
      {at ? <div className="s2-menu__panel" role="group" aria-label={label} style={at}>{children}</div> : null}
    </div>
  );
}

export function Check({ label, on, onChange }: { readonly label: string; readonly on: boolean; readonly onChange: (on: boolean) => void }) {
  return (
    <label className="s2-check">
      <input type="checkbox" checked={on} onChange={(e) => onChange(e.target.checked)} />
      <i><Icon name="check" /></i>
      {label}
    </label>
  );
}

export function Segments<T extends string>({ label, options, value, onChange }: {
  readonly label: string;
  readonly options: readonly (readonly [T, string])[];
  readonly value: T;
  readonly onChange: (value: T) => void;
}) {
  return (
    <div className="s2-segments" role="group" aria-label={label}>
      {options.map(([id, name]) => <button key={id} type="button" aria-pressed={id === value} onClick={() => onChange(id)}>{name}</button>)}
    </div>
  );
}

/** A setting: its name on the left, the choice on the right. */
export function Setting({ label, options, value, onChange }: {
  readonly label: string;
  readonly options: readonly string[];
  readonly value?: string;
  readonly onChange?: () => void;
}) {
  return (
    <label className="s2-setting">
      <span>{label}</span>
      <span className="s2-select">
        <select key={value} defaultValue={value ?? options[0]} onChange={onChange}>{options.map((o) => <option key={o}>{o}</option>)}</select>
        <Icon name="down" />
      </span>
    </label>
  );
}

export function Section({ title, aside, children }: { readonly title?: string; readonly aside?: ReactNode; readonly children: ReactNode }) {
  return (
    <section className="s2-section">
      {title ? <header><h2>{title}</h2>{aside}</header> : null}
      {children}
    </section>
  );
}
export function Fold({ title, children }: { readonly title: string; readonly children: ReactNode }) {
  return <details className="s2-section s2-fold"><summary>{title}<Icon name="down" /></summary>{children}</details>;
}
export function Facts({ rows }: { readonly rows: readonly (readonly [string, ReactNode])[] }) {
  return <dl className="s2-facts">{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>;
}

/** The number a person keeps everywhere, in their team's colour. */
export function Badge({ who, kits }: { readonly who: string; readonly kits: KitColours }) {
  const { kit } = personOf(who);
  return <b className="s2-badge" style={{ background: kits.fill(kit), color: kits.ink(kit) }}>{badgeOf(who)}</b>;
}
