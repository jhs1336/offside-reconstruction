/** The small parts everything else is made of. */
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { Icon, type IconName } from './Icon';

/** An icon button. Its name shows as a tip, with the key that does the same. */
export function IconButton({ icon, label, tip = label, keys, on, children, disabled, onClick }: {
  readonly icon: IconName;
  readonly label: string;
  readonly tip?: string;
  readonly keys?: string;
  /** Pressed or not (omit: not a toggle). */
  readonly on?: boolean;
  readonly disabled?: boolean;
  readonly onClick?: () => void;
  readonly children?: ReactNode;
}) {
  return (
    <button type="button" className="icon" aria-label={label} data-tip={tip} data-keys={keys} aria-pressed={on} disabled={disabled} onClick={onClick}>
      <Icon name={icon} />
      {children}
    </button>
  );
}

export function Button({ kind = 'plain', children, disabled, onClick, tip, type = 'button' }: {
  readonly kind?: 'plain' | 'quiet' | 'main';
  readonly children: ReactNode;
  readonly disabled?: boolean;
  readonly tip?: string;
  readonly type?: 'button' | 'submit';
  readonly onClick?: () => void;
}) {
  return (
    <button type={type} className={kind === 'plain' ? 'button' : `button button--${kind}`} disabled={disabled} data-tip={tip} onClick={onClick}>
      {children}
    </button>
  );
}

interface Tip {
  readonly text: string;
  readonly keys?: string;
  readonly x: number;
  readonly y: number;
  readonly below: boolean;
}
/** One tip for the whole screen: it follows whatever has `data-tip`. */
export function Tips() {
  const [tip, setTip] = useState<Tip | null>(null);
  useEffect(() => {
    let timer = 0;
    const hide = () => {
      clearTimeout(timer);
      setTip(null);
    };
    const over = (e: Event) => {
      const at = (e.target as Element).closest?.<HTMLElement>('[data-tip]');
      hide();
      if (!at?.dataset.tip) return;
      timer = window.setTimeout(() => {
        if (!at.isConnected || !at.dataset.tip) return;
        const r = at.getBoundingClientRect();
        const below = r.top < 160;
        const half = Math.min(120, (at.dataset.tip.length * 7 + (at.dataset.keys ? 34 : 0)) / 2 + 10);
        const x = Math.min(Math.max(r.left + r.width / 2, half + 6), window.innerWidth - half - 6);
        setTip({ text: at.dataset.tip, keys: at.dataset.keys, x, y: below ? r.bottom + 7 : r.top - 7, below });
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
    <div className="tip" role="tooltip" data-below={tip.below || undefined} style={{ left: tip.x, top: tip.y }}>
      {tip.text}
      {tip.keys ? <kbd>{tip.keys}</kbd> : null}
    </div>
  );
}

const MENU_WIDTH = 224;
/** A button that opens a small panel beside it. Esc or a click elsewhere closes it. */
export function Menu({ button, label, side = 'right', plain = false, children }: {
  readonly button: ReactNode;
  readonly label: string;
  readonly side?: 'right' | 'below';
  /** A worded button rather than an icon. */
  readonly plain?: boolean;
  readonly children: ReactNode;
}) {
  const [at, setAt] = useState<{ readonly left: number; readonly top: number } | null>(null);
  const root = useRef<HTMLDivElement>(null);
  const isOpen = at !== null;
  useEffect(() => {
    if (!isOpen) return;
    const away = (e: Event) => {
      if (e instanceof KeyboardEvent ? e.key !== 'Escape' : root.current?.contains(e.target as Node)) return;
      // Esc closes the panel, and nothing behind it.
      if (e instanceof KeyboardEvent) e.stopPropagation();
      setAt(null);
    };
    document.addEventListener('pointerdown', away);
    document.addEventListener('keydown', away, true);
    return () => {
      document.removeEventListener('pointerdown', away);
      document.removeEventListener('keydown', away, true);
    };
  }, [isOpen]);
  const toggle = () => {
    const r = root.current!.getBoundingClientRect();
    if (isOpen) setAt(null);
    else if (side === 'right') setAt({ left: Math.min(r.right + 8, innerWidth - MENU_WIDTH - 8), top: Math.max(8, Math.min(r.top, innerHeight - 310)) });
    else setAt({ left: Math.max(8, r.right - MENU_WIDTH), top: r.bottom + 6 });
  };
  return (
    <div className="menu" ref={root}>
      <button type="button" className={plain ? 'button button--quiet' : 'icon'} aria-label={label} data-tip={isOpen || plain ? undefined : label} aria-expanded={isOpen} onClick={toggle}>
        {button}
      </button>
      {at !== null ? (
        // An item does something and is done; a choice (a tick, a colour) leaves the panel open.
        <div className="menu__panel" role="group" aria-label={label} style={at} onClick={(e) => { if ((e.target as Element).closest('.menu__item')) setAt(null); }}>{children}</div>
      ) : null}
    </div>
  );
}
export const MenuItem = ({ children, onClick, disabled }: { readonly children: ReactNode; readonly onClick: () => void; readonly disabled?: boolean }) => (
  <button type="button" className="menu__item" disabled={disabled} onClick={onClick}>{children}</button>
);

export function Check({ label, on, onChange }: { readonly label: string; readonly on: boolean; readonly onChange: (on: boolean) => void }) {
  return (
    <label className="check">
      <input type="checkbox" checked={on} onChange={(e) => onChange(e.target.checked)} />
      <i><Icon name="check" /></i>
      {label}
    </label>
  );
}

export function Segments<T extends string>({ label, options, value, onChange, disabled }: {
  readonly label: string;
  readonly options: readonly (readonly [T, string])[];
  readonly value: T;
  readonly disabled?: boolean;
  readonly onChange: (value: T) => void;
}) {
  return (
    <div className="segments" role="group" aria-label={label}>
      {options.map(([id, name]) => (
        <button key={id} type="button" aria-pressed={id === value} disabled={disabled} onClick={() => onChange(id)}>{name}</button>
      ))}
    </div>
  );
}

export type Options = readonly (readonly [value: string, text: string])[];
export function Select({ label, value, options, onChange, disabled, kind }: {
  readonly label: string;
  readonly value: string;
  readonly options: Options;
  readonly disabled?: boolean;
  readonly kind?: 'view';
  readonly onChange: (value: string) => void;
}) {
  return (
    <span className={kind ? `select select--${kind}` : 'select'}>
      <select aria-label={label} value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)}>
        {options.map(([id, text]) => <option key={id} value={id}>{text}</option>)}
      </select>
      <Icon name="down" />
    </span>
  );
}
/** A setting: its name on the left, the choice on the right; `set`: chosen by the user, with the way back. */
export function Setting({ label, value, options, onChange, disabled, onReset }: {
  readonly label: string;
  readonly value: string;
  readonly options: Options;
  readonly disabled?: boolean;
  readonly onChange: (value: string) => void;
  /** Given when the user set it: back to what the system found. */
  readonly onReset?: () => void;
}) {
  return (
    <div className="setting">
      <span>
        {label}
        {onReset ? <button type="button" className="undo" disabled={disabled} data-tip="Back to what was found" aria-label={`Undo your choice: ${label}`} onClick={onReset}><Icon name="redo" /></button> : null}
      </span>
      <Select label={label} value={value} options={options} disabled={disabled} onChange={onChange} />
    </div>
  );
}

/** Metres in, metres out: applied with Enter or on leaving the field. */
export function NumberField({ label, value, unit = 'm', digits = 2, min = 0, max = Infinity, placeholder, disabled, onSet }: {
  readonly label: string;
  readonly value: number | null;
  readonly unit?: string;
  readonly digits?: number;
  readonly min?: number;
  readonly max?: number;
  readonly placeholder?: string;
  readonly disabled?: boolean;
  /** Null: the field was cleared (only when there is a placeholder for it). */
  readonly onSet: (value: number | null) => void;
}) {
  const shown = value === null ? '' : value.toFixed(digits);
  const [text, setText] = useState<string | null>(null);
  const number = Number(text);
  const empty = text?.trim() === '';
  const valid = text === null || (empty ? placeholder !== undefined : Number.isFinite(number) && number >= min && number <= max);
  const apply = () => {
    if (text !== null && valid && text !== shown) onSet(empty ? null : number);
    setText(null);
  };
  return (
    <label className="number" data-invalid={!valid || undefined}>
      <input
        type="text"
        inputMode="decimal"
        aria-label={label}
        aria-invalid={!valid}
        value={text ?? shown}
        placeholder={placeholder}
        disabled={disabled}
        onChange={(e) => setText(e.target.value)}
        onBlur={apply}
        onKeyDown={(e) => {
          if (e.key === 'Enter') e.currentTarget.blur();
          else if (e.key === 'Escape') setText(null);
        }}
      />
      {unit}
    </label>
  );
}

/** A name the user can change in place. Cleared: back to what it was called. */
export function NameField({ label, value, plain, big, onChange }: {
  readonly label: string;
  readonly value: string;
  readonly plain: string;
  readonly big?: boolean;
  readonly onChange: (name: string) => void;
}) {
  const [text, setText] = useState<string | null>(null);
  return (
    <input
      className={big ? 'name name--big' : 'name'}
      aria-label={label}
      data-tip="Change the name"
      spellCheck={false}
      maxLength={40}
      value={text ?? value}
      placeholder={plain}
      onChange={(e) => {
        setText(e.target.value);
        onChange(e.target.value === plain ? '' : e.target.value);
      }}
      onBlur={() => setText(null)}
      onKeyDown={(e) => { if (e.key === 'Enter') e.currentTarget.blur(); }}
    />
  );
}

export function Section({ title, aside, children }: { readonly title?: ReactNode; readonly aside?: ReactNode; readonly children: ReactNode }) {
  return (
    <section className="section">
      {title ? <header><h2>{title}</h2>{aside}</header> : null}
      {children}
    </section>
  );
}
export function Fold({ title, aside, children, onOpen }: { readonly title: string; readonly aside?: ReactNode; readonly children: ReactNode; readonly onOpen?: (open: boolean) => void }) {
  return (
    <details className="section fold" onToggle={(e) => onOpen?.(e.currentTarget.open)}>
      <summary>{title}{aside ? <small>{aside}</small> : null}<Icon name="down" /></summary>
      {children}
    </details>
  );
}
export function Facts({ rows }: { readonly rows: readonly (readonly [string, ReactNode] | null)[] }) {
  return (
    <dl className="facts">
      {rows.map((row) => (row === null ? null : <div key={row[0]}><dt>{row[0]}</dt><dd>{row[1]}</dd></div>))}
    </dl>
  );
}
/** Something to look at before going on. */
export function Alert({ title, children, tone = 'warn' }: { readonly title?: string; readonly children?: ReactNode; readonly tone?: 'ok' | 'warn' | 'bad' }) {
  return (
    <div className="alert" data-tone={tone} role={tone === 'bad' ? 'alert' : 'status'}>
      {title ? <strong>{title}</strong> : null}
      {children}
    </div>
  );
}

/** How long something has been running, and how long it usually takes. */
export function Working({ label, usual, value, max }: {
  readonly label: string;
  /** Seconds it usually takes, when that is known. */
  readonly usual?: string;
  readonly value?: number;
  readonly max?: number;
}) {
  return (
    <div className="working" role="status">
      <p>{label}{usual ? <small>{usual}</small> : null}</p>
      {max !== undefined && value !== undefined && max > 0 ? <progress max={max} value={value} aria-label={label} /> : <progress aria-label={label} />}
    </div>
  );
}
export function useElapsed(running: boolean): number {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    if (!running) return;
    const from = performance.now();
    const timer = setInterval(() => setSeconds((performance.now() - from) / 1000), 1000);
    return () => {
      clearInterval(timer);
      setSeconds(0);
    };
  }, [running]);
  return seconds;
}
