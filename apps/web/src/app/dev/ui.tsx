/** The few things the developer tools need that the app has no use for: columns, tables and any JSON. */
import { useState, type ReactNode } from 'react';
import { Fold } from '../ui/controls';

/** Side by side, each scrolling by itself, as the app's own side bars do. */
export const Columns = ({ children }: { readonly children: ReactNode }) => <div className="dev-columns">{children}</div>;
export const Column = ({ wide = 1, children }: { readonly wide?: 1 | 2 | 3; readonly children: ReactNode }) => <div className="dev-column" data-wide={wide}>{children}</div>;

export const Problem = ({ text }: { readonly text: string | null | undefined }) => (text ? <p className="note" role="alert"><em>{text}</em></p> : null);
export const Notes = ({ of }: { readonly of: readonly string[] | null | undefined }) => <>{(of ?? []).map((t) => <p key={t} className="note">{t}</p>)}</>;

export interface Heading<T> {
  readonly head: ReactNode;
  readonly tip?: string;
  /** Numbers line up on the right. */
  readonly right?: boolean;
  /** A sentence, which may take several lines. */
  readonly long?: boolean;
  readonly cell: (row: T) => ReactNode;
}
export function Table<T>({ label, rows, columns, keyOf, current, onPick, none = 'None.' }: {
  readonly label: string;
  readonly rows: readonly T[];
  /** The first one names the row. */
  readonly columns: readonly Heading<T>[];
  readonly keyOf: (row: T) => string;
  readonly current?: string | null;
  readonly onPick?: (row: T) => void;
  readonly none?: string;
}) {
  if (rows.length === 0) return <p className="note">{none}</p>;
  return (
    <div className="dev-scroll">
      <table className="dev-table" aria-label={label}>
        <thead><tr>{columns.map((c, i) => <th key={i} scope="col" data-right={c.right || undefined} data-long={c.long || undefined} data-tip={c.tip}>{c.head}</th>)}</tr></thead>
        <tbody>
          {rows.map((row) => {
            const key = keyOf(row);
            return (
              <tr key={key} data-on={key === current || undefined} data-pick={onPick ? '' : undefined} onClick={onPick ? () => onPick(row) : undefined}>
                {columns.map((c, i) => (i === 0
                  ? <th key={i} scope="row">{onPick ? <button type="button" className="dev-name" aria-pressed={key === current}>{c.cell(row)}</button> : c.cell(row)}</th>
                  : <td key={i} data-right={c.right || undefined} data-long={c.long || undefined}>{c.cell(row)}</td>))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** How many items of a list or record are drawn at once: some have tens of thousands. */
const STEP = 200;
type Entries = readonly (readonly [string, unknown])[];
/** What is inside a value, or null when it is a plain one. */
function inside(value: unknown): Entries | null {
  if (value === null || typeof value !== 'object' || value instanceof Element) return null;
  if (value instanceof Map) return [...value].map(([k, v]) => [String(k), v] as const);
  if (value instanceof Set) return [...value].map((v, i) => [String(i), v] as const);
  if (ArrayBuffer.isView(value)) return Array.from(value as unknown as ArrayLike<unknown>).map((v, i) => [String(i), v] as const);
  return Object.entries(value);
}
function short(value: unknown): string {
  if (typeof value === 'function') return 'function';
  if (value instanceof Element) return `<${value.tagName.toLowerCase()}>`;
  if (Array.isArray(value)) return `[${value.length}]`;
  if (ArrayBuffer.isView(value)) return `${value.constructor.name} ${Math.round(value.byteLength / 1024)} kB`;
  if (value instanceof Map || value instanceof Set) return `${value.constructor.name} ${value.size}`;
  if (value !== null && typeof value === 'object') return `{${Object.keys(value).length}}`;
  return JSON.stringify(value) ?? String(value);
}
function Node({ name, value, open: first }: { readonly name: string; readonly value: unknown; readonly open: boolean }) {
  const [open, setOpen] = useState(first);
  const [shown, setShown] = useState(STEP);
  if (value === null || (typeof value !== 'object') || value instanceof Element) {
    return <li><i>{name}</i> <span data-kind={value === null ? 'null' : typeof value}>{short(value)}</span></li>;
  }
  const items = open ? inside(value)! : [];
  return (
    <li>
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)}><i>{name}</i> <span data-kind="null">{short(value)}</span></button>
      {open ? (
        <ul>
          {items.slice(0, shown).map(([k, v]) => <Node key={k} name={k} value={v} open={false} />)}
          {items.length > shown ? <li><button type="button" onClick={() => setShown(shown + STEP)}>Show more ({items.length - shown} left)</button></li> : null}
        </ul>
      ) : null}
    </li>
  );
}
/** Any value, folded: only what is opened is drawn, so that its size does not matter. */
export const Json = ({ value, name = 'all' }: { readonly value: unknown; readonly name?: string }) => <ul className="dev-json"><Node name={name} value={value} open /></ul>;
/** The whole answer something came from, out of the way until it is opened. */
export function Raw({ title = 'The whole record', value }: { readonly title?: string; readonly value: unknown }) {
  const [open, setOpen] = useState(false);
  return <Fold title={title} onOpen={setOpen}>{open ? <Json value={value} /> : null}</Fold>;
}
