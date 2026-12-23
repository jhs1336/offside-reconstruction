/** What the app keeps in this browser only: names, layout, display choices, how far each incident was confirmed. */
import { useState } from 'react';
import { messageOf } from '../format';
import { Button, Section } from '../ui/controls';
import { reloadApp } from './door';
import { bytes } from './format';
import { Column, Columns, Json, Problem, Table } from './ui';

/** As `keep.ts` names them. The developer tools' own two are left out. */
const PREFIX = 'offside.';
const OWN = ['offside.dev', 'offside.devtools'];
const readAll = () => Object.keys(localStorage).filter((k) => k.startsWith(PREFIX) && !OWN.includes(k)).sort().map((k) => ({ key: k, text: localStorage.getItem(k) ?? '' }));
function parsed(text: string): unknown {
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return text;
  }
}

export function BrowserTab({ active }: { readonly active: boolean }) {
  const [all, setAll] = useState(readAll);
  // The app goes on writing to it: read again whenever the tab is come back to.
  const [was, setWas] = useState(active);
  if (was !== active) {
    setWas(active);
    setAll(readAll());
  }
  const [open, setOpen] = useState<string | null>(null);
  const [draft, setDraft] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  /** The app takes it up at once, before it writes its own over it. */
  const change = (does: () => void) => {
    setError(null);
    try {
      does();
      setDraft(null);
      reloadApp();
    } catch (err) {
      setError(messageOf(err));
    }
    setAll(readAll());
  };
  const text = all.find((e) => e.key === open)?.text ?? null;
  return (
    <Columns>
      <Column>
        <Section title="Kept in this browser" aside={<Button onClick={() => setAll(readAll())}>Refresh</Button>}>
          <Table label="Kept in this browser" rows={all} keyOf={(e) => e.key} current={open} onPick={(e) => { setOpen(e.key); setDraft(null); setError(null); }} none="Nothing yet." columns={[{ head: 'What', cell: (e) => e.key.slice(PREFIX.length) }, { head: 'Size', right: true, cell: (e) => bytes(e.text.length) }]} />
          <div className="actions"><Button disabled={all.length === 0} onClick={() => { if (window.confirm('Forget every name, layout and choice the app keeps in this browser? This cannot be undone.')) change(() => all.forEach((e) => localStorage.removeItem(e.key))); }}>Forget all of it</Button></div>
        </Section>
      </Column>
      <Column wide={3}>
        {open !== null && text !== null ? (
          <Section title={open.slice(PREFIX.length)}>
            {draft === null ? <Json value={parsed(text)} /> : <textarea className="dev-edit" aria-label="The value" spellCheck={false} value={draft} onChange={(e) => setDraft(e.target.value)} />}
            <Problem text={error} />
            <div className="actions">
              {draft === null ? <Button onClick={() => setDraft(JSON.stringify(parsed(text), null, 2))}>Edit</Button> : (
                <>
                  <Button kind="main" onClick={() => change(() => localStorage.setItem(open, JSON.stringify(JSON.parse(draft))))}>Save</Button>
                  <Button kind="quiet" onClick={() => setDraft(null)}>Cancel</Button>
                </>
              )}
              <Button onClick={() => change(() => localStorage.removeItem(open))}>Forget</Button>
            </div>
          </Section>
        ) : <Section><p className="note">Pick one to look at it. Names, the layout, what is shown, and how far each incident was confirmed are kept here only.</p></Section>}
      </Column>
    </Columns>
  );
}
