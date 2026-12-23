/** Any route of the backend, called by hand. */
import { useMemo, useState } from 'react';
import { messageOf } from '../format';
import { parseRoute } from '../route';
import { Button, Section } from '../ui/controls';
import { getRoutes } from './dev-api';
import { bytes } from './format';
import { fillPath, operationsOf, sample, type OpenApi, type Operation } from './openapi';
import { reloadApp } from './door';
import { useDev } from './store';
import { Column, Columns, Json, Problem } from './ui';
import { useRead } from './use-read';

interface Answer {
  readonly status: string;
  readonly ok: boolean;
  readonly ms: number;
  readonly size: number;
  readonly type: string;
  readonly json: unknown;
  readonly text: string | null;
  /** For a picture or a file: an address in the browser's memory. */
  readonly url: string | null;
}
async function send(method: string, url: string, body: string | null): Promise<Answer> {
  const started = performance.now();
  const response = await fetch(url, { method, ...(body !== null ? { headers: { 'Content-Type': 'application/json' }, body } : {}) });
  const blob = await response.blob();
  const type = (response.headers.get('content-type') ?? '').split(';')[0];
  const text = type === 'application/json' || type.startsWith('text/') ? await blob.text() : null;
  return {
    status: `${response.status} ${response.statusText}`.trim(), ok: response.ok, ms: performance.now() - started, size: blob.size, type,
    json: type === 'application/json' && text ? JSON.parse(text) : undefined, text, url: text === null && blob.size > 0 ? URL.createObjectURL(blob) : null,
  };
}
const Method = ({ of }: { readonly of: string }) => <b className="dev-method" data-removes={of === 'DELETE' || undefined} data-changes={(of !== 'GET' && of !== 'DELETE') || undefined}>{of}</b>;

function Call({ operation, api, known }: { readonly operation: Operation; readonly api: OpenApi; readonly known: Readonly<Record<string, string>> }) {
  const [typed, setTyped] = useState<Readonly<Record<string, string>>>({});
  const [body, setBody] = useState(() => (operation.body === null ? '' : JSON.stringify(sample(operation.body, api), null, 2)));
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  const values = Object.fromEntries(operation.parameters.map((p) => [p.name, typed[p.name] ?? known[p.name] ?? '']));
  const url = fillPath(operation.path, operation.parameters, values);
  const missing = operation.parameters.some((p) => p.required && !values[p.name]);
  const call = async () => {
    setSending(true);
    setError(null);
    if (answer?.url) URL.revokeObjectURL(answer.url);
    try {
      setAnswer(await send(operation.method, url, operation.body === null ? null : body));
    } catch (err) {
      setAnswer(null);
      setError(messageOf(err));
    } finally {
      setSending(false);
    }
  };
  return (
    <>
      <Column wide={2}>
        <Section title={<><Method of={operation.method} /> {operation.path}</>}>
          <p className="note">{operation.text}</p>
          {operation.parameters.map((p) => (
            <label key={p.name} className="setting"><span>{p.name}{p.required ? '' : ' (optional)'}</span>
              <input className="field" type="text" spellCheck={false} value={values[p.name]} placeholder={p.schema?.default !== undefined ? String(p.schema.default) : ''} onChange={(e) => setTyped({ ...typed, [p.name]: e.target.value })} />
            </label>
          ))}
          {operation.body !== null ? <textarea className="dev-edit dev-edit--short" aria-label="Body" spellCheck={false} value={body} onChange={(e) => setBody(e.target.value)} /> : null}
          <div className="actions">
            <Button kind="main" disabled={missing || sending} onClick={() => void call()}>{sending ? 'Sending' : 'Send'}</Button>
            {answer !== null && operation.method !== 'GET' ? <Button tip="So that it shows what this changed" onClick={reloadApp}>Have the app read everything again</Button> : null}
          </div>
          <p className="note"><code>{url}</code></p>
          <Problem text={error} />
        </Section>
      </Column>
      <Column wide={2}>
        <Section title="Answer" aside={answer?.url && !answer.type.startsWith('image/') ? <a className="button" href={answer.url} download>Download</a> : null}>
          {answer === null ? <p className="note">Nothing sent yet. What a route does to an incident is done for real.</p> : (
            <>
              <p role="status" className={answer.ok ? 'note' : undefined}>{answer.ok ? answer.status : <em>{answer.status}</em>}, {Math.round(answer.ms)} ms, {bytes(answer.size)}{answer.type ? `, ${answer.type}` : ''}</p>
              {answer.json !== undefined ? <Json value={answer.json} /> : answer.text !== null ? <pre>{answer.text.slice(0, 20_000)}</pre> : null}
              {answer.url !== null && answer.type.startsWith('image/') ? <img className="dev-picture" src={answer.url} alt="The answer" /> : null}
            </>
          )}
        </Section>
      </Column>
    </>
  );
}

export function ApiTab({ active }: { readonly active: boolean }) {
  const api = useRead(active ? 'routes' : null, getRoutes);
  const video = useDev((s) => s.saved.camera?.video_id ?? s.saved.tracks?.video_id ?? null);
  const all = useMemo(() => (api.data === null ? [] : operationsOf(api.data)), [api.data]);
  const [find, setFind] = useState('');
  const [openId, setOpenId] = useState<string | null>(null);
  const route = parseRoute(location.hash);
  const known: Record<string, string> = {};
  if (route.screen === 'incident') known.incident_id = route.id;
  if (video !== null) known.video_id = video;
  const open = all.find((o) => o.id === openId) ?? null;
  const shown = all.filter((o) => `${o.id} ${o.group}`.toLowerCase().includes(find.trim().toLowerCase()));
  return (
    <Columns>
      <Column>
        <Section>
          <input className="field" type="search" placeholder="Find a route" aria-label="Find a route" value={find} onChange={(e) => setFind(e.target.value)} />
          <Problem text={api.error} />
        </Section>
        {[...new Set(shown.map((o) => o.group))].map((g) => (
          <Section key={g} title={g}>
            <ul className="rows">{shown.filter((o) => o.group === g).map((o) => <li key={o.id}><button type="button" className="row" aria-pressed={o.id === openId} data-tip={o.text.split('\n')[0]} onClick={() => setOpenId(o.id)}><Method of={o.method} /><span>{o.path.replace('/api/', '')}</span></button></li>)}</ul>
          </Section>
        ))}
      </Column>
      {open !== null && api.data !== null ? <Call key={open.id} operation={open} api={api.data} known={known} /> : <Column wide={3}><Section><p className="note">Pick a route. The incident that is open is filled in.</p></Section></Column>}
    </Columns>
  );
}
