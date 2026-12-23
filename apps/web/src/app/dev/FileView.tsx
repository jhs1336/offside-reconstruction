/** One stored file: a picture, or JSON to unfold and, where it is a record, to edit. */
import { useState } from 'react';
import { ApiError } from '../../video/api';
import { messageOf } from '../format';
import { Button, Section } from '../ui/controls';
import { bytes } from './format';
import { Json, Problem } from './ui';
import { useAct, useRead } from './use-read';

/** Above this a text box gets slow; the record can still be unfolded and downloaded. */
const MOST_TO_EDIT = 2_000_000;

async function readText(url: string, signal: AbortSignal): Promise<string> {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new ApiError(`${response.status} ${response.statusText}`, response.status);
  return response.text();
}
function parse(text: string): { readonly value: unknown } | { readonly error: string } {
  try {
    return { value: JSON.parse(text) as unknown };
  } catch (err) {
    return { error: messageOf(err) };
  }
}

function JsonFile({ url, version, onSave }: { readonly url: string; readonly version: string; readonly onSave: ((text: string) => Promise<unknown>) | null }) {
  const file = useRead(`${url} ${version}`, (signal) => readText(url, signal).then((text) => ({ text, parsed: parse(text) })));
  const [draft, setDraft] = useState<string | null>(null);
  const { busy, error, act } = useAct();
  if (file.data === null) return file.error !== null ? <Problem text={file.error} /> : <p className="note">Reading.</p>;
  const { text, parsed } = file.data;
  if (draft !== null) {
    return (
      <>
        <textarea className="dev-edit" aria-label="The file" spellCheck={false} value={draft} onChange={(e) => setDraft(e.target.value)} />
        <Problem text={error} />
        <div className="actions">
          <Button kind="main" disabled={busy !== null} onClick={() => void act('save', async () => {
            const now = parse(draft);
            if ('error' in now) throw new Error(now.error);
            await onSave?.(draft);
            setDraft(null);
          })}>Save</Button>
          <Button kind="quiet" onClick={() => setDraft(null)}>Cancel</Button>
        </div>
      </>
    );
  }
  if ('error' in parsed) return <><Problem text={parsed.error} /><pre>{text.slice(0, 20_000)}</pre></>;
  const large = text.length > MOST_TO_EDIT;
  return (
    <>
      <Json value={parsed.value} />
      {onSave !== null ? <div className="actions"><Button disabled={large} onClick={() => setDraft(JSON.stringify(parsed.value, null, 2))}>Edit</Button>{large ? <p className="note">Too large to edit here ({bytes(text.length)}).</p> : null}</div> : null}
    </>
  );
}

/** `version`: changes when the file does. */
export function FileView({ url, name, version, onSave = null }: {
  readonly url: string;
  readonly name: string;
  readonly version: string;
  readonly onSave?: ((text: string) => Promise<unknown>) | null;
}) {
  return (
    <Section title={name} aside={<a className="button" href={url} download={name.split('/').pop()}>Download</a>}>
      {name.endsWith('.png') ? <img className="dev-picture" src={`${url}?v=${encodeURIComponent(version)}`} alt={name} />
        : name.endsWith('.json') ? <JsonFile key={url} url={url} version={version} onSave={onSave} />
          : <p className="note">Nothing here can show this kind of file.</p>}
    </Section>
  );
}
