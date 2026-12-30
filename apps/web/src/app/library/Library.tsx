/** Every incident, by the video it is from. */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { apiUrl } from '../../api-url';
import { deleteForGood, deleteIncident, importProject, listDeleted, putBack, renameIncident, type DeletedProject, type ImportedProject } from '../../projects/projects-api';
import { listScenes, type SceneListEntry } from '../../world/scene-api';
import { listIncidents, type IncidentSummary } from '../../video/incidents-api';
import { useFeatures } from '../features';
import { clock, DECISION, fileSize, messageOf, plural, videoName, whenText } from '../format';
import { listReplaced } from '../incident/plan';
import { STEPS } from '../incident/steps';
import { go } from '../route';
import { Alert, Button, Menu, MenuItem, Segments, Working } from '../ui/controls';
import { Icon } from '../ui/Icon';

interface Entry {
  readonly incident: IncidentSummary;
  readonly scene: SceneListEntry | null;
  /** How many of the steps have a saved result. */
  readonly done: number;
}
type Order = 'video' | 'new';

/** From its files: the moment always, then the pitch, everyone in it, and the bodies (the answer follows from those). */
function doneOf(s: SceneListEntry | null): number {
  if (s === null || !s.calibration) return 1;
  if (!s.detections) return 2;
  return s.bodies.length > 0 ? 6 : 3;
}
const STATE: Readonly<Record<number, string>> = { 1: 'Next: the pitch', 2: 'Next: the players', 3: 'Next: teams and bodies', 6: 'Has an answer' };

/** What it is called to the user: its own name, else its time in the video it is listed under. */
const calledOf = (i: IncidentSummary) => i.name ?? `${videoName(i.file_name)}, ${clock(i.time_s)}`;

function Card({ entry: { incident: i, done }, older, onRename, onDelete }: {
  readonly entry: Entry;
  /** Something in it was made by a model that has been replaced since. */
  readonly older: boolean;
  readonly onRename: (name: string) => void;
  readonly onDelete: () => void;
}) {
  const [asking, setAsking] = useState<'name' | 'delete' | null>(null);
  const [name, setName] = useState('');
  return (
    <>
      <button type="button" className="card" onClick={() => go({ screen: 'incident', id: i.id, step: null })}>
        <img src={apiUrl(`/api/incidents/${encodeURIComponent(i.id)}/thumbnail?size=480`)} alt="" loading="lazy" decoding="async" />
        <span className="card__text">
          <strong>{i.name ?? clock(i.time_s)}</strong>
          <small data-decision={i.decision ?? undefined}>{i.decision ? `Decided: ${DECISION[i.decision]}` : STATE[done]}</small>
          {i.name ? <span>{clock(i.time_s)}{i.note_preview ? `, ${i.note_preview}` : ''}</span> : i.note_preview ? <span>{i.note_preview}</span> : null}
          {older ? <span>Made with older models</span> : null}
        </span>
        <span className="card__steps" aria-hidden="true">{STEPS.map((s, n) => <i key={s.id} data-done={n < done || undefined} />)}</span>
      </button>
      <div className="card__menu">
        <Menu label={`Change ${calledOf(i)}`} side="below" button={<Icon name="down" />}>
          <MenuItem onClick={() => { setName(i.name ?? ''); setAsking('name'); }}>Rename</MenuItem>
          <MenuItem onClick={() => setAsking('delete')}>Delete</MenuItem>
        </Menu>
      </div>
      {asking === 'name' ? (
        <form className="card__ask" onSubmit={(e) => { e.preventDefault(); setAsking(null); onRename(name); }}>
          <input className="field" aria-label="Name of the project" autoFocus maxLength={200} spellCheck={false} placeholder={clock(i.time_s)} value={name} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => { if (e.key === 'Escape') setAsking(null); }} />
          <div className="actions"><Button type="submit" kind="main">Rename</Button><Button kind="quiet" onClick={() => setAsking(null)}>Cancel</Button></div>
        </form>
      ) : asking === 'delete' ? (
        <div className="card__ask" role="alertdialog" aria-label={`Delete ${calledOf(i)}`}>
          <p>Delete {calledOf(i)}? You can put it back from Recently deleted. The video stays.</p>
          <div className="actions"><Button kind="main" onClick={() => { setAsking(null); onDelete(); }}>Delete</Button><Button kind="quiet" onClick={() => setAsking(null)}>Keep it</Button></div>
        </div>
      ) : null}
    </>
  );
}

/** Folded away at the end: what was deleted, to put back or be rid of. */
function Deleted({ all, busy, onBack, onGone }: {
  readonly all: readonly DeletedProject[];
  readonly busy: boolean;
  readonly onBack: (id: string) => void;
  readonly onGone: (id: string) => void;
}) {
  const [sure, setSure] = useState<string | null>(null);
  if (all.length === 0) return null;
  return (
    <details className="deleted">
      <summary>Recently deleted<small>{all.length}</small></summary>
      <ul>
        {all.map((d) => (
          <li key={d.id}>
            <span>{d.name}<small>{whenText(d.deleted_at)}, {fileSize(d.size_bytes)}</small></span>
            {sure === d.id ? (
              <><em>This cannot be undone.</em><Button disabled={busy} onClick={() => { setSure(null); onGone(d.id); }}>Delete for good</Button><Button kind="quiet" onClick={() => setSure(null)}>Keep it</Button></>
            ) : <><Button disabled={busy} onClick={() => onBack(d.id)}>Put back</Button><Button kind="quiet" disabled={busy} onClick={() => setSure(d.id)}>Delete for good</Button></>}
          </li>
        ))}
      </ul>
    </details>
  );
}

export function Library() {
  const features = useFeatures();
  const [entries, setEntries] = useState<readonly Entry[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [find, setFind] = useState('');
  const [order, setOrder] = useState<Order>('video');
  const [round, setRound] = useState(0);
  const file = useRef<HTMLInputElement>(null);
  const [importing, setImporting] = useState<string | null>(null);
  const [imported, setImported] = useState<ImportedProject | null>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const [deleted, setDeleted] = useState<readonly DeletedProject[]>([]);
  /** The last one that was deleted here, to undo at once. */
  const [undo, setUndo] = useState<DeletedProject | null>(null);
  const [older, setOlder] = useState<ReadonlySet<string>>(new Set());
  const [onlyOlder, setOnlyOlder] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  /** Change something, then read everything again. */
  const change = useCallback(async (act: () => Promise<unknown>) => {
    setBusy(true);
    setProblem(null);
    try {
      await act();
    } catch (err) {
      setProblem(messageOf(err));
    } finally {
      setBusy(false);
      setRound((n) => n + 1);
    }
  }, []);
  const restore = (id: string) => void change(async () => {
    setUndo(null);
    await putBack(id);
  });
  const bringIn = async (chosen: File) => {
    setImporting(chosen.name);
    setImported(null);
    setImportError(null);
    try {
      const made = await importProject(chosen);
      // Opened at once, unless there is something to know first.
      if (made.incident_id !== null && made.video_found && !made.copy_of_one_here && made.left_out.length === 0) go({ screen: 'incident', id: made.incident_id, step: null });
      else {
        setImported(made);
        setRound((n) => n + 1);
      }
    } catch (err) {
      setImportError(messageOf(err));
    } finally {
      setImporting(null);
    }
  };
  useEffect(() => {
    const controller = new AbortController();
    Promise.all([listIncidents(controller.signal), listScenes(controller.signal)]).then(
      ([incidents, scenes]) => {
        const byId = new Map(scenes.map((s) => [s.id, s]));
        setEntries(incidents.map((incident) => ({ incident, scene: byId.get(incident.id) ?? null, done: doneOf(byId.get(incident.id) ?? null) })));
        setError(null);
        // It reads every record once, which can take a few seconds: the list does not wait for it.
        listReplaced(controller.signal).then((all) => setOlder(new Set(all.map((o) => o.incident_id))), () => undefined);
      },
      (err: unknown) => {
        if (!controller.signal.aborted) setError(messageOf(err));
      },
    );
    listDeleted(controller.signal).then(setDeleted, () => undefined);
    return () => controller.abort();
  }, [round]);

  const groups = useMemo(() => {
    const words = find.trim().toLowerCase();
    const shown = (entries ?? []).filter(({ incident: i }) => (!onlyOlder || older.has(i.id)) && `${i.name ?? ''} ${i.decision ? DECISION[i.decision] : ''} ${i.file_name} ${clock(i.time_s)} ${i.note_preview}`.toLowerCase().includes(words));
    if (order === 'new') return shown.length ? [{ name: 'Newest first', entries: shown }] : [];
    const names = [...new Set(shown.map((e) => e.incident.file_name))];
    return names.map((name) => ({ name: videoName(name), entries: shown.filter((e) => e.incident.file_name === name).sort((a, b) => a.incident.time_s - b.incident.time_s) }));
  }, [entries, find, order, onlyOlder, older]);
  const olderHere = (entries ?? []).filter((e) => older.has(e.incident.id)).length;
  if (onlyOlder && olderHere === 0) setOnlyOlder(false);

  return (
    <div className="page">
      <header className="page__head">
        <h1>Incidents</h1>
        {entries?.length ? (
          <>
            <Segments label="Order" value={order} options={[['video', 'By video'], ['new', 'Newest']]} onChange={setOrder} />
            {olderHere > 0 ? <button type="button" className="button" aria-pressed={onlyOlder} data-tip="Something in them was made by a model that has been replaced since. Open one and look under Model versions." onClick={() => setOnlyOlder(!onlyOlder)}>Older models ({olderHere})</button> : null}
            <input className="field" type="search" placeholder="Find a match, time or note" aria-label="Find an incident" value={find} onChange={(e) => setFind(e.target.value)} />
          </>
        ) : null}
        <input ref={file} type="file" accept=".zip" hidden aria-label="A project’s file" onChange={(e) => {
          const chosen = e.target.files?.[0];
          e.target.value = ''; // the same one can be chosen again
          if (chosen) void bringIn(chosen);
        }} />
        <Button disabled={importing !== null} tip="Open a project exported here or on another computer" onClick={() => file.current?.click()}>Import project</Button>
        <Button kind="main" onClick={() => go({ screen: 'new', video: null, at: null })}>New incident</Button>
      </header>
      <main className="page__body">
        {features?.keeps_projects === false ? <p className="note">Incidents are deleted at the end of your visit. Export one to keep it.</p> : null}
        {importing !== null ? <Working label={`Importing ${importing}`} /> : null}
        {importError !== null ? <Alert tone="bad" title="The project was not imported"><p>{importError}</p></Alert> : null}
        {imported !== null ? (
          <Alert tone="ok" title={`Imported ${imported.name}`}>
            {imported.copy_of_one_here ? <p>It was here already, so this is a second one beside it.</p> : null}
            {!imported.video_found && imported.incident_id !== null ? <p>Its video is not on this computer. Put it in the data folder, under any name, and it is found by itself. Until then every step works on the saved frame, but the play cannot be followed.</p> : null}
            {imported.left_out.length > 0 ? <p>It is from a later version of the app. Left out: {imported.left_out.join(', ')}.</p> : null}
            {imported.incident_id !== null ? <Button onClick={() => go({ screen: 'incident', id: imported.incident_id!, step: null })}>Open it</Button> : <p>No moment was chosen in it yet, so there is nothing to open.</p>}
          </Alert>
        ) : null}
        {undo !== null ? <Alert tone="ok" title={`Deleted ${undo.name}`}><p>It is in Recently deleted, below.</p><Button disabled={busy} onClick={() => restore(undo.id)}>Undo</Button></Alert> : null}
        {problem !== null ? <Alert tone="bad" title="That did not work"><p>{problem}</p></Alert> : null}
        {error !== null ? <Alert tone="bad" title="The incidents could not be read"><p>{error}</p><Button onClick={() => setRound(round + 1)}>Try again</Button></Alert> : null}
        {entries === null && error === null ? <Working label="Reading the incidents" /> : null}
        {groups.map((g) => (
          <section key={g.name} className="cards">
            <h2>{g.name}<small>{plural(g.entries.length, 'incident')}</small></h2>
            <ul>{g.entries.map((e) => (
              <li key={e.incident.id}>
                <Card
                  entry={e} older={older.has(e.incident.id)}
                  onRename={(name) => void change(() => renameIncident(e.incident.id, name))}
                  onDelete={() => void change(async () => setUndo(await deleteIncident(e.incident.id)))}
                />
              </li>
            ))}</ul>
          </section>
        ))}
        {entries !== null && groups.length === 0 ? (
          <div className="empty-page">
            <p>{entries.length === 0 ? 'No incidents yet. Choose a video and go to the pass you want to check.' : `Nothing matches “${find}”.`}</p>
          </div>
        ) : null}
        <Deleted all={deleted} busy={busy} onBack={restore} onGone={(id) => void change(async () => {
          if (undo?.id === id) setUndo(null);
          await deleteForGood(id);
        })} />
        {features?.developer_tools ? <footer className="page__foot"><a href="workbench.html">Workbench: every tool and measurement</a></footer> : null}
      </main>
    </div>
  );
}
