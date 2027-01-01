/** Every incident, by the video it is from. */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { apiUrl } from '../../api-url';
import { deleteForGood, deleteIncident, importProject, listDeleted, putBack, renameIncident, type DeletedProject, type ImportedProject } from '../../projects/projects-api';
import { listScenes, type SceneListEntry } from '../../world/scene-api';
import { listIncidents, type IncidentSummary } from '../../video/incidents-api';
import { useFeatures } from '../features';
import { clock, DECISION, fileSize, messageOf, plural, videoName, whenText } from '../format';
import { listReplaced } from '../incident/plan';
import { go } from '../route';
import { ShowVideo } from '../ShowVideo';
import { Alert, Button, Segments, Working } from '../ui/controls';
import { Card } from './Card';
import { doneOf } from './done';
import { Storage } from './Storage';

interface Entry {
  readonly incident: IncidentSummary;
  readonly scene: SceneListEntry | null;
  /** How many of the steps have a saved result. */
  readonly done: number;
}
type Order = 'video' | 'new';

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
        <span className="page__app">{__APP_NAME__}</span>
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
            {!imported.video_found && imported.incident_id !== null ? (features?.choose_files
              ? <><p>Its video was not found on this computer. If you have it, show where it is. Until then every step works on the saved frame, but the play cannot be followed.</p><ShowVideo incident={imported.incident_id} onFound={() => setImported({ ...imported, video_found: true })} /></>
              : <p>Its video is not on this computer. Put it in the data folder, under any name, and it is found by itself. Until then every step works on the saved frame, but the play cannot be followed.</p>) : null}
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
                  name={e.incident.name ?? null} time={clock(e.incident.time_s)} file={e.incident.file_name} note={e.incident.note_preview} decision={e.incident.decision ?? null}
                  done={e.done} older={older.has(e.incident.id)} picture={apiUrl(`/api/incidents/${encodeURIComponent(e.incident.id)}/thumbnail?size=480`)}
                  warning="You can put it back from Recently deleted. The video stays."
                  onOpen={() => go({ screen: 'incident', id: e.incident.id, step: null })}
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
        {features?.looks_after_itself ? <Storage /> : null}
        {features?.developer_tools ? <footer className="page__foot"><a href="workbench.html">Workbench: every tool and measurement</a></footer> : null}
      </main>
    </div>
  );
}
