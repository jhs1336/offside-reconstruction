/** The website's first screen: what is saved in this browser, and the demos. It starts no backend. */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { clock, fileSize, messageOf, plural } from '../app/format';
import { Card } from '../app/library/Card';
import { go } from '../app/route';
import { Alert, Button, Tips, Working } from '../app/ui/controls';
import { backend, deleteThere, renameThere } from './backend';
import { bringIn } from './bring-in';
import { listDemos } from './demos';
import { askDoor, type Standing } from './door';
import { Download, Progress } from './Gate';
import { deleteHere, forgetUnsaved, saver, saveNow } from './saver';
import { isFull, listKept, listVideos, removeEverything, removeVideos, renameKept, type Kept, type KeptVideo } from './shelf';
import { leftText, whyNot } from './words';

const open = (id: string) => go({ screen: 'incident', id, step: null });

function KeptCard({ kept: k, onRename, onDelete }: { readonly kept: Kept; readonly onRename: (name: string) => void; readonly onDelete: () => void }) {
  const picture = useMemo(() => URL.createObjectURL(k.picture), [k.picture]);
  useEffect(() => () => URL.revokeObjectURL(picture), [picture]);
  return (
    <Card
      name={k.name} time={clock(k.time_s)} file={k.file_name} note={k.note} decision={k.decision} done={k.done} picture={picture}
      onOpen={() => open(k.id)} onRename={onRename} onDelete={onDelete} warning="It is deleted from this browser, and cannot be put back."
    />
  );
}

/** How much room it takes, and the ways to make some. */
function Room({ kept, videos, onChange }: { readonly kept: readonly Kept[]; readonly videos: readonly KeptVideo[]; readonly onChange: (act: () => Promise<unknown>) => void }) {
  const [asking, setAsking] = useState<'all' | 'videos' | null>(null);
  const [incidentBytes, videoBytes] = [kept.reduce((n, k) => n + k.bytes, 0), videos.reduce((n, v) => n + v.bytes, 0)];
  const act = (what: () => Promise<unknown>) => {
    setAsking(null);
    onChange(what);
  };
  return (
    <div className="room">
      <p className="note">
        {plural(kept.length, 'incident')} ({fileSize(incidentBytes)}){videos.length > 0 ? ` and ${plural(videos.length, 'video')} (${fileSize(videoBytes)})` : ''} saved in this browser, and nowhere else. Another device does not have them, and clearing the browser’s data deletes them: export what matters.
      </p>
      {asking === null ? (
        <div className="actions">
          {videos.length > 0 ? <Button kind="quiet" onClick={() => setAsking('videos')}>Delete the videos</Button> : null}
          <Button kind="quiet" onClick={() => setAsking('all')}>Delete everything</Button>
        </div>
      ) : (
        <div role="alertdialog" aria-label="Delete from this browser">
          <p>{asking === 'all' ? 'Delete every incident and video saved in this browser? This cannot be undone.' : 'Delete the videos? The incidents stay, and open as before. Going through the frames then needs the file again.'}</p>
          <div className="actions">
            <Button kind="main" onClick={() => act(asking === 'all' ? async () => {
              kept.forEach((k) => {
                forgetUnsaved(k.id);
                void deleteThere(k.id);
              });
              await removeEverything();
            } : () => removeVideos(videos.map((v) => v.id)))}>Delete</Button>
            <Button kind="quiet" onClick={() => setAsking(null)}>Keep</Button>
          </div>
        </div>
      )}
    </div>
  );
}
/** Videos of incidents that were never made, or are gone. */
async function orphans(kept: readonly Kept[], videos: readonly KeptVideo[]): Promise<readonly KeptVideo[]> {
  const without = videos.filter((v) => !kept.some((k) => k.video_id === v.id));
  if (without.length > 0) await removeVideos(without.map((v) => v.id));
  return videos.filter((v) => !without.includes(v));
}

export function SiteLibrary() {
  const [kept, setKept] = useState<readonly Kept[] | null>(null);
  const [videos, setVideos] = useState<readonly KeptVideo[]>([]);
  const [standing, setStanding] = useState<Standing | null>(null);
  const [round, setRound] = useState(0);
  const [error, setError] = useState<{ readonly title: string; readonly text: string } | null>(null);
  const [importing, setImporting] = useState<{ readonly name: string; readonly share: number | null } | null>(null);
  const [find, setFind] = useState('');
  const input = useRef<HTMLInputElement>(null);
  const state = backend.use();
  const { state: saving, at } = saver.use();
  // What was just left is saved first, and read again once it is.
  useEffect(() => void saveNow(), []);
  useEffect(() => {
    let left = false;
    Promise.all([listKept(), listVideos()]).then(async ([all, there]) => {
      const used = await orphans(all, there);
      if (left) return;
      setKept(all);
      setVideos(used);
    }).catch((err: unknown) => {
      if (left) return;
      setKept([]);
      setError({ title: 'This browser does not let the website save', text: `Incidents can be checked, but are gone when you leave: export them. (${messageOf(err)})` });
    });
    return () => void (left = true);
  }, [round, at]);
  useEffect(() => {
    const controller = new AbortController();
    askDoor(controller.signal).then(setStanding, () => undefined);
    return () => controller.abort();
  }, []);

  const change = useCallback((act: () => Promise<unknown>) => {
    setError(null);
    act().catch((err: unknown) => setError({ title: 'That did not work', text: isFull(err) ? 'This browser has no room left.' : messageOf(err) })).finally(() => setRound((n) => n + 1));
  }, []);
  const take = async (file: File) => {
    setError(null);
    setImporting({ name: file.name, share: null });
    try {
      const made = await bringIn(file, (share) => setImporting({ name: file.name, share }));
      if (made.incident_id === null) throw new Error('No moment was chosen in it yet, so there is nothing to open.');
      open(made.incident_id);
    } catch (err) {
      if (!['refused', 'failed'].includes(backend.get().phase)) setError({ title: 'The project was not imported', text: messageOf(err) });
    } finally {
      setImporting(null);
    }
  };

  const words = find.trim().toLowerCase();
  const shown = (kept ?? []).filter((k) => `${k.name ?? ''} ${k.file_name} ${clock(k.time_s)} ${k.note}`.toLowerCase().includes(words));
  const no = standing !== null && !standing.open ? whyNot(standing) : null;
  const demos = listDemos();
  return (
    <div className="page">
      <header className="page__head">
        <span className="page__app">{__APP_NAME__}</span>
        <h1>Incidents</h1>
        {kept !== null && kept.length > 5 ? <input className="field" type="search" placeholder="Find a match, time or note" aria-label="Find an incident" value={find} onChange={(e) => setFind(e.target.value)} /> : null}
        <input ref={input} type="file" accept=".zip" hidden aria-label="A project’s file" onChange={(e) => {
          const chosen = e.target.files?.[0];
          e.target.value = ''; // the same one can be chosen again
          if (chosen) void take(chosen);
        }} />
        <Button disabled={importing !== null || no !== null} tip="Open a project exported here or on another computer" onClick={() => input.current?.click()}>Import project</Button>
        <Button kind="main" disabled={no !== null} onClick={() => go({ screen: 'new', video: null, at: null })}>New incident</Button>
      </header>
      <main className="page__body">
        {no !== null ? <Alert title={no.title}><p>{no.text}</p><div className="actions"><Download /></div></Alert> : null}
        {importing !== null ? (
          state.phase === 'ready' ? <Working label={`Sending ${importing.name}`} value={importing.share ?? undefined} max={1} /> : <Progress state={state} what={importing.name} />
        ) : ['refused', 'failed'].includes(state.phase) && no === null ? <Progress state={state} what="" /> : null}
        {error !== null ? <Alert tone="bad" title={error.title}><p>{error.text}</p></Alert> : null}
        {saving === 'failed' ? <Alert tone="bad" title="The last incident is not saved yet"><p>{saver.get().error} It is tried again.</p></Alert> : null}
        {kept === null ? <Working label="Reading what is saved" /> : null}
        {kept !== null && kept.length > 0 ? (
          <section className="cards">
            <h2>Saved in this browser<small>{plural(kept.length, 'incident')}</small></h2>
            <ul>{shown.map((k) => (
              <li key={k.id}><KeptCard
                kept={k}
                onRename={(name) => change(async () => {
                  await renameKept(k.id, name.trim() || null);
                  await renameThere(k.id, name.trim() || null);
                })}
                onDelete={() => change(() => deleteHere(k.id))}
              /></li>
            ))}</ul>
            {shown.length === 0 ? <p className="note">Nothing matches “{find}”.</p> : null}
            <Room kept={kept} videos={videos} onChange={change} />
          </section>
        ) : null}
        {kept !== null && kept.length === 0 ? (
          <div className="welcome">
            <p>Choose a clip with the pass you want to check. It is rebuilt in 3D, and every attacker is measured to the offside line.</p>
            <p className="note">{standing !== null && no === null ? leftText(standing) : ''} What you make is saved in this browser. There is no account.</p>
          </div>
        ) : null}
        {demos.length > 0 ? (
          <section className="cards">
            <h2>Demos<small>Finished incidents, to look round in</small></h2>
            <ul>{demos.map((d) => (
              <li key={d.id}><Card name={d.name} time={clock(d.time_s)} file={d.file_name} note={d.about} decision={null} done={6} picture={d.picture} onOpen={() => open(d.id)} /></li>
            ))}</ul>
          </section>
        ) : null}
      </main>
      <Tips />
    </div>
  );
}
