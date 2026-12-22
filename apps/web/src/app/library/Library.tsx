/** Every incident, by the video it is from. */
import { useEffect, useMemo, useState } from 'react';
import { listScenes, type SceneListEntry } from '../../world/scene-api';
import { listIncidents, type IncidentSummary } from '../../video/incidents-api';
import { clock, messageOf, plural, videoName } from '../format';
import { STEPS } from '../incident/steps';
import { go } from '../route';
import { Alert, Button, Segments, Working } from '../ui/controls';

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

function Card({ entry: { incident: i, done } }: { readonly entry: Entry }) {
  return (
    <button type="button" className="card" onClick={() => go({ screen: 'incident', id: i.id, step: null })}>
      <img src={`/api/incidents/${encodeURIComponent(i.id)}/thumbnail?size=480`} alt="" loading="lazy" decoding="async" />
      <span className="card__text">
        <strong>{clock(i.time_s)}</strong>
        <small>{STATE[done]}</small>
        {i.note_preview ? <span>{i.note_preview}</span> : null}
      </span>
      <span className="card__steps" aria-hidden="true">{STEPS.map((s, n) => <i key={s.id} data-done={n < done || undefined} />)}</span>
    </button>
  );
}

export function Library() {
  const [entries, setEntries] = useState<readonly Entry[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [find, setFind] = useState('');
  const [order, setOrder] = useState<Order>('video');
  const [round, setRound] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    Promise.all([listIncidents(controller.signal), listScenes(controller.signal)]).then(
      ([incidents, scenes]) => {
        const byId = new Map(scenes.map((s) => [s.id, s]));
        setEntries(incidents.map((incident) => ({ incident, scene: byId.get(incident.id) ?? null, done: doneOf(byId.get(incident.id) ?? null) })));
        setError(null);
      },
      (err: unknown) => {
        if (!controller.signal.aborted) setError(messageOf(err));
      },
    );
    return () => controller.abort();
  }, [round]);

  const groups = useMemo(() => {
    const words = find.trim().toLowerCase();
    const shown = (entries ?? []).filter(({ incident: i }) => `${i.file_name} ${clock(i.time_s)} ${i.note_preview}`.toLowerCase().includes(words));
    if (order === 'new') return shown.length ? [{ name: 'Newest first', entries: shown }] : [];
    const names = [...new Set(shown.map((e) => e.incident.file_name))];
    return names.map((name) => ({ name: videoName(name), entries: shown.filter((e) => e.incident.file_name === name).sort((a, b) => a.incident.time_s - b.incident.time_s) }));
  }, [entries, find, order]);

  return (
    <div className="page">
      <header className="page__head">
        <h1>Incidents</h1>
        {entries?.length ? (
          <>
            <Segments label="Order" value={order} options={[['video', 'By video'], ['new', 'Newest']]} onChange={setOrder} />
            <input className="field" type="search" placeholder="Find a match, time or note" aria-label="Find an incident" value={find} onChange={(e) => setFind(e.target.value)} />
          </>
        ) : null}
        <Button kind="main" onClick={() => go({ screen: 'new', video: null, at: null })}>New incident</Button>
      </header>
      <main className="page__body">
        {error !== null ? <Alert tone="bad" title="The incidents could not be read"><p>{error}</p><Button onClick={() => setRound(round + 1)}>Try again</Button></Alert> : null}
        {entries === null && error === null ? <Working label="Reading the incidents" /> : null}
        {groups.map((g) => (
          <section key={g.name} className="cards">
            <h2>{g.name}<small>{plural(g.entries.length, 'incident')}</small></h2>
            <ul>{g.entries.map((e) => <li key={e.incident.id}><Card entry={e} /></li>)}</ul>
          </section>
        ))}
        {entries !== null && groups.length === 0 ? (
          <div className="empty-page">
            <p>{entries.length === 0 ? 'No incidents yet. Choose a video and go to the pass you want to check.' : `Nothing matches “${find}”.`}</p>
          </div>
        ) : null}
        <footer className="page__foot"><a href="workbench.html">Workbench: every tool and measurement</a></footer>
      </main>
    </div>
  );
}
