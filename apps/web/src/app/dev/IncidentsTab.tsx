/** Every incident with what it has, and what the app has no button for: copying one, and removing it. */
import { useState } from 'react';
import { listIncidents } from '../../video/incidents-api';
import { listScenes } from '../../world/scene-api';
import { clock, videoName } from '../format';
import { go } from '../route';
import { Button } from '../ui/controls';
import { archiveUrl, copyIncident, removeIncident } from './dev-api';
import { reloadApp } from './door';
import { when } from './format';
import { Problem, Table } from './ui';
import { useAct, useRead } from './use-read';

const Has = ({ it }: { readonly it: boolean | undefined }) => (it ? <span className="dev-good">yes</span> : <span className="note">no</span>);

export function IncidentsTab({ active, current }: { readonly active: boolean; readonly current: string | null }) {
  const all = useRead(active ? `incidents ${current}` : null, (signal) => Promise.all([listIncidents(signal), listScenes(signal)]).then(([incidents, scenes]) => {
    const has = new Map(scenes.map((s) => [s.id, s]));
    return incidents.map((i) => ({ ...i, has: has.get(i.id) }));
  }));
  const [find, setFind] = useState('');
  const { busy, error, act } = useAct();
  const words = find.trim().toLowerCase();
  const shown = (all.data ?? []).filter((i) => `${i.file_name} ${clock(i.time_s)} ${i.note_preview} ${i.id}`.toLowerCase().includes(words));
  const change = (name: string, does: () => Promise<unknown>) => void act(name, does).then((done) => {
    all.again();
    if (done && current === null) reloadApp();
  });
  return (
    <div className="dev-page">
      <header><span>{all.data === null ? '' : `${shown.length} of ${all.data.length}`}</span><input className="field" type="search" placeholder="Find a match, time, note or ID" aria-label="Find an incident here" value={find} onChange={(e) => setFind(e.target.value)} /></header>
      <div className="dev-column section">
        <Problem text={error ?? all.error} />
        <Table label="Incidents" rows={shown} keyOf={(i) => i.id} current={current} onPick={(i) => go({ screen: 'incident', id: i.id, step: null })} none={all.data === null ? 'Reading.' : 'None.'} columns={[
          { head: 'Match', cell: (i) => videoName(i.file_name) },
          { head: 'Time', cell: (i) => clock(i.time_s) },
          { head: 'Frame', right: true, cell: (i) => i.frame_index },
          { head: 'Note', long: true, cell: (i) => i.note_preview },
          { head: 'Pitch', cell: (i) => <Has it={i.has?.calibration} /> },
          { head: 'People', cell: (i) => <Has it={i.has?.detections} /> },
          { head: 'Camera', cell: (i) => <Has it={i.has?.camera_track} /> },
          { head: 'Tracks', cell: (i) => <Has it={i.has?.player_tracks} /> },
          { head: 'Ball', cell: (i) => <Has it={i.has?.ball_track} /> },
          { head: 'Bodies', cell: (i) => i.has?.bodies.join(', ') || <Has it={false} /> },
          { head: 'Made', cell: (i) => when(i.created_at) },
          { head: 'ID', cell: (i) => <code>{i.id.slice(4, 12)}</code> },
          {
            head: '', right: true, cell: (i) => (
              <span className="actions" onClick={(e) => e.stopPropagation()}>
                <Button disabled={busy !== null} onClick={() => change('copy', () => copyIncident(i.id))}>Copy</Button>
                <a className="button" href={archiveUrl(i.id)} download>Zip</a>
                <Button disabled={busy !== null || i.id === current} tip={i.id === current ? 'It is open: remove it from Stages' : 'It can be put back from Trash'} onClick={() => change('trash', () => removeIncident(i.id))}>Move to trash</Button>
              </span>
            ),
          },
        ]} />
      </div>
    </div>
  );
}
