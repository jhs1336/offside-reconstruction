/** The videos incidents are from, and what is saved about each. */
import { useState } from 'react';
import { videoName } from '../format';
import { go } from '../route';
import { Button, Facts, Section } from '../ui/controls';
import { listKnownVideos, videoFileUrl } from './dev-api';
import { FileView } from './FileView';
import { bytes, when } from './format';
import { Column, Columns, Problem, Table } from './ui';
import { useRead } from './use-read';

export function VideosTab({ active, onIncident }: { readonly active: boolean; readonly onIncident: (id: string) => void }) {
  const videos = useRead(active ? 'videos' : null, listKnownVideos);
  const [picked, setPicked] = useState<string | null>(null);
  const [name, setName] = useState<string | null>(null);
  const all = videos.data ?? [];
  const video = all.find((v) => v.id === picked) ?? null;
  const file = video?.files.find((f) => f.name === name) ?? null;
  return (
    <Columns>
      <Column wide={2}>
        <Section title="Videos">
          <Problem text={videos.error} />
          <Table label="Videos" rows={all} keyOf={(v) => v.id} current={picked} onPick={(v) => { setPicked(v.id); setName(null); }} none={videos.data === null ? 'Reading.' : 'None.'} columns={[
            { head: 'Video', cell: (v) => (v.file_name === null ? 'No incident is from it' : videoName(v.file_name)) },
            { head: 'State', cell: (v) => (v.source_path !== null && !v.found ? <em>not there now</em> : v.state) },
            { head: 'Incidents', right: true, cell: (v) => v.incidents.length },
            { head: 'Files', right: true, cell: (v) => v.files.length },
          ]} />
        </Section>
      </Column>
      {video !== null ? (
        <Column wide={2}>
          <Section title={video.file_name ?? video.id}>
            <Facts rows={[['ID', <code key="i">{video.id}</code>], ['Where', video.source_path ?? 'not known until it is opened']]} />
            {video.source_path !== null && video.found ? <div className="actions"><Button onClick={() => go({ screen: 'new', video: video.source_path, at: null })}>New incident from it</Button></div> : null}
          </Section>
          <Section title="Incidents"><Table label="Its incidents" rows={video.incidents} keyOf={(i) => i} onPick={onIncident} columns={[{ head: 'ID', cell: (i) => i }]} /></Section>
          <Section title="What is saved about it">
            <Table label="Its files" rows={video.files} keyOf={(f) => f.name} current={name} onPick={(f) => setName(f.name)} none="Nothing yet." columns={[{ head: 'File', cell: (f) => f.name }, { head: 'Size', right: true, cell: (f) => bytes(f.size_bytes) }, { head: 'Changed', cell: (f) => when(f.modified_at) }]} />
          </Section>
        </Column>
      ) : null}
      {video !== null && file !== null ? <Column wide={2}><FileView url={videoFileUrl(video.id, file.name)} name={file.name} version={file.modified_at} /></Column> : null}
    </Columns>
  );
}
