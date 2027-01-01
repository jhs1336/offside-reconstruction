/** Starting an incident: choose a video, go to the pass, use that frame. */
import { useEffect, useRef, useState } from 'react';
import { requestJson } from '../../video/api';
import { createIncident, listIncidents } from '../../video/incidents-api';
import { ChooseFile } from '../../site/ChooseFile';
import { chooseVideo } from '../../video/choose';
import { useVideoLoader } from '../../video/use-video-loader';
import { DevSlot } from '../dev/slots';
import { useFeatures } from '../features';
import { fileSize, messageOf, videoName } from '../format';
import { STEPS } from '../incident/steps';
import { go } from '../route';
import { Alert, Button, IconButton, Tips, Working } from '../ui/controls';
import { Frames, MomentDetails, MomentList, MomentPicture } from './Moment';
import { useMoment } from './use-moment';

interface VideoFile {
  readonly path: string;
  readonly file_name: string;
  readonly folder: string;
  readonly size_bytes: number;
}

function ChooseVideo() {
  const features = useFeatures();
  if (features === null) return <div className="page"><main className="page__body"><Working label="Looking for videos" /></main></div>;
  return features.open_local_files ? <VideosHere anywhere={features.choose_files} /> : <ChooseFile />;
}

/** Those in the folders of the computer the backend is on; `anywhere`: and any other on it. */
function VideosHere({ anywhere }: { readonly anywhere: boolean }) {
  const [files, setFiles] = useState<readonly VideoFile[] | null>(null);
  /** Videos with incidents: their folders come first. */
  const [used, setUsed] = useState<ReadonlySet<string>>(new Set());
  const [error, setError] = useState<string | null>(null);
  const [path, setPath] = useState('');
  const [find, setFind] = useState('');
  const [choosing, setChoosing] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    requestJson<VideoFile[]>('/api/videos', { signal: controller.signal }).then(setFiles, (err: unknown) => {
      if (!controller.signal.aborted) setError(messageOf(err));
    });
    listIncidents(controller.signal).then((all) => setUsed(new Set(all.map((i) => i.file_name))), () => undefined);
    return () => controller.abort();
  }, []);
  const open = (video: string) => go({ screen: 'new', video, at: null });
  const choose = async () => {
    setChoosing(true);
    setError(null);
    try {
      const chosen = await chooseVideo();
      if (chosen !== null) open(chosen);
    } catch (err) {
      setError(messageOf(err));
    } finally {
      setChoosing(false);
    }
  };
  const shown = (files ?? []).filter((f) => `${f.folder} ${f.file_name}`.toLowerCase().includes(find.trim().toLowerCase()));
  const known = (folder: string) => shown.some((f) => f.folder === folder && used.has(f.file_name));
  const folders = [...new Set(shown.map((f) => f.folder))].sort((a, b) => Number(known(b)) - Number(known(a)));
  return (
    <div className="page">
      <header className="page__head">
        <IconButton icon="back" label="All incidents" onClick={() => go({ screen: 'library' })} />
        <h1>Choose a video</h1>
        {files !== null && files.length > 8 ? <input className="field" type="search" placeholder="Find a match" aria-label="Find a video" value={find} onChange={(e) => setFind(e.target.value)} /> : null}
        {anywhere ? <Button kind="main" disabled={choosing} tip="Any video on this computer" onClick={() => void choose()}>Choose a file</Button> : null}
      </header>
      <main className="page__body page__body--narrow">
        {error ? <Alert tone="bad" title={files === null ? 'The videos could not be listed' : 'That did not work'}><p>{error}</p></Alert> : null}
        {files === null && !error ? <Working label="Looking for videos" /> : null}
        {folders.map((folder) => (
          <section key={folder} className="videos">
            <h2>{folder.split('/').at(-1) || 'Videos'}</h2>
            <ul>
              {shown.filter((f) => f.folder === folder).map((f) => (
                <li key={f.path}><button type="button" onClick={() => open(f.path)}><span>{videoName(f.file_name)}</span><small>{fileSize(f.size_bytes)}</small></button></li>
              ))}
            </ul>
          </section>
        ))}
        {files !== null && shown.length === 0 ? <p className="note">{files.length > 0 ? `No video matches “${find}”.` : anywhere ? 'There are no videos in the folders the app looks in. Choose a file from anywhere on this computer.' : 'There are no videos in the data folder yet.'}</p> : null}
        {anywhere ? null : <form className="path" onSubmit={(e) => { e.preventDefault(); if (path.trim()) open(path.trim()); }}>
          <label htmlFor="path">Or give the file’s path</label>
          <input id="path" className="field" spellCheck={false} autoComplete="off" placeholder="C:\…\data\samples\clip.mkv" value={path} onChange={(e) => setPath(e.target.value)} />
          <Button type="submit" disabled={path.trim() === ''}>Open</Button>
          <p className="note">It has to be in the project’s data folder, or one listed in OFFSIDE_MEDIA_ROOTS.</p>
        </form>}
      </main>
      <Tips />
    </div>
  );
}

function ChooseMoment({ path, at }: { readonly path: string; readonly at: number | null }) {
  const { video, timeline, error, load } = useVideoLoader();
  useEffect(() => void load(path), [load, path]);
  const m = useMoment({ video, timeline, start: at ?? 0, active: true });
  const note = useRef('');
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const use = async () => {
    if (timeline === null || m.videoId === null) return;
    setSaving(true);
    setSaveError(null);
    try {
      const from = m.suggested === null ? null : { scan_id: m.suggested.scanId, touch_id: m.suggested.touch.id };
      const made = await createIncident(m.videoId, timeline.pts[m.frame], { note: note.current, points: [] }, from);
      go({ screen: 'incident', id: made.id, step: 'pitch' });
    } catch (err) {
      setSaveError(messageOf(err));
      setSaving(false);
    }
  };
  const name = video?.file_name ?? path.split(/[\\/]/).at(-1) ?? path;
  return (
    <div className="app" data-left data-right>
      <header className="top">
        <div className="file">
          <IconButton icon="back" label="Choose another video" onClick={() => go({ screen: 'new', video: null, at: null })} />
          <h1>{videoName(name)}</h1>
        </div>
        <ol className="process" aria-label="Steps">
          {STEPS.map((s, i) => (
            <li key={s.id} data-state={i === 0 ? 'open' : 'locked'}>
              <button type="button" disabled={i > 0} aria-current={i === 0 ? 'step' : undefined} data-tip={i > 0 ? `Finish ${STEPS[i - 1].name} first` : s.question}><b>{i + 1}</b>{s.name}</button>
            </li>
          ))}
        </ol>
        <div className="next">
          <Button kind="main" disabled={!m.settled || saving} onClick={() => void use()}>{saving ? 'Saving' : 'Use this frame'}</Button>
        </div>
      </header>
      <aside className="side side--left" aria-label="Moment">
        <div className="ask"><h2>Moment</h2><p>{STEPS[0].question}</p></div>
        {error === null ? <MomentList moment={m} /> : null}
      </aside>
      <main className="main main--plain">
        <div className="pictures">
          {error !== null ? <div className="empty"><Alert tone="bad" title="The video could not be opened"><p>{error}</p></Alert></div>
            : timeline === null ? <div className="empty"><Working label="Reading the time of every frame" usual="A whole half can take a few minutes" /></div>
              : <MomentPicture moment={m} />}
        </div>
        <Frames moment={m} chosenFrame={null} />
      </main>
      <aside className="side side--right" aria-label="Details">
        {timeline !== null ? <MomentDetails moment={m} chosenFrame={null} note="" onNote={(t) => { note.current = t; }} onUse={() => void use()} busy={saving}>{saveError ? <Alert tone="bad" title="It was not saved"><p>{saveError}</p></Alert> : null}</MomentDetails> : null}
      </aside>
      <Tips />
      {__DEV_TOOLS__ ? <DevSlot name="incident" work={null} moment={m} /> : null}
    </div>
  );
}

export function NewIncident({ video, at }: { readonly video: string | null; readonly at: number | null }) {
  return video === null ? <ChooseVideo /> : <ChooseMoment key={video} path={video} at={at} />;
}
