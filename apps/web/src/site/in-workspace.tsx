/** What the website adds to the screen of one incident: that it is saved, its video sent again, and that a demo is one. */
import { useEffect, useRef, useState } from 'react';
import { fileSize, messageOf } from '../app/format';
import { go } from '../app/route';
import { Alert, Button, Section, Working } from '../app/ui/controls';
import { getVideo } from '../video/api';
import type { IncidentRecord } from '../video/incidents-api';
import { wake } from './backend';
import { isDemo } from './demos';
import { WEBSITE } from './on';
import { saver, saveNow } from './saver';
import { sendVideo, videoFileOf } from './video-files';

/** Beside its name. */
export function SavedNote({ id }: { readonly id: string }) {
  const { state, noVideo } = saver.use();
  if (!WEBSITE || isDemo(id)) return null;
  const tip = noVideo ? 'This browser had no room for the video. Going through its frames later needs the file again.' : 'In this browser on this device, and nowhere else. Export the project to keep it elsewhere.';
  return <small className="saved" data-state={state} data-tip={state === 'saved' ? tip : undefined} role="status">{state === 'saved' ? 'Saved in this browser' : state === 'failed' ? 'Not saved' : 'Saving'}</small>;
}

/** Over the pictures, when it could not be saved. */
export function SaveProblem({ onExport }: { readonly onExport: () => void }) {
  const { state, full, error } = saver.use();
  if (!WEBSITE || state !== 'failed') return null;
  return (
    <div className="stale" role="alert">
      <p>{full ? 'This browser has no room left, so the last changes are not saved. Export the project, or delete something in the list of incidents.' : `The last changes are not saved in this browser yet: ${error} It is tried again.`}</p>
      <button type="button" onClick={onExport}>Export project</button>
      {full ? null : <button type="button" data-kind="quiet" onClick={() => void saveNow()}>Try now</button>}
    </div>
  );
}

/** Along the top of a demo. */
export const DemoNote = () => (
  <div className="demo" role="note">
    <p><strong>Demo.</strong> Look at every step, and turn the 3D round. To correct anything, check a clip of your own.</p>
    <Button onClick={() => go({ screen: 'new', video: null, at: null })}>Check your own clip</Button>
  </div>
);

/**
 * The saved incident's video, which a new backend does not have. It is sent
 * by itself where something still has to be made from it (`wanted`), and else
 * when it is asked for.
 */
export function VideoBack({ incident, wanted, onBack }: { readonly incident: IncidentRecord; readonly wanted: boolean; readonly onBack: () => void }) {
  const { video_id: id, file_name: name } = incident.video;
  /** Undefined while it is looked for; null: it is not here. */
  const [file, setFile] = useState<{ readonly name: string; readonly file: Blob } | null | undefined>(undefined);
  const [share, setShare] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const leaving = useRef<AbortController | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    leaving.current = controller;
    videoFileOf(id).then((found) => !controller.signal.aborted && setFile(found));
    return () => controller.abort();
  }, [id]);

  const send = async (chosen: { readonly name: string; readonly file: Blob }) => {
    const signal = leaving.current?.signal;
    setError(null);
    setShare(0);
    try {
      await wake();
      const sent = await sendVideo(chosen.file, chosen.name, setShare, signal);
      if (sent.id !== id) throw new Error(`This is another video than ${name}, or another copy of it.`);
      await getVideo(id);
      if (!signal?.aborted) onBack();
    } catch (err) {
      if (!signal?.aborted) setError(messageOf(err));
    } finally {
      if (!signal?.aborted) setShare(null);
    }
  };
  const begun = useRef(false);
  const due = wanted && file != null;
  useEffect(() => {
    if (!due || begun.current) return;
    begun.current = true;
    void send(file!);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once, when it is there
  }, [due]);

  if (file === undefined) return null;
  return (
    <Section title="Video">
      {error !== null ? <Alert tone="bad" title="The video was not sent"><p>{error}</p></Alert> : null}
      {share !== null ? <Working label="Sending the video" value={share} max={1} /> : file !== null ? (
        <>
          <p className="note">{wanted ? 'The play is followed through the video.' : 'Every other step works on the saved frame. Going through the frames needs the video.'}</p>
          <div className="actions"><Button onClick={() => void send(file)}>Load the video ({fileSize(file.file.size)})</Button></div>
        </>
      ) : (
        <>
          <p className="note">{name} is not saved in this browser. {wanted ? 'The play cannot be followed without it.' : 'Every other step works on the saved frame.'}</p>
          <input ref={input} type="file" accept="video/*,.mkv,.ts,.mts" hidden aria-label="The video" onChange={(e) => {
            const chosen = e.target.files?.[0];
            e.target.value = '';
            if (chosen) void send({ name: chosen.name, file: chosen });
          }} />
          <div className="actions"><Button onClick={() => input.current?.click()}>Choose the video again</Button></div>
        </>
      )}
    </Section>
  );
}
