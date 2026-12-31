/** Starting an incident from a file of the visitor's: it is looked at here first, then sent to the backend. */
import { useEffect, useRef, useState } from 'react';
import { useFeatures } from '../app/features';
import { fileSize, messageOf } from '../app/format';
import { go } from '../app/route';
import { Alert, Button, Check, IconButton, Tips, Working } from '../app/ui/controls';
import { NoBackend } from './ask';
import { backend, bring } from './backend';
import { askDoor, type Standing } from './door';
import { Download, Progress } from './Gate';
import { WEBSITE } from './on';
import { KINDS, whyUnfit } from './unfit';
import { keepsVideos, sendVideo, setKeepsVideos } from './video-files';
import { leftText, whyNot } from './words';

export function ChooseFile() {
  const features = useFeatures();
  const state = backend.use();
  const [standing, setStanding] = useState<Standing | null>(null);
  const [error, setError] = useState<string | null>(null);
  /** The file on its way, and how much of it has arrived (null: it is waited for the server). */
  const [sending, setSending] = useState<{ readonly name: string; readonly bytes: number; readonly share: number | null } | null>(null);
  const [over, setOver] = useState(false);
  const [keeping, setKeeping] = useState(keepsVideos);
  const input = useRef<HTMLInputElement>(null);
  const leaving = useRef<AbortController | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    leaving.current = controller;
    // How things stand is only told: whether there is a server is found out when it is started.
    if (WEBSITE) askDoor(controller.signal).then(setStanding, () => undefined);
    return () => controller.abort();
  }, []);

  const take = async (file: File) => {
    const signal = leaving.current?.signal;
    setError(null);
    setSending({ name: file.name, bytes: file.size, share: null });
    try {
      const unfit = features === null ? null : await whyUnfit(file, features);
      if (unfit !== null) throw new Error(unfit);
      const send = () => sendVideo(file, file.name, (share) => setSending({ name: file.name, bytes: file.size, share }), signal);
      // Only now that there is something to do for it.
      if (WEBSITE) await bring({});
      const video = await send().catch(async (err: unknown) => {
        // The server that was there has ended, or was lost: from the beginning, with a new one.
        if (!WEBSITE || !(err instanceof NoBackend)) throw err;
        setSending({ name: file.name, bytes: file.size, share: null });
        await bring({}, true);
        return send();
      });
      if (!signal?.aborted) go({ screen: 'new', video: video.id, at: null });
    } catch (err) {
      if (signal?.aborted) return;
      setSending(null);
      // Why there is no server is said by itself.
      if (!['refused', 'failed'].includes(backend.get().phase)) setError(messageOf(err));
    }
  };

  const no = standing !== null && !standing.open ? whyNot(standing) : null;
  /** Nothing new can be checked today: better said before a video is sent. */
  const none = standing?.left === 0;
  const busy = sending !== null;
  const waiting = WEBSITE && state.phase !== 'ready' && state.phase !== 'off';
  return (
    <div className="page">
      <header className="page__head">
        <IconButton icon="back" label="All incidents" onClick={() => go({ screen: 'library' })} />
        <h1>Choose a video</h1>
      </header>
      <main className="page__body page__body--narrow">
        {error !== null ? <Alert tone="bad" title="This video cannot be used"><p>{error}</p></Alert> : null}
        {!busy && waiting ? <Progress state={state} what="the video" /> : null}
        {none && no === null ? <Alert title="That is all for today"><p>{leftText(standing)}</p><div className="actions"><Download /></div></Alert> : null}
        {no !== null && !busy ? <Alert title={no.title}><p>{no.text}</p>{no.retry ? null : <div className="actions"><Download /></div>}</Alert> : null}
        <div
          className="drop" data-over={over || undefined}
          onDragOver={(e) => { e.preventDefault(); setOver(true); }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setOver(false);
            const file = e.dataTransfer.files[0];
            if (file && !busy && !none) void take(file);
          }}
        >
          <input ref={input} type="file" accept={['video/*', ...KINDS].join()} hidden aria-label="A video" onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = ''; // the same one can be chosen again
            if (file) void take(file);
          }} />
          {sending !== null ? (
            <Working label={sending.share === null ? 'Starting the server' : `Sending ${sending.name}`} usual={sending.share === null ? 'About half a minute' : fileSize(sending.bytes)} value={sending.share ?? undefined} max={1} />
          ) : (
            <>
              <p>Drop a video here</p>
              <Button kind="main" disabled={no !== null || none} onClick={() => input.current?.click()}>Choose a file</Button>
            </>
          )}
        </div>
        {features?.longest_video_s ? <p className="note">A clip of up to {features.longest_video_s} seconds and {features.largest_video_mb} MB, with the pass in it and some seconds on either side. {standing !== null && !none ? leftText(standing) : ''}</p> : null}
        {WEBSITE ? (
          <>
            <Check label="Save the video in this browser too" on={keeping} onChange={(on) => { setKeepsVideos(on); setKeeping(on); }} />
            <p className="note">The server deletes everything when your visit ends. Your incidents are saved in this browser. Without the video, going through its frames later needs the file again.</p>
          </>
        ) : null}
      </main>
      <Tips />
    </div>
  );
}
