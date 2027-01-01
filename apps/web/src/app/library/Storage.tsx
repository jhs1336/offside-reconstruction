/** The desktop app: where the projects are, how much room everything takes, and what the models run on. Folded away at the end of the list. */
import { useEffect, useState } from 'react';
import { fileSize, messageOf } from '../format';
import { aboutTheApp, chooseCard, chooseFolder, emptyCache, goToFolder, showFolder, untilItIsBack, type AboutTheApp, type PlaceFound } from '../this-app';
import { Alert, Button, Working } from '../ui/controls';

const RUNS_ON = { cu128: 'NVIDIA graphics card', xpu: 'Intel Arc graphics', cpu: 'Processor' } as const;
/** Less than this is not worth a button. */
const SMALL = 5_000_000;

export function Storage() {
  const [open, setOpen] = useState(false);
  const [about, setAbout] = useState<AboutTheApp | null>(null);
  const [round, setRound] = useState(0);
  const [place, setPlace] = useState<PlaceFound | null>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [leaving, setLeaving] = useState(false);
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    aboutTheApp(controller.signal).then(setAbout, (err: unknown) => {
      if (!controller.signal.aborted) setProblem(messageOf(err));
    });
    return () => controller.abort();
  }, [open, round]);
  const act = async (what: () => Promise<unknown>) => {
    setBusy(true);
    setProblem(null);
    try {
      await what();
    } catch (err) {
      setProblem(messageOf(err));
    } finally {
      setBusy(false);
      setRound((n) => n + 1);
    }
  };
  /** The app ends and starts again. */
  const leave = (what: () => Promise<unknown>) => void act(async () => {
    await what();
    setLeaving(true);
    void untilItIsBack();
  });
  if (leaving) return <div className="over"><div><Working label="Starting again" /></div></div>;
  return (
    <details className="deleted storage" open={open} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>Storage and graphics card</summary>
      {problem !== null ? <Alert tone="bad" title="That did not work"><p>{problem}</p></Alert> : null}
      {about === null ? (problem === null ? <Working label="Looking" /> : null) : (
        <ul>
          <li>
            <span>Projects: {fileSize(about.projects_bytes)}<small>{about.folder}</small></span>
            <Button disabled={busy} onClick={() => void act(showFolder)}>Open folder</Button>
            <Button kind="quiet" disabled={busy || about.busy} tip={about.busy ? 'Wait until nothing is running' : undefined} onClick={() => void act(async () => setPlace(await chooseFolder()))}>Move</Button>
          </li>
          {place !== null ? (
            <li>
              <span>{place.how === 'move'
                ? <>Move everything ({fileSize(place.bytes)}) to {place.folder}? The app starts again.</>
                : <>There are projects in {place.folder} already. The app starts again with those. The ones you see now stay in {about.folder}.</>}</span>
              <Button kind="main" disabled={busy} onClick={() => leave(() => goToFolder(place.folder))}>{place.how === 'move' ? 'Move' : 'Use those'}</Button>
              <Button kind="quiet" disabled={busy} onClick={() => setPlace(null)}>Cancel</Button>
            </li>
          ) : null}
          <li>
            <span>Cache: {about.cache_bytes < SMALL ? 'empty' : fileSize(about.cache_bytes)}<small>Makes changes to an incident quicker. Nothing of a project is in it</small></span>
            <Button disabled={busy || about.cache_bytes < SMALL} onClick={() => void act(emptyCache)}>Empty</Button>
          </li>
          {about.runs_on !== null ? (
            <li>
              <span>The models run on: {RUNS_ON[about.runs_on]}</span>
              <Button disabled={busy || about.busy} tip={about.busy ? 'Wait until nothing is running' : undefined} onClick={() => leave(chooseCard)}>Change</Button>
            </li>
          ) : null}
          <li><span>Free on this drive: {fileSize(about.free_bytes)}<small>Version {about.version}</small></span></li>
        </ul>
      )}
    </details>
  );
}
