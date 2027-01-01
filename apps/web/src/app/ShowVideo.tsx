/** For an incident whose video is not where it was: the user shows where it is now. */
import { useState } from 'react';
import { showVideo } from '../video/choose';
import { messageOf } from './format';
import { Button } from './ui/controls';

export function ShowVideo({ incident, onFound }: { readonly incident: string; readonly onFound: () => void }) {
  const [busy, setBusy] = useState(false);
  const [said, setSaid] = useState<string | null>(null);
  const ask = async () => {
    setBusy(true);
    setSaid(null);
    try {
      const found = await showVideo(incident);
      if (found) onFound();
      else if (found === false) setSaid('That is another video.');
    } catch (err) {
      setSaid(messageOf(err));
    } finally {
      setBusy(false);
    }
  };
  return <>{said !== null ? <p role="alert">{said}</p> : null}<Button disabled={busy} onClick={() => void ask()}>Find the video</Button></>;
}
