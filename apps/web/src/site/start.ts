/** Puts the website between the interface and its backend, before anything is drawn. */
import { putBetween } from '../api-url';
import { lookUrl, pictureFailed, send } from './backend';
import { answerDemo, demoUrl, loadDemos } from './demos';
import { askDoor, leaveDoor } from './door';
import { isUnsaved, startSaving } from './saver';

export async function startSite(): Promise<void> {
  putBetween({
    url: (path) => lookUrl(demoUrl(path)),
    // A picture that is in the browser already has an address of its own.
    send: async (url, init) => (url.startsWith('/') ? ((await answerDemo(url, init)) ?? send(url, init)) : fetch(url, init)),
    failed: pictureFailed,
  });
  startSaving();
  // Pictures on the page: errors do not come up from them, but can be seen on the way down.
  document.addEventListener('error', ({ target }) => {
    const url = target instanceof HTMLImageElement ? target.src : target instanceof SVGImageElement ? target.href.baseVal : null;
    if (url !== null) pictureFailed(url.replace(location.origin, ''));
  }, true);
  window.addEventListener('beforeunload', (e) => {
    if (isUnsaved()) e.preventDefault(); // the browser asks whether to leave
  });
  window.addEventListener('pagehide', leaveDoor);
  // Brought back by the browser as it was: say that somebody is there after all.
  window.addEventListener('pageshow', (e) => {
    if (e.persisted) askDoor().catch(() => undefined);
  });
  await loadDemos();
}
