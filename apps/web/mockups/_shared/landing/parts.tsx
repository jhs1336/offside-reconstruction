/** Small pieces that several landing pages use. How they look is up to each page. */
import { appShot } from './calls';
import { COMPARE } from './facts';
import { DownloadLink, WebLink } from './Links';
import './parts.css';

/** Website or download, side by side, each column ending in its button. */
export const Compare = () => (
  <div className="compare__table" data-scrolls>
    <table>
      <thead><tr><th scope="col"><span className="unseen">What</span></th><th scope="col">Website</th><th scope="col">Windows app</th></tr></thead>
      <tbody>{COMPARE.map(([what, web, app]) => <tr key={what}><th scope="row">{what}</th><td>{web}</td><td>{app}</td></tr>)}</tbody>
      <tfoot><tr><td /><td><WebLink className="button button--main">Use the website</WebLink></td><td><DownloadLink className="button">Download for Windows</DownloadLink></td></tr></tfoot>
    </table>
  </div>
);

/** Where the attacker is measured to be, and how far that could be off, on one scale with the line. */
export function Range({ m, range }: { readonly m: number; readonly range: number }) {
  const [low, high] = [Math.min(-0.25, m - range), Math.max(0.25, m + range)];
  const pad = (high - low) * 0.12;
  const at = (v: number) => `${((v - low + pad) / (high - low + 2 * pad)) * 100}%`;
  return (
    <div className="range" aria-hidden="true">
      <i className="range__span" style={{ left: at(m - range), right: `calc(100% - ${at(m + range)})` }} />
      <i className="range__line" style={{ left: at(0) }} />
      <i className="range__at" style={{ left: at(m) }} />
      <span style={{ left: at(0) }}>Line</span>
    </div>
  );
}

/** Part of a screenshot of the app (they are 2400 by 1504), large enough to read. */
export function Shot({ name, crop: [x, y, width, height] = [0, 0, 2400, 1504], alt }: {
  readonly name: string;
  readonly crop?: readonly [x: number, y: number, width: number, height: number];
  readonly alt: string;
}) {
  return (
    <div className="shot" style={{ aspectRatio: `${width} / ${height}` }}>
      <img src={appShot(name)} alt={alt} loading="lazy" style={{ width: `${(2400 / width) * 100}%`, left: `${(-x / width) * 100}%`, top: `${(-y / height) * 100}%` }} />
    </div>
  );
}
