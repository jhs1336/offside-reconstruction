/** Saving what is on screen: the footage and the 3D as pictures, and the whole scene as data. */
import { flushSync } from 'react-dom';
import { createRoot } from 'react-dom/client';
import { apiFetch } from '../../api-url';
import { makeReport } from '../../offside/verdict-api';
import { exportUrl, projectOf } from '../../projects/projects-api';
import { BALL_KEY } from '../../selection/selection';
import { WEBSITE } from '../../site/on';
import { savedFile } from '../../site/saver';
import { incidentFrameUrl } from '../../video/incidents-api';
import { finalSceneUrl } from '../../world/scene-api';
import { badgeOf } from '../people';
import { boxOf, distancesOn, Layers, numbered } from './Footage';
import { drawTag } from './tags';
import type { Work } from './work';

function download(url: string, name: string): void {
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
}
function saveBlob(blob: Blob, name: string): void {
  const url = URL.createObjectURL(blob);
  download(url, name);
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
const asPng = (canvas: HTMLCanvasElement) =>
  new Promise<Blob>((done, fail) => canvas.toBlob((blob) => (blob === null ? fail(new Error('The picture could not be made.')) : done(blob)), 'image/png'));
export const savePicture = async (canvas: HTMLCanvasElement, name: string) => saveBlob(await asPng(canvas), `${name}.png`);

const load = (src: string) =>
  new Promise<HTMLImageElement>((done, fail) => {
    const image = new Image();
    image.onload = () => done(image);
    image.onerror = () => fail(new Error('The frame could not be read.'));
    image.src = src;
  });
const dataUrl = async (src: string): Promise<string> => {
  const blob = await (await apiFetch(src)).blob();
  return new Promise((done, fail) => {
    const reader = new FileReader();
    reader.onload = () => done(reader.result as string);
    reader.onerror = () => fail(new Error('The frame could not be read.'));
    reader.readAsDataURL(blob);
  });
};

/** The frame with the open step's drawing on it, apart from the screen: however small it is shown there. */
function drawing(work: Work): SVGSVGElement {
  const { width, height } = work;
  const host = document.createElement('div');
  const root = createRoot(host);
  flushSync(() =>
    root.render(
      <svg xmlns="http://www.w3.org/2000/svg" width={width} height={height} viewBox={`0 0 ${width} ${height}`}>
        <image href={incidentFrameUrl(work.id)} width={width} height={height} />
        <Layers work={work} u={width / 1100} id="export" />
      </svg>,
    ),
  );
  const svg = host.firstElementChild!.cloneNode(true) as SVGSVGElement;
  root.unmount();
  return svg;
}

/** The whole frame with what is drawn on it, at the video's own size. */
export async function footagePicture(work: Work): Promise<HTMLCanvasElement> {
  const { width, height } = work;
  // An image cannot load other images: those inside the drawing are written into it.
  const copy = drawing(work);
  for (const image of copy.querySelectorAll('image')) image.setAttribute('href', await dataUrl(image.getAttribute('href')!));
  const url = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(copy)], { type: 'image/svg+xml' }));
  const canvas = document.createElement('canvas');
  [canvas.width, canvas.height] = [width, height];
  const ctx = canvas.getContext('2d')!;
  try {
    ctx.drawImage(await load(url), 0, 0, width, height);
  } finally {
    URL.revokeObjectURL(url);
  }
  const k = width / 1000;
  if (['players', 'teams', 'bodies', 'offside'].includes(work.step.id)) {
    for (const p of numbered(work)) {
      const b = boxOf(work, p.key);
      if (b) drawTag(ctx, b.x + b.w / 2, b.y - 5 * k, badgeOf(p), work.paint(p), k, p.key === work.current);
    }
  }
  for (const d of distancesOn(work, (x, y) => [x, y], [width, height], k)) drawTag(ctx, d.x, d.bottom, d.text, d.paint, (d.main ? 1.25 : 1) * k);
  return canvas;
}

/** What was decided, on one page. `about`: the attacker it is about; `scene`: the 3D as it is shown. */
export async function saveReport(work: Work, about: string, scene: HTMLCanvasElement | null, name: string): Promise<void> {
  await work.saveNow();
  const footage = await footagePicture({ ...work, attacker: work.margins.get(about) ?? work.attacker, others: [], current: about });
  const names = Object.fromEntries([...work.byKey.keys(), BALL_KEY].map((key) => [key, work.nameOf(key)]));
  saveBlob(await makeReport(work.id, await asPng(footage), scene === null ? null : await asPng(scene), { ...names, team0: work.teamName(0), team1: work.teamName(1) }), `${name} report.pdf`);
}

/** The whole project as one file, to keep or to open on another computer. */
export async function saveProject(work: Work, video: boolean, name: string): Promise<void> {
  await work.saveNow();
  const saved = WEBSITE && !video ? await savedFile(work.id) : null;
  if (saved !== null) return saveBlob(saved, `${name}.offside.zip`);
  await downloadFrom(exportUrl(await projectOf(work.id), video), WEBSITE ? `${name}.offside.zip` : '');
}
/** On the website it is fetched here, so that a server that has stopped is started again first. */
async function downloadFrom(url: string, name: string): Promise<void> {
  if (!WEBSITE) return download(url, name);
  const response = await apiFetch(url);
  if (!response.ok) throw new Error('The file could not be made.');
  saveBlob(await response.blob(), name);
}

export const saveData = (work: Work, name: string): Promise<void> => downloadFrom(finalSceneUrl(work.id), `${name}.json`);
