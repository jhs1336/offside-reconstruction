/** The answer as live TV graphics, over the whole window. */
import { useEffect, useRef, useState } from 'react';
import { incidentFrameUrl } from '../../video/incidents-api';
import { clock, DISCLAIMER, distance, messageOf, sideOf, videoName, VERDICT } from '../format';
import { framePixel } from '../../scene/virtual-camera';
import { footagePicture, savePicture } from './export';
import { distanceAt, Layers } from './Footage';
import { Scale } from './OffsidePanels';
import { Picture } from './Picture';
import { VIEWS, type View } from './views';
import type { WorkProps } from './work';
import { World, type WorldHandle, type WorldLook } from './World';
import './matchday.css';

const LOOK: WorldLook = { sky: '#0b2136', grass: '#2f7049', plain: '#1d3a52' };
const PINK = '#ff3d8b';
/** The caption covers the bottom, so the 3D sits a little higher. */
const SHIFT = [0.04, 0.09] as const;

export function Matchday({ work: given, onClose }: WorkProps & { readonly onClose: () => void }) {
  const [view, setView] = useState<View>('behind');
  const [swapped, setSwapped] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const world = useRef<WorldHandle | null>(null);
  const root = useRef<HTMLDivElement>(null);
  // Its own colours, whatever the app's are set to.
  const work = { ...given, display: { ...given.display, plane: true, distance: true, numbers: true, grass: true, unsure: false, kit: true, lineColour: PINK } };
  const { selection, result, attacker: a, scene3d, teams } = work;
  useEffect(() => {
    root.current?.focus();
    const key = (e: KeyboardEvent) => e.key === 'Escape' && onClose();
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
  }, [onClose]);
  if (a === null || scene3d === null || result === null || selection === null) return null;

  const save = async () => {
    setError(null);
    const file = `${videoName(scene3d.incident.video_file_name)} ${clock(scene3d.incident.time_s).replace(':', '-')} result`;
    try {
      if (swapped) {
        await savePicture(await footagePicture(work), file);
      } else {
        const picture = world.current?.picture() ?? null;
        if (picture === null) throw new Error('The 3D is not ready yet.');
        await savePicture(picture, file);
      }
    } catch (err) {
      setError(messageOf(err));
    }
  };
  const footage = (
    <Picture
      src={incidentFrameUrl(work.id)} width={work.width} height={work.height} small label="The frame"
      draw={(u) => <Layers work={work} u={u} id="matchday" />}
      tags={(at, size) => {
        const label = distanceAt(work, at, size);
        const top = scene3d.world.camera ? framePixel(scene3d.world.camera, a.leading.point.world_m) : null;
        return label && top && swapped ? <span className="distance" style={{ left: label[0], top: label[1] }}>{distance(a.margin_m)}</span> : null;
      }}
    />
  );
  const rebuilt = (
    <World
      ref={world} scene={scene3d} meshes={work.meshes} teams={teams} view={view} line={work.line3d} attacker={a} current={a.key} hover={null}
      display={work.display} look={LOOK} shift={swapped ? undefined : SHIFT} onPick={(key) => work.margins.has(key) && work.pick(key)} onHover={() => undefined}
    />
  );
  const { team } = selection.attack;
  return (
    <div className="md" ref={root} role="dialog" aria-modal="true" aria-label="Matchday view" tabIndex={-1}>
      <div className="md__stage" key={swapped ? 'footage' : 'scene'}>{swapped ? footage : rebuilt}</div>
      <header className="md__bug">
        {([0, 1] as const).map((t) => <b key={t} style={{ borderColor: teams.looks[t].fill }}>{work.teamName(t)}</b>)}
        <span>{clock(scene3d.incident.time_s)}</span>
      </header>
      <aside className="md__corner">
        <div className="md__inset">
          {swapped ? rebuilt : footage}
          <button type="button" className="md__swap" onClick={() => setSwapped(!swapped)}><span>{swapped ? 'Make the 3D large' : 'Make the footage large'}</span></button>
        </div>
        <div className="md__views" role="group" aria-label="3D view">
          {VIEWS.map((v) => <button key={v.id} type="button" aria-pressed={v.id === view} onClick={() => setView(v.id)}>{v.name}</button>)}
        </div>
      </aside>
      <section className="md__caption" aria-label="Result">
        {result.attackers.length > 1 ? (
          <div className="md__tabs" role="group" aria-label="Attacker" style={{ '--team': team === null ? undefined : teams.looks[team].fill, '--team-ink': team === null ? undefined : teams.looks[team].ink } as React.CSSProperties}>
            {result.attackers.slice(0, 6).map((x) => <button key={x.key} type="button" aria-pressed={x.key === a.key} onClick={() => work.pick(x.key)}>{work.nameOf(x.key)}</button>)}
          </div>
        ) : null}
        <div className="md__plate" key={a.key}>
          <div className="md__who" data-verdict={a.classification}>
            <h1>{VERDICT[a.classification]}</h1>
            <p>{work.nameOf(a.key)}, measured {a.geometry === 'ground' ? 'where they stand' : `at the ${a.leading.point.part}`}</p>
          </div>
          <p className="md__number">{distance(a.margin_m)}<small>{sideOf(a.margin_m)}</small></p>
          <Scale a={a} kind="md__scale" />
        </div>
        <p className="md__small">{error ?? DISCLAIMER}</p>
      </section>
      <footer className="md__order">
        <button type="button" className="md__back" onClick={onClose}>Back to the app (Esc)</button>
        <button type="button" className="md__save" onClick={() => void save()}>Save picture</button>
      </footer>
    </div>
  );
}
