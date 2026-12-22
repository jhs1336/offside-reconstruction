/** What several steps share in the side bars: the list of people, whoever is picked, and the map. */
import { useEffect, type ReactNode } from 'react';
import { BALL_KEY } from '../../selection/selection';
import type { ScenePerson } from '../../selection/selection-api';
import { incidentFrameUrl } from '../../video/incidents-api';
import { badgeOf, plainName, type Paint } from '../people';
import { IconButton, NameField, Section } from '../ui/controls';
import { boxOf, Layers } from './Footage';
import { CloseUp } from './Picture';
import { PitchMap } from './PitchMap';
import type { Work, WorkProps } from './work';

export const Badge = ({ text, paint }: { readonly text: string; readonly paint: Paint }) => (
  <b className="badge" style={{ background: paint.fill, color: paint.ink }}>{text}</b>
);

export function PeopleRows({ work, of, note }: WorkProps & {
  readonly of: readonly ScenePerson[];
  readonly note?: (p: ScenePerson) => ReactNode;
}) {
  // Someone picked on the footage or in the 3D comes into view.
  useEffect(() => {
    document.querySelector('.row[aria-pressed="true"]')?.scrollIntoView({ block: 'nearest' });
  }, [work.current]);
  return (
    <ul className="rows">
      {of.map((p) => (
        <li key={p.key}>
          <button
            type="button"
            className="row"
            aria-pressed={p.key === work.current}
            data-hover={p.key === work.hover || undefined}
            onClick={() => work.pick(p.key)}
            onPointerEnter={() => work.setHover(p.key)}
            onPointerLeave={() => work.setHover(null)}
          >
            <Badge text={badgeOf(p)} paint={work.paint(p)} />
            <span>{work.nameOf(p.key)}</span>
            <small>{note?.(p)}</small>
          </button>
        </li>
      ))}
    </ul>
  );
}
export function Sides({ work, note, attacking, defending }: WorkProps & {
  readonly note: (p: ScenePerson) => ReactNode;
  /** Another order than by number. */
  readonly attacking?: readonly ScenePerson[];
  readonly defending?: readonly ScenePerson[];
}) {
  const { sides, selection } = work;
  if (sides === null || selection === null) return null;
  const { team } = selection.attack;
  const swatch = (t: 0 | 1 | null) => (t === null ? null : <i className="swatch" style={{ background: work.teams.looks[t].fill }} title={work.teamName(t)} />);
  return (
    <>
      <Section title="Attacking" aside={swatch(team)}>
        {sides.attacking.length ? <PeopleRows work={work} of={attacking ?? sides.attacking} note={note} /> : <p className="note">{team === null ? 'Choose the attacking team on the right.' : 'Nobody in view.'}</p>}
      </Section>
      <Section title="Defending" aside={swatch(team === null ? null : team === 0 ? 1 : 0)}>
        {sides.defending.length ? <PeopleRows work={work} of={defending ?? sides.defending} note={note} /> : <p className="note">Nobody in view.</p>}
      </Section>
      {sides.others.length ? <Section title="In neither team"><PeopleRows work={work} of={sides.others} note={note} /></Section> : null}
    </>
  );
}

/** Whoever is picked: them in the footage, their name (yours to change), and what can be done with them. */
export function Who({ work, actions, children }: WorkProps & { readonly actions?: ReactNode; readonly children?: ReactNode }) {
  const key = work.current;
  const box = key === null ? null : boxOf(work, key);
  if (key === null || box === null) return null;
  const ball = key === BALL_KEY;
  const p = work.person;
  const across = Math.max(box.h * (ball ? 6 : 2.5), work.width * 0.06);
  return (
    <section className="section who">
      <CloseUp src={incidentFrameUrl(work.id)} width={work.width} height={work.height} around={[box.x + box.w / 2, box.y + box.h / 2, across]} label={`${work.nameOf(key)}, enlarged`} draw={(u) => <Layers work={work} u={u} id="close" boxes={false} />} />
      <header>
        {ball || p === null ? <><i className="ball" /><h2>Ball</h2></> : (
          <>
            <Badge text={badgeOf(p)} paint={work.paint(p)} />
            <NameField key={key} label="Name" value={work.nameOf(key)} plain={plainName(p)} onChange={(name) => work.rename(key, name)} />
          </>
        )}
        <IconButton icon="target" label="Zoom to them on the footage" tip={ball ? 'Zoom to it on the footage' : undefined} onClick={() => zoomTo(work, key)} />
        {actions}
      </header>
      {children}
    </section>
  );
}
export function zoomTo(work: Work, key: string): void {
  const box = boxOf(work, key);
  if (box === null) return;
  if (work.shown === '3d') work.setLayout({ show: 'both' });
  work.picture.current?.zoomTo(box);
}

export function FromAbove({ work }: WorkProps) {
  const d = work.dimensions;
  if (d === null) return null;
  const pitch = work.step.id === 'pitch';
  const { tool, pitch: p } = work;
  const naming = pitch ? p.drawn.find((x) => x.n === p.picked && x.kind === 'line') : undefined;
  return (
    <Section title="From above">
      <PitchMap
        length={d.length}
        width={d.width}
        side={work.side}
        markings={p.markings}
        seen={work.seen}
        found={pitch ? new Set(p.fit?.found.map((f) => f.id)) : undefined}
        lit={work.lit}
        onLight={work.setLit}
        onMarking={naming && tool === null ? (id) => p.name(naming.n, id) : undefined}
        people={pitch ? undefined : work.mapPeople}
        ball={pitch ? null : (work.selection?.ball?.pitch_m ?? null)}
        current={work.current}
        hover={work.hover}
        onPick={work.pick}
        onHover={work.setHover}
        lineX={work.step.id === 'offside' ? (work.line?.world_x_m ?? null) : null}
        lineColour={work.display.lineColour}
        focus={pitch ? 'pitch' : 'play'}
      />
    </Section>
  );
}
