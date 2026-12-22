/** The incident's frame with what each step draws on it, everyone's number, and the tools that work on it. */
import type { ReactNode } from 'react';
import { BONES } from '../../pose/pose-api';
import { framePixel } from '../../scene/virtual-camera';

import { badgeOf } from '../people';
import { framePath, type P2 } from '../pitch';
import { distance } from '../format';
import { incidentFrameUrl } from '../../video/incidents-api';
import { IconButton, Segments } from '../ui/controls';
import { Picture, type FrameBox, type ToScreen } from './Picture';
import { setPoint, usePoint } from './pointer';
import { useTools } from './correct';
import type { Tool, Work, WorkProps } from './work';

const BLUE = '#58a6ff';
const GREEN = '#7ee0a1';
const HINT: Readonly<Record<Tool['id'], string>> = {
  line: 'Drag along a painted line',
  corner: 'Click where two painted lines meet',
  colour: 'Click right on a painted line',
  add: 'Click where the missed person’s feet meet the grass',
  place: 'Click where their feet meet the grass',
  ball: 'Click the middle of the ball',
  under: 'Click the grass straight under the ball',
  part: 'Click the point of it nearest the goal line',
  boundary: 'Click a spot the line goes through',
};

/** What is under a spot: the ball, else the smallest box (people overlap, and the small one is the hard one to hit). */
export function under(work: Work, [x, y]: P2): string | null {
  const s = work.selection;
  if (s === null) return null;
  const k = work.width / 1280;
  if (s.ball && Math.hypot(s.ball.image[0] - x, s.ball.image[1] - y) < 12 * k) return 'ball';
  const slack = 4 * k;
  const area = (b: { x_min: number; y_min: number; x_max: number; y_max: number }) => (b.x_max - b.x_min) * (b.y_max - b.y_min);
  const boxed = s.people
    .filter((p) => p.box !== null && x > p.box.x_min - slack && x < p.box.x_max + slack && y > p.box.y_min - slack && y < p.box.y_max + slack)
    .sort((a, b) => area(a.box!) - area(b.box!))[0];
  if (boxed) return boxed.key;
  return s.people.find((p) => p.box === null && Math.hypot(p.image[0] - x, p.image[1] - y) < 16 * k)?.key ?? null;
}
/** A person's place in the frame; those added by hand have only their feet. */
export function boxOf(work: Work, key: string): FrameBox | null {
  if (key === 'ball') {
    const at = work.selection?.ball?.image;
    const r = work.width * 0.016;
    return at ? { x: at[0] - r, y: at[1] - r, w: 2 * r, h: 2 * r } : null;
  }
  const p = work.byKey.get(key);
  if (!p) return null;
  if (p.box) return { x: p.box.x_min, y: p.box.y_min, w: p.box.x_max - p.box.x_min, h: p.box.y_max - p.box.y_min };
  const h = work.width * 0.06;
  return { x: p.image[0] - h * 0.2, y: p.image[1] - h, w: h * 0.4, h };
}

function PitchLines({ work, u }: WorkProps & { readonly u: number }) {
  const { pitch, map, lit, setLit } = work;
  const found = new Set(pitch.fit?.found.map((f) => f.id));
  return (
    <g fill="none" strokeLinecap="round">
      {map === null ? null : pitch.markings.map((m) => {
        const d = framePath(map, m.points);
        if (!d) return null;
        const on = lit === m.id;
        return (
          <g key={m.id} opacity={found.size > 0 && !found.has(m.id) && !on ? 0.4 : 1} onPointerEnter={() => setLit(m.id)} onPointerLeave={() => setLit(null)}>
            <path d={d} stroke="#000" strokeOpacity={0.4} strokeWidth={(on ? 6 : 4) * u} />
            <path d={d} stroke={on ? '#fff' : BLUE} strokeWidth={(on ? 3 : 1.75) * u} />
            <path d={d} stroke="transparent" strokeWidth={14 * u} />
          </g>
        );
      })}
      {pitch.drawn.map((d) => {
        const colour = d.is === null ? '#ffcf70' : GREEN;
        const thick = (d.n === pitch.picked ? 3.5 : 2.25) * u;
        return d.kind === 'line' ? (
          <g key={d.n}>
            <line x1={d.from[0]} y1={d.from[1]} x2={d.to[0]} y2={d.to[1]} stroke="#000" strokeOpacity={0.45} strokeWidth={thick + 2.5 * u} />
            <line x1={d.from[0]} y1={d.from[1]} x2={d.to[0]} y2={d.to[1]} stroke={colour} strokeWidth={thick} />
          </g>
        ) : (
          <g key={d.n}>
            <circle cx={d.from[0]} cy={d.from[1]} r={6 * u} stroke="#000" strokeOpacity={0.45} strokeWidth={thick + 2.5 * u} />
            <circle cx={d.from[0]} cy={d.from[1]} r={6 * u} stroke={colour} strokeWidth={thick} />
          </g>
        );
      })}
    </g>
  );
}

function Skeletons({ work, u, only }: WorkProps & { readonly u: number; readonly only?: string }) {
  return (
    <>
      {(work.scene3d?.reprojection?.people ?? []).filter((p) => p.source === 'body' && (only === undefined || p.key === only)).map((p) => {
        const at = new Map(p.points.map((q) => [q.name, q.predicted_px]));
        const who = work.byKey.get(p.key);
        return (
          <g key={p.key} stroke={who ? work.paint(who).fill : '#fff'} strokeWidth={2.25 * u} strokeLinecap="round">
            {BONES.map(([b, c]) => {
              const [p0, p1] = [at.get(b), at.get(c)];
              return p0 && p1 ? <line key={b + c} x1={p0[0]} y1={p0[1]} x2={p1[0]} y2={p1[1]} /> : null;
            })}
          </g>
        );
      })}
    </>
  );
}

function OffsidePicture({ work, u, id }: WorkProps & { readonly u: number; readonly id: string }) {
  const { plane, silhouettes, display, attacker, line, width, height } = work;
  const camera = work.scene3d?.world.camera ?? null;
  if (plane === null || line === null || camera === null || !display.plane) return null;
  const from = attacker?.leading.point.world_m ?? null;
  const ends = from === null ? null : [framePixel(camera, from), framePixel(camera, [line.world_x_m, from[1], from[2]])];
  const colour = display.lineColour;
  return (
    <>
      <linearGradient id={`${id}-fade`} gradientUnits="userSpaceOnUse" {...plane.fade}>
        <stop offset="0" stopColor={colour} stopOpacity={0.42} />
        <stop offset="1" stopColor={colour} stopOpacity={0.1} />
      </linearGradient>
      <mask id={`${id}-front`} maskUnits="userSpaceOnUse" x={0} y={0} width={width} height={height}>
        <rect width={width} height={height} fill="#fff" />
        {silhouettes?.inFront ? <image href={silhouettes.inFront} width={width} height={height} /> : null}
      </mask>
      <g mask={`url(#${id}-front)`} fill="none">
        <path d={plane.fill} fill={`url(#${id}-fade)`} />
        <path d={plane.top} stroke={colour} strokeOpacity={0.55} strokeWidth={u} />
        <path d={plane.ground} stroke={colour} strokeWidth={2.5 * u} />
      </g>
      {display.distance && ends?.[0] && ends[1] ? (
        <g stroke={colour} strokeLinecap="round">
          <line x1={ends[0][0]} y1={ends[0][1]} x2={ends[1][0]} y2={ends[1][1]} stroke="#000" strokeOpacity={0.5} strokeWidth={5 * u} />
          <line x1={ends[0][0]} y1={ends[0][1]} x2={ends[1][0]} y2={ends[1][1]} strokeWidth={2.5 * u} />
          <circle cx={ends[0][0]} cy={ends[0][1]} r={3 * u} fill={colour} stroke="none" />
        </g>
      ) : null}
    </>
  );
}

function People({ work, u }: WorkProps & { readonly u: number }) {
  const s = work.selection;
  if (s === null) return null;
  const pad = 3 * (work.width / 1280);
  return (
    <g fill="none">
      {s.people.map((p) => {
        const on = p.key === work.hover || p.key === work.current;
        const colour = on ? '#fff' : work.paint(p).fill;
        if (p.box === null) return <circle key={p.key} cx={p.image[0]} cy={p.image[1]} r={7 * u} stroke={colour} strokeWidth={(on ? 2.25 : 1.75) * u} />;
        const b = boxOf(work, p.key)!;
        const rect = { x: b.x - pad, y: b.y - pad, width: b.w + 2 * pad, height: b.h + 2 * pad, rx: 3 * u };
        return (
          <g key={p.key}>
            <rect {...rect} stroke="#000" strokeOpacity={0.35} strokeWidth={(on ? 4.5 : 3) * u} />
            <rect {...rect} stroke={colour} strokeOpacity={on ? 1 : 0.85} strokeWidth={(on ? 2 : 1.25) * u} />
            {on ? <circle cx={p.image[0]} cy={p.image[1]} r={2.5 * u} fill="#fff" stroke="#000" strokeOpacity={0.5} strokeWidth={u} /> : null}
          </g>
        );
      })}
      {s.ball ? <circle cx={s.ball.image[0]} cy={s.ball.image[1]} r={12 * (work.width / 1280)} stroke="#fff" strokeWidth={(work.current === 'ball' ? 2.5 : 1.5) * u} strokeDasharray={work.current === 'ball' ? undefined : `${3 * u} ${2.5 * u}`} /> : null}
    </g>
  );
}

/** What the open step draws on the frame. `u`: one screen pixel in frame pixels. */
export function Layers({ work, u, id, boxes = true }: WorkProps & { readonly u: number; readonly id: string; readonly boxes?: boolean }) {
  const { step, silhouettes, width, height, display } = work;
  switch (step.id) {
    case 'pitch':
      return <PitchLines work={work} u={u} />;
    case 'players':
    case 'teams':
      return boxes ? <People work={work} u={u} /> : null;
    case 'bodies':
      if (!work.hasBodies) return boxes ? <People work={work} u={u} /> : null;
      return display.bodies ? (silhouettes ? <image href={silhouettes.bodies} width={width} height={height} opacity={0.62} /> : null) : <Skeletons work={work} u={u} />;
    case 'offside':
      return <OffsidePicture work={work} u={u} id={id} />;
    default:
      return null;
  }
}

/** Where the distance is written: at the middle of it, kept inside the picture. */
export function distanceAt(work: Work, at: ToScreen, [w, h]: P2): P2 | null {
  const camera = work.scene3d?.world.camera ?? null;
  const from = work.attacker?.leading.point.world_m;
  if (camera === null || !from || work.line === null) return null;
  const p = framePixel(camera, [(from[0] + work.line.world_x_m) / 2, from[1], from[2]]);
  if (p === null) return null;
  const [x, y] = at(p[0], p[1]);
  const [left, right] = [Math.max(0, at(0, 0)[0]), Math.min(w, at(work.width, 0)[0])];
  return [Math.min(right - 34, Math.max(left + 34, x)), Math.min(h - 30, Math.max(6, y + 14))];
}
/** Who gets a number in this step: in the last one, only whoever the answer rests on. */
export function numbered(work: Work) {
  const people = work.selection?.people ?? [];
  if (work.step.id !== 'offside') return people;
  return people.filter((p) => work.margins.has(p.key) || p.key === work.line?.key || p.key === work.inputs?.second_last?.key || p.class_name === 'goalkeeper' || p.key === work.current || work.selection?.members.find((m) => m.key === p.key)?.role === 'passer');
}

/** Where the map is being pointed at, on the footage. */
function Spot({ work, at }: WorkProps & { readonly at: ToScreen }) {
  const point = usePoint();
  const px = point === null ? null : (work.map?.toFrame(point[0], point[1]) ?? null);
  if (px === null) return null;
  const [left, top] = at(px[0], px[1]);
  return <i className="spot" style={{ left, top }} />;
}

export function Footage({ work, small }: WorkProps & { readonly small: boolean }) {
  const { step, tool, setTool, pitch, lit, map, display, show } = work;
  const act = useTools(work);
  const crowd = ['players', 'teams', 'bodies', 'offside'].includes(step.id) && work.selection !== null;
  const toggle = (id: 'line' | 'corner' | 'add') => setTool(tool?.id === id ? null : { id });
  const found = pitch.fit?.found.find((f) => f.id === lit);
  let hint: ReactNode = null;
  if (tool !== null) hint = <>{HINT[tool.id]}<kbd>Esc</kbd></>;
  else if (step.id === 'pitch' && lit !== null) {
    const m = pitch.markings.find((x) => x.id === lit);
    hint = m ? `${m.name}${found?.px != null ? `, ${found.px.toFixed(1)} px off` : ''}` : null;
  }
  return (
    <Picture
      ref={work.picture}
      src={incidentFrameUrl(work.id)}
      width={work.width}
      height={work.height}
      small={small}
      label="The frame"
      draw={(u) => <Layers work={work} u={u} id="main" />}
      tool={tool === null ? null : tool.id === 'line' ? 'drag' : 'click'}
      hint={hint}
      onLine={act.line}
      onClick={(at) => {
        if (tool !== null) act.click(at);
        else if (crowd) {
          const hit = under(work, at);
          if (hit !== null) work.pick(hit);
        }
      }}
      onMove={(at) => {
        if (crowd && tool === null) {
          const hit = at === null ? null : under(work, at);
          if (hit !== work.hover) work.setHover(hit);
        }
        if (['pitch', 'players', 'teams'].includes(step.id)) setPoint(at === null || map === null ? null : map.toPitch(at[0], at[1]));
      }}
      bar={
        <>
          {step.id === 'pitch' ? <IconButton icon="line" label="Draw along a painted line" on={tool?.id === 'line'} onClick={() => toggle('line')}>Draw a line</IconButton> : null}
          {step.id === 'pitch' ? <IconButton icon="mark" label="Mark where two painted lines meet" on={tool?.id === 'corner'} onClick={() => toggle('corner')}>Corner</IconButton> : null}
          {step.id === 'players' && crowd ? <IconButton icon="plus" label="Add someone who was missed" on={tool?.id === 'add'} onClick={() => toggle('add')}>Add someone</IconButton> : null}
          {step.id === 'bodies' && work.hasBodies ? <Segments label="Drawn on the footage" options={[['bodies', 'Bodies'], ['bones', 'Skeletons']]} value={display.bodies ? 'bodies' : 'bones'} onChange={(v) => show({ bodies: v === 'bodies' })} /> : null}
        </>
      }
      tags={(at, size) => {
        const label = step.id === 'offside' && display.plane && display.distance && !small ? distanceAt(work, at, size) : null;
        return (
          <>
            {crowd ? numbered(work).map((p) => {
              const b = boxOf(work, p.key)!;
              const [left, top] = at(b.x + b.w / 2, b.y);
              if (left < 0 || top < 8 || left > size[0] || top > size[1]) return null;
              const paint = work.paint(p);
              return (
                <button key={p.key} type="button" className="tag" data-on={p.key === work.current || undefined} data-open={p.key === work.hover || undefined} aria-label={work.nameOf(p.key)} style={{ left, top: top - 8, background: paint.fill, color: paint.ink }} onClick={() => work.pick(p.key)}>
                  {badgeOf(p)}
                  {p.key === work.hover && !small ? <span>{work.nameOf(p.key)}</span> : null}
                </button>
              );
            }) : null}
            {label && work.attacker ? <span className="distance" style={{ left: label[0], top: label[1], background: display.lineColour }}>{distance(work.attacker.margin_m)}</span> : null}
            <Spot work={work} at={at} />
          </>
        );
      }}
    />
  );
}
