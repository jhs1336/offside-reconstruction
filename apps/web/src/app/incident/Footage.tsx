/** The incident's frame with what each step draws on it, everyone's number, and the tools that work on it. */
import { useState, type ReactNode } from 'react';
import { BONES } from '../../pose/pose-api';
import { framePixel } from '../../scene/virtual-camera';

import { DevSlot } from '../dev/slots';
import { badgeOf, plainName } from '../people';
import type { P2 } from '../pitch';
import { distance } from '../format';
import { laidOut, paintOfDistance, tagBox, type Label } from './distances';
import { incidentFrameUrl } from '../../video/incidents-api';
import { IconButton, Segments } from '../ui/controls';
import { Picture, type FrameBox, type Grab, type ToScreen } from './Picture';
import { FlyButton } from './Flight';
import { PitchLines } from './PitchLines';
import { setPoint, usePoint } from './pointer';
import { useTools } from './correct';
import type { End } from './use-pitch';
import { usePitchKeys } from './use-pitch-keys';
import type { Tool, Work, WorkProps } from './work';

const HINT: Readonly<Record<Tool['id'], string>> = {
  line: 'Drag along a painted line, or click two places on it',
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

/** Whose distance is drawn: the one looked at first, then the others it could be about. */
const measuredIn = ({ display, attacker, others }: Work) => (display.plane && display.distance && attacker !== null ? [attacker, ...others] : []);

function OffsidePicture({ work, u, id }: WorkProps & { readonly u: number; readonly id: string }) {
  const { plane, silhouettes, display, line, width, height } = work;
  const camera = work.scene3d?.world.camera ?? null;
  if (plane === null || line === null || camera === null || !display.plane) return null;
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
      {[...measuredIn(work)].reverse().map((a) => {
        const main = a === work.attacker;
        const from = a.leading.point.world_m;
        const [p, q] = [framePixel(camera, from), framePixel(camera, [line.world_x_m, from[1], from[2]])];
        if (p === null || q === null) return null;
        const ends = { x1: p[0], y1: p[1], x2: q[0], y2: q[1] };
        return (
          <g key={a.key} stroke={colour} strokeLinecap="round">
            <line {...ends} stroke="#000" strokeOpacity={main ? 0.5 : 0.35} strokeWidth={(main ? 5 : 3) * u} />
            <line {...ends} strokeWidth={(main ? 2.5 : 1.25) * u} />
            <circle cx={p[0]} cy={p[1]} r={(main ? 3 : 2) * u} fill={colour} stroke="none" />
          </g>
        );
      })}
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

/** Where someone seems to be missing: all of them in Players, in Offside whoever the answer waits for. */
function Missing({ work, u }: WorkProps & { readonly u: number }) {
  const waited = new Set((work.attacker?.doubts ?? []).map((d) => d.key));
  return (
    <g fill="none">
      {(work.people.status?.missing ?? []).filter((m) => work.step.id === 'players' || waited.has(m.id)).map(({ id, box: b }) => {
        const rect = { x: b.x_min, y: b.y_min, width: b.x_max - b.x_min, height: b.y_max - b.y_min, rx: 3 * u };
        return (
          <g key={id} data-missing={id}>
            <rect {...rect} stroke="#000" strokeOpacity={0.45} strokeWidth={3.5 * u} />
            <rect {...rect} stroke="#ffcf70" strokeWidth={1.75 * u} strokeDasharray={`${5 * u} ${3.5 * u}`} />
          </g>
        );
      })}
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
      return boxes ? <><People work={work} u={u} /><Missing work={work} u={u} /></> : null;
    case 'teams':
      return boxes ? <People work={work} u={u} /> : null;
    case 'bodies':
      if (!work.hasBodies) return boxes ? <People work={work} u={u} /> : null;
      if (display.overlay === 'skeletons') return <Skeletons work={work} u={u} />;
      return display.overlay === 'bodies' && silhouettes ? <image href={silhouettes.bodies} width={width} height={height} opacity={0.62} /> : null;
    case 'offside':
      return <><OffsidePicture work={work} u={u} id={id} />{boxes ? <Missing work={work} u={u} /> : null}</>;
    default:
      return null;
  }
}

/** What is written beside the distances, and where: at the middle of each, kept inside the picture. `u`: the size of it (1: as on screen). */
export function distancesOn(work: Work, at: ToScreen, [w, h]: P2, u = 1) {
  const camera = work.scene3d?.world.camera ?? null;
  const { line, attacker } = work;
  if (camera === null || line === null || work.step.id !== 'offside') return [];
  const [left, right] = [Math.max(0, at(0, 0)[0]) / u, Math.min(w, at(work.width, 0)[0]) / u];
  const labels = measuredIn(work).flatMap((a): Label[] => {
    const [x, y, z] = a.leading.point.world_m;
    const p = framePixel(camera, [(x + line.world_x_m) / 2, y, z]);
    if (p === null) return [];
    const [sx, sy] = at(p[0], p[1]).map((v) => v / u);
    const main = a === attacker;
    // Whoever is outside the part of the picture on screen has nothing written at its edge.
    if (!main && (sx < left || sx > right || sy < 0 || sy > h / u)) return [];
    return [{ key: a.key, text: distance(a.margin_m), main, pointed: a.key === work.hover, x: Math.min(right - 34, Math.max(left + 34, sx)), y: Math.min(h / u - 40, Math.max(0, sy + 4)) }];
  });
  const tags = numbered(work).map((p) => {
    const b = boxOf(work, p.key)!;
    const [x, y] = at(b.x + b.w / 2, b.y);
    return tagBox(x / u, y / u - 8);
  });
  const written = laidOut(labels, tags);
  return labels.flatMap(({ key, text, main }) => {
    const box = written.get(key);
    return box ? [{ key, text, main, x: (box.x + box.width / 2) * u, top: box.y * u, bottom: (box.y + box.height) * u, paint: paintOfDistance(main, work.display.lineColour) }] : [];
  });
}
/** Who gets a number in this step: in the last one, only whoever the answer rests on, and on the bare footage only whoever is pointed at. */
export function numbered(work: Work) {
  const people = work.selection?.people ?? [];
  if (work.step.id === 'bodies' && work.hasBodies && work.display.overlay === 'none') return people.filter((p) => p.key === work.hover);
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

/** The Pitch step on the footage: what the pointer is on, and what a click or a drag there does. */
function usePitchHandles(work: Work) {
  const { pitch, tool, setTool, lit, setLit, linesHidden } = work;
  /** The end of something drawn that was last taken hold of: the arrow keys move it. */
  const [end, setEnd] = useState<End | null>(null);
  const [over, setOver] = useState<'hold' | 'take' | null>(null);
  usePitchKeys(work, end);
  /** What is hidden cannot be taken hold of or pointed at, only what is picked. */
  const endAt = (at: P2, reach: number) => {
    const e = pitch.endAt(at, reach);
    return linesHidden && e?.n !== pitch.picked ? null : e;
  };
  const targetAt = (at: P2, reach: number) => (linesHidden ? null : pitch.targetAt(at, reach));
  const pickEnd = (e: End) => {
    pitch.pick(e.n);
    setEnd(e);
  };
  const grab = (at: P2, reach: number): Grab | null => {
    const e = endAt(at, reach);
    const d = e === null ? undefined : pitch.drawn.find((x) => x.n === e.n);
    if (e !== null && d) {
      return {
        at: d[e.end],
        move: (to, first) => {
          if (first) pickEnd(e);
          pitch.move(e.n, e.end, () => to, first);
        },
      };
    }
    // A corner the fit has: dragged to where it really is, it is placed there.
    const t = tool === null ? targetAt(at, reach) : null;
    const corner = t?.kind === 'point' ? pitch.corners.find((c) => c.id === t.id) : undefined;
    if (!corner?.px) return null;
    let n = 0;
    return {
      at: corner.px,
      move: (to, first) => {
        if (first) {
          n = pitch.add('point', to, to, corner.id).n;
          setEnd({ n, end: 'from' });
        } else pitch.move(n, 'from', () => to, false);
      },
    };
  };
  const click = (at: P2, reach: number) => {
    const e = endAt(at, reach);
    if (e !== null) return pickEnd(e);
    const t = targetAt(at, reach);
    const n = linesHidden ? null : pitch.drawnAt(at, reach);
    setEnd(null);
    if (t?.kind === 'point') work.take(t);
    else if (n !== null) pitch.pick(n);
    else if (t !== null && pitch.traces.find((x) => x.id === t.id)?.straight) work.take(t);
    else pitch.pick(null);
  };
  const move = (at: P2 | null, reach: number) => {
    const e = at === null || tool?.id === 'line' ? null : endAt(at, reach);
    // With the corner tool and nothing chosen: the corner a click here would be taken for.
    const guess = tool?.id === 'corner' && tool.is === undefined;
    let t = at === null || e !== null || (tool !== null && !guess) ? null : guess ? pitch.targetAt(at, work.width * 0.08) : targetAt(at, reach);
    if (guess && t?.kind === 'line') t = null;
    const next = e !== null ? (pitch.drawn.find((d) => d.n === e.n)?.is ?? null) : (t?.id ?? null);
    if (next !== lit) setLit(next);
    setOver(e !== null || (t?.kind === 'point' && tool === null) ? 'hold' : t !== null && tool === null ? 'take' : null);
  };
  const placing = tool?.id === 'line' || tool?.id === 'corner' ? tool : null;
  let hint: ReactNode = null;
  if (placing?.is !== undefined) {
    const more = pitch.after(placing.id === 'line' ? 'line' : 'point', placing.is, true) !== null;
    hint = (
      <>
        <b>{pitch.nameOf(placing.is)}</b>{placing.id === 'line' ? 'drag along it, or click two places on it' : 'click where it is'}
        {more ? <span><kbd>N</kbd> next</span> : null}<kbd>Esc</kbd>
      </>
    );
  } else if (tool === null && lit !== null) {
    const off = pitch.fit?.off.get(lit)?.px ?? pitch.fit?.found.find((f) => f.id === lit)?.px ?? null;
    const drawn = pitch.isDrawn(lit);
    hint = <><b>{pitch.nameOf(lit)}</b>{off === null ? '' : `${off.toFixed(1)} px off`}{over === null ? null : <span>{over === 'take' ? (drawn ? 'click to pick it' : 'click to draw it') : 'drag it onto the paint'}</span>}</>;
  }
  return { grab, click, move, hint, over, toggle: (id: 'line' | 'corner') => setTool(tool?.id === id ? null : { id }) };
}

export function Footage({ work, small }: WorkProps & { readonly small: boolean }) {
  const { step, tool, setTool, map, display, show } = work;
  const onPitch = step.id === 'pitch';
  const handles = usePitchHandles(work);
  const act = useTools(work);
  const crowd = ['players', 'teams', 'bodies', 'offside'].includes(step.id) && work.selection !== null;
  let hint: ReactNode = onPitch ? handles.hint : null;
  if (tool !== null && hint === null) hint = <>{HINT[tool.id]}<kbd>Esc</kbd></>;
  return (
    <Picture
      ref={work.picture}
      src={incidentFrameUrl(work.id)}
      width={work.width}
      height={work.height}
      small={small}
      label="The frame"
      draw={(u) => (
        <>
          <Layers work={work} u={u} id="main" />
          {__DEV_TOOLS__ ? <DevSlot name="footage" work={work} u={u} /> : null}
        </>
      )}
      tool={tool === null ? null : tool.id === 'line' ? 'drag' : 'click'}
      toolKey={tool !== null && 'is' in tool ? tool.is : undefined}
      precise={onPitch}
      grab={onPitch ? handles.grab : undefined}
      over={onPitch ? handles.over : null}
      hint={hint}
      onLine={act.line}
      onClick={(at, reach) => {
        if (tool !== null) act.click(at);
        else if (onPitch) handles.click(at, reach);
        else if (crowd) {
          const hit = under(work, at);
          if (hit !== null) work.pick(hit);
        }
      }}
      onMove={(at, reach) => {
        if (onPitch) handles.move(at, reach);
        if (crowd && tool === null) {
          const hit = at === null ? null : under(work, at);
          if (hit !== work.hover) work.setHover(hit);
        }
        if (['pitch', 'players', 'teams'].includes(step.id)) setPoint(at === null || map === null ? null : map.toPitch(at[0], at[1]));
      }}
      bar={
        <>
          {step.id === 'pitch' ? <IconButton icon="line" label="Draw along a painted line" on={tool?.id === 'line'} onClick={() => handles.toggle('line')}>Draw a line</IconButton> : null}
          {step.id === 'pitch' ? <IconButton icon="mark" label="Mark where two painted lines meet" on={tool?.id === 'corner'} onClick={() => handles.toggle('corner')}>Corner</IconButton> : null}
          {step.id === 'pitch' ? <IconButton icon={work.linesHidden ? 'eye' : 'hide'} label={work.linesHidden ? 'Show the lines and points' : 'Hide the lines and points'} onClick={() => work.hideLines(!work.linesHidden)}>{work.linesHidden ? 'Show lines' : 'Hide lines'}</IconButton> : null}
          {step.id === 'players' && crowd ? <IconButton icon="plus" label="Add someone who was missed" on={tool?.id === 'add'} onClick={() => setTool(tool?.id === 'add' ? null : { id: 'add' })}>Add someone</IconButton> : null}
          {step.id === 'bodies' && work.hasBodies ? <Segments label="Drawn on the footage" options={[['bodies', 'Bodies'], ['skeletons', 'Skeletons'], ['none', 'None']]} value={display.overlay} onChange={(overlay) => show({ overlay })} /> : null}
          {/* With the 3D on screen, the button is there. */}
          {work.has3d && work.shown === 'footage' && !work.heldBack ? <FlyButton work={work}>Fly in</FlyButton> : null}
        </>
      }
      tags={(at, size) => {
        return (
          <>
            {crowd ? numbered(work).map((p) => {
              const b = boxOf(work, p.key)!;
              const [left, top] = at(b.x + b.w / 2, b.y);
              if (left < 0 || top < 8 || left > size[0] || top > size[1]) return null;
              const paint = work.paint(p);
              const name = p.key === work.hover && !small ? work.nameOf(p.key) : null;
              // "Player 4" says the number itself; a name the user gave stands beside it.
              const plain = name === plainName(p);
              return (
                <button key={p.key} type="button" className="tag" data-on={p.key === work.current || undefined} data-open={p.key === work.hover || undefined} aria-label={work.nameOf(p.key)} style={{ left, top: top - 8, background: paint.fill, color: paint.ink }} onClick={() => work.pick(p.key)}>
                  {plain ? name : badgeOf(p)}
                  {name !== null && !plain ? <span>{name}</span> : null}
                </button>
              );
            }) : null}
            {small ? null : distancesOn(work, at, size).map((d) => (
              <span key={d.key} className="distance" data-other={!d.main || undefined} style={{ left: d.x, top: d.top, background: d.paint.fill, color: d.paint.ink }}>{d.text}</span>
            ))}
            <Spot work={work} at={at} />
          </>
        );
      }}
    />
  );
}
