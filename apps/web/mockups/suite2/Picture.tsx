/** The footage: zoom and pan, what the step draws on it, and everyone's number. */
import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent } from 'react';
import {
  attackerByKey, attackers, ball, CHOSEN_FRAME, distance, frameUrl, lineX, people, personOf, scene, useBodies, type StepId,
} from '../_shared/data';
import { partOf, plainName } from '../_shared/flow/facts';
import type { Flow } from '../_shared/flow/use-flow';
import { framePath, groundAt, H, outlinesOf, pixelOf, plane, W, type Outlines } from './camera';
import { IconButton, Segments } from './controls';
import { foundMarkings } from './markings';
import { badgeOf, KITS, setPoint, usePoint, type KitColours, type Ui } from './use-ui';

const PATHS = foundMarkings.map((m) => ({ ...m, d: framePath(m.points) }));
const BONES: readonly (readonly [string, string])[] = [
  ['left_shoulder', 'right_shoulder'], ['left_shoulder', 'left_elbow'], ['left_elbow', 'left_wrist'],
  ['right_shoulder', 'right_elbow'], ['right_elbow', 'right_wrist'], ['left_shoulder', 'left_hip'],
  ['right_shoulder', 'right_hip'], ['left_hip', 'right_hip'], ['left_hip', 'left_knee'], ['left_knee', 'left_ankle'],
  ['right_hip', 'right_knee'], ['right_knee', 'right_ankle'],
];

let outlines: Promise<Outlines> | null = null;
/** Drawn once, when the bodies are first needed. */
export function useOutlines(wanted: boolean): Outlines | null {
  const bodies = useBodies();
  const [made, setMade] = useState<Outlines | null>(null);
  useEffect(() => {
    if (!wanted || bodies === null) return;
    let on = true;
    outlines ??= outlinesOf(bodies, KITS);
    void outlines.then((o) => on && setMade(o));
    return () => {
      on = false;
    };
  }, [wanted, bodies]);
  return made;
}

/** The frame and its drawing, in the frame's own pixels. `u`: one screen pixel in them. */
export function Layers({ flow, ui, kits, step, u, id, boxes = true }: {
  readonly flow: Flow;
  readonly ui: Ui;
  readonly kits: KitColours;
  readonly step: StepId;
  readonly u: number;
  /** Tells one drawing's gradient and mask from another's. */
  readonly id: string;
  readonly boxes?: boolean;
}) {
  const drawn = useOutlines(step === 'bodies' || step === 'offside');
  const on = flow.frame === CHOSEN_FRAME;
  const a = attackerByKey(flow.selected);
  const point = pixelOf(...a.point)!;
  const foot = pixelOf(lineX, a.point[1], a.point[2])!;
  const line = ui.display.lineColour;
  return (
    <>
      <image href={frameUrl(flow.frame)} width={W} height={H} />
      {on && step === 'pitch' ? (
        <g fill="none" strokeLinecap="round">
          {PATHS.map((m) => {
            const lit = ui.marking === m.id;
            return (
              <g key={m.id} onPointerEnter={() => ui.setMarking(m.id)} onPointerLeave={() => ui.setMarking(null)}>
                <path d={m.d} stroke="#000" strokeOpacity={0.4} strokeWidth={(lit ? 6 : 4) * u} />
                <path d={m.d} stroke={lit ? '#fff' : '#58a6ff'} strokeWidth={(lit ? 3 : 1.75) * u} />
                <path d={m.d} stroke="transparent" strokeWidth={14 * u} />
              </g>
            );
          })}
        </g>
      ) : null}
      {on && step === 'pitch' ? ui.lines.map((l) => (
        <line key={l.id} x1={l.from[0]} y1={l.from[1]} x2={l.to[0]} y2={l.to[1]} stroke="#7ee0a1" strokeWidth={2.5 * u} strokeLinecap="round" />
      )) : null}
      {on && step === 'bodies' && ui.display.bodies && drawn ? <image href={drawn.bodies} width={W} height={H} opacity={0.62} /> : null}
      {on && step === 'bodies' && !ui.display.bodies ? scene.reprojection!.people.map((p) => {
        const at = new Map(p.points.map((q) => [q.name, q.predicted_px]));
        return (
          <g key={p.key} stroke={KITS[personOf(p.key).kit]} strokeWidth={2.25 * u} strokeLinecap="round">
            {BONES.map(([b, c]) => {
              const [p0, p1] = [at.get(b), at.get(c)];
              return p0 && p1 ? <line key={b + c} x1={p0[0]} y1={p0[1]} x2={p1[0]} y2={p1[1]} /> : null;
            })}
          </g>
        );
      }) : null}
      {on && step === 'offside' && ui.display.plane ? (
        <>
          <linearGradient id={`${id}-fade`} gradientUnits="userSpaceOnUse" {...plane.fade}>
            <stop offset="0" stopColor={line} stopOpacity={0.42} />
            <stop offset="1" stopColor={line} stopOpacity={0.1} />
          </linearGradient>
          <mask id={`${id}-front`} maskUnits="userSpaceOnUse" x={0} y={0} width={W} height={H}>
            <rect width={W} height={H} fill="#fff" />
            {drawn ? <image href={drawn.inFront} width={W} height={H} /> : null}
          </mask>
          <g mask={`url(#${id}-front)`} fill="none">
            <path d={plane.fill} fill={`url(#${id}-fade)`} />
            <path d={plane.top} stroke={line} strokeOpacity={0.55} strokeWidth={u} />
            <path d={plane.ground} stroke={line} strokeWidth={2.5 * u} />
          </g>
          {ui.display.distance ? (
            <g stroke={line} strokeLinecap="round">
              <line x1={point[0]} y1={point[1]} x2={foot[0]} y2={foot[1]} stroke="#000" strokeOpacity={0.5} strokeWidth={5 * u} />
              <line x1={point[0]} y1={point[1]} x2={foot[0]} y2={foot[1]} strokeWidth={2.5 * u} />
              <circle cx={point[0]} cy={point[1]} r={3 * u} fill={line} stroke="none" />
            </g>
          ) : null}
        </>
      ) : null}
      {on && boxes && (step === 'players' || step === 'teams') ? (
        <>
          {people.map((p) => {
            const lit = p.key === ui.hover || p.key === ui.current;
            const { x, y, w, h } = p.box;
            return (
              <g key={p.key} fill="none">
                <rect x={x - 3} y={y - 3} width={w + 6} height={h + 6} rx={3 * u} stroke="#000" strokeOpacity={0.35} strokeWidth={(lit ? 4.500 : 3) * u} />
                <rect x={x - 3} y={y - 3} width={w + 6} height={h + 6} rx={3 * u} stroke={lit ? '#fff' : kits.fill(p.kit)} strokeOpacity={lit ? 1 : 0.85} strokeWidth={(lit ? 2 : 1.25) * u} />
              </g>
            );
          })}
          <circle cx={ball.image[0]} cy={ball.image[1]} r={12} fill="none" stroke="#fff" strokeWidth={1.500 * u} strokeDasharray={`${3 * u} ${2.500 * u}`} />
        </>
      ) : null}
      {step === 'moment' ? ui.marks.filter((m) => m.frame === flow.frame).map((m) => (
        <g key={m.id} fill="none" strokeWidth={1.500 * u}>
          <circle cx={m.from[0]} cy={m.from[1]} r={8 * u} stroke="#000" strokeOpacity={0.5} strokeWidth={4 * u} />
          <circle cx={m.from[0]} cy={m.from[1]} r={8 * u} stroke="#fff" />
        </g>
      )) : null}
    </>
  );
}

/** Where the map is being pointed at, on the footage. */
function Spot({ toScreen }: { readonly toScreen: (x: number, y: number) => readonly [number, number] }) {
  const at = usePoint();
  const px = at && pixelOf(at[0], 0, at[1]);
  if (!px) return null;
  const [left, top] = toScreen(px[0], px[1]);
  return <i className="s2-spot" style={{ left, top }} />;
}

const MOST = 8;
interface Look {
  readonly zoom: number;
  readonly x: number;
  readonly y: number;
}
const WHOLE: Look = { zoom: 1, x: W / 2, y: H / 2 };

export function Picture({ flow, ui, kits, small }: { readonly flow: Flow; readonly ui: Ui; readonly kits: KitColours; readonly small: boolean }) {
  const root = useRef<HTMLDivElement>(null);
  const [[w, h], setSize] = useState([0, 0]);
  const [look, setLook] = useState<Look>(WHOLE);
  const [draft, setDraft] = useState<readonly [number, number, number, number] | null>(null);
  const [panning, setPanning] = useState(false);
  const fit = Math.min(w / W, h / H) || 1;

  const clamped = useCallback((l: Look): Look => {
    const zoom = Math.min(MOST, Math.max(1, l.zoom));
    const [halfW, halfH] = [w / (2 * fit * zoom), h / (2 * fit * zoom)];
    const keep = (v: number, half: number, all: number) => (2 * half >= all ? all / 2 : Math.min(all - half, Math.max(half, v)));
    return { zoom, x: keep(l.x, halfW, W), y: keep(l.y, halfH, H) };
  }, [w, h, fit]);
  const { zoom, x: cx, y: cy } = clamped(look);
  const s = fit * zoom;
  const toScreen = (x: number, y: number) => [w / 2 + (x - cx) * s, h / 2 + (y - cy) * s] as const;
  const toFrame = (e: { readonly clientX: number; readonly clientY: number }) => {
    const r = root.current!.getBoundingClientRect();
    return [cx + (e.clientX - r.left - w / 2) / s, cy + (e.clientY - r.top - h / 2) / s] as const;
  };

  useEffect(() => {
    const watch = new ResizeObserver(([entry]) => setSize([entry.contentRect.width, entry.contentRect.height]));
    watch.observe(root.current!);
    return () => watch.disconnect();
  }, []);
  // The wheel zooms where the pointer is. React's own wheel listener could not stop the page scrolling.
  useEffect(() => {
    const el = root.current!;
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      const [dx, dy] = [e.clientX - r.left - w / 2, e.clientY - r.top - h / 2];
      setLook((before) => {
        const l = clamped(before);
        const next = Math.min(MOST, Math.max(1, l.zoom * Math.exp(-e.deltaY * 0.0016)));
        const by = 1 / (fit * l.zoom) - 1 / (fit * next);
        return clamped({ zoom: next, x: l.x + dx * by, y: l.y + dy * by });
      });
    };
    el.addEventListener('wheel', wheel, { passive: false });
    return () => el.removeEventListener('wheel', wheel);
  }, [w, h, fit, clamped]);
  useEffect(() => {
    if (ui.zoomTo === null) return;
    const b = personOf(ui.zoomTo.key).box;
    setLook({ zoom: Math.min(MOST, (h * 0.42) / (b.h * fit)), x: b.x + b.w / 2, y: b.y + b.h / 2 });
  }, [ui.zoomTo]); // eslint-disable-line react-hooks/exhaustive-deps

  const zoomBy = (by: number) => setLook((l) => clamped({ ...clamped(l), zoom: clamped(l).zoom * by }));
  const press = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || (e.target as Element).closest('button')) return;
    const el = e.currentTarget;
    const start = toFrame(e);
    const from = { x: e.clientX, y: e.clientY, look: clamped(look) };
    let moved = false;
    el.setPointerCapture(e.pointerId);
    const done = () => {
      el.onpointermove = el.onpointerup = el.onpointercancel = null;
      setDraft(null);
      setPanning(false);
    };
    el.onpointermove = (p) => {
      moved ||= Math.hypot(p.clientX - from.x, p.clientY - from.y) > 4;
      if (!moved) return;
      if (ui.tool === 'line') setDraft([...start, ...toFrame(p)]);
      else if (ui.tool === null) {
        setPanning(true);
        setLook(clamped({ ...from.look, x: from.look.x - (p.clientX - from.x) / s, y: from.look.y - (p.clientY - from.y) / s }));
      }
    };
    el.onpointercancel = done;
    el.onpointerup = (p) => {
      done();
      const end = toFrame(p);
      if (ui.tool === 'mark') ui.addMark(start);
      else if (ui.tool === 'line' && Math.hypot(end[0] - start[0], end[1] - start[1]) > 15) ui.addLine(start, end);
      else if (ui.tool === null && !moved) {
        const hit = under(start);
        if (hit) flow.setPerson(hit);
      }
    };
  };
  const step = flow.overlay;
  const crowd = step !== 'moment' && step !== 'pitch' && flow.frame === CHOSEN_FRAME;
  const pickable = (key: string) => step !== 'offside' || attackers.some((a) => a.key === key);
  /** The smallest box under a spot: people overlap, and the small one is the hard one to hit. */
  const under = ([x, y]: readonly [number, number]) => {
    if (!crowd) return null;
    const hits = people.filter(({ box: b }) => x > b.x - 4 && x < b.x + b.w + 4 && y > b.y - 4 && y < b.y + b.h + 4);
    return hits.sort((a, b) => a.box.w * a.box.h - b.box.w * b.box.h)[0]?.key ?? null;
  };
  const move = (e: PointerEvent<HTMLDivElement>) => {
    const at = toFrame(e);
    if (crowd) {
      const hit = under(at);
      if (hit !== ui.hover) ui.setHover(hit);
    }
    if (flow.at >= 1 && flow.at <= 3) setPoint(groundAt(...at));
  };
  const leave = () => {
    ui.setHover(null);
    setPoint(null);
  };
  const numbers = useMemo(() => people.filter((p) => step !== 'offside' || partOf(p.key) !== 'Defender'), [step]);
  const a = flow.attacker;
  const label = toScreen(...pixelOf((a.point[0] + lineX) / 2, a.point[1], a.point[2])!);
  // The middle of the distance can be outside the picture: its label stays at the edge.
  const [labelX, labelY] = [Math.min(Math.min(w, toScreen(W, 0)[0]) - 34, Math.max(Math.max(0, toScreen(0, 0)[0]) + 34, label[0])), Math.min(h - 30, Math.max(6, label[1] + 14))];
  const roomy = w > 460 && !small;
  const hint = ui.tool === 'line' ? 'Drag along a painted line' : ui.tool === 'mark' ? 'Click the ball or the passer’s foot' : null;
  const lit = PATHS.find((m) => m.id === ui.marking);

  return (
    <div
      ref={root}
      className="s2-picture"
      data-tool={ui.tool ?? undefined}
      data-panning={panning || undefined}
      data-zoomed={zoom > 1.01 || undefined}
      data-short={h < 420 || undefined}
      onPointerDown={press}
      onPointerMove={move}
      onPointerLeave={leave}
      onDoubleClick={(e) => { if (ui.tool === null && !(e.target as Element).closest('button')) setLook(WHOLE); }}
    >
      {w > 0 ? (
        <svg width={w} height={h} viewBox={`${cx - w / (2 * s)} ${cy - h / (2 * s)} ${w / s} ${h / s}`} role="img" aria-label={`Frame ${flow.frame} of the video`}>
          <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`}>
            <Layers flow={flow} ui={ui} kits={kits} step={step} u={1 / s} id="main" />
            {draft ? <line x1={draft[0]} y1={draft[1]} x2={draft[2]} y2={draft[3]} stroke="#7ee0a1" strokeWidth={2.5 / s} strokeLinecap="round" /> : null}
          </svg>
        </svg>
      ) : null}
      {crowd ? numbers.map((p) => {
        const [left, top] = toScreen(p.box.x + p.box.w / 2, p.box.y);
        const on = p.key === ui.current;
        const name = ui.nameOf(p.key);
        return (
          <button
            key={p.key}
            type="button"
            className="s2-tag"
            data-on={on || undefined}
            data-open={p.key === ui.hover || undefined}
            disabled={!pickable(p.key)}
            aria-label={`${name}, ${flow.at < 3 ? 'player' : partOf(p.key)}`}
            style={{ left, top: top - 8, background: kits.fill(p.kit), color: kits.ink(p.kit) }}
            onClick={() => flow.setPerson(p.key)}
          >
            {badgeOf(p.key)}
            {p.key === ui.hover && !small ? <span>{name !== plainName(p.key) ? name : flow.at < 3 ? 'Player' : partOf(p.key)}</span> : null}
          </button>
        );
      }) : null}
      {crowd && step === 'offside' && ui.display.distance && ui.display.plane && !small ? <span className="s2-distance" style={{ left: labelX, top: labelY }}>{distance(a.cm)}</span> : null}
      <Spot toScreen={toScreen} />
      {hint ? <p className="s2-hint">{hint}<kbd>Esc</kbd></p> : null}
      {!hint && step === 'pitch' && lit ? <p className="s2-hint">{lit.name}, {lit.px!.toFixed(1)} px off</p> : null}
      {roomy ? (
        <div className="s2-bar s2-picture__bar">
          {flow.step === 'moment' ? <IconButton icon="mark" label="Mark a spot" on={ui.tool === 'mark'} onClick={() => ui.setTool(ui.tool === 'mark' ? null : 'mark')}>Mark</IconButton> : null}
          {flow.step === 'pitch' ? <IconButton icon="line" label="Draw along a painted line" on={ui.tool === 'line'} onClick={() => ui.setTool(ui.tool === 'line' ? null : 'line')}>Draw a line</IconButton> : null}
          {step === 'bodies' ? <Segments label="Drawn on the footage" options={[['bodies', 'Bodies'], ['bones', 'Skeletons']]} value={ui.display.bodies ? 'bodies' : 'bones'} onChange={(v) => ui.show({ bodies: v === 'bodies' })} /> : null}
          <IconButton icon="minus" label="Zoom out" disabled={zoom <= 1.01} onClick={() => zoomBy(1 / 1.5)} />
          <button type="button" className="s2-zoom" data-tip="Show the whole frame" data-keys="0" onClick={() => setLook(WHOLE)}>{Math.round(zoom * 100)}%</button>
          <IconButton icon="plus" label="Zoom in" tip="Zoom in, or use the wheel" disabled={zoom >= MOST} onClick={() => zoomBy(1.5)} />
        </div>
      ) : null}
      <ResetKey onReset={() => setLook(WHOLE)} />
    </div>
  );
}
function ResetKey({ onReset }: { readonly onReset: () => void }) {
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === '0' && !(e.target as Element).closest?.('input, select')) onReset();
    };
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
  });
  return null;
}

/** Part of the frame, enlarged. */
export function CloseUp({ flow, ui, kits, around, ratio = 1.75, step, label }: {
  readonly flow: Flow;
  readonly ui: Ui;
  readonly kits: KitColours;
  /** Its middle and its width, in frame pixels. */
  readonly around: readonly [number, number, number];
  readonly ratio?: number;
  readonly step: StepId;
  readonly label: string;
}) {
  const [x, y, width] = around;
  const height = width / ratio;
  return (
    <svg className="s2-closeup" viewBox={`${Math.min(W - width, Math.max(0, x - width / 2))} ${Math.min(H - height, Math.max(0, y - height / 2))} ${width} ${height}`} style={{ aspectRatio: ratio }} role="img" aria-label={label}>
      <Layers flow={flow} ui={ui} kits={kits} step={step} u={width / 272} id="close" boxes={false} />
    </svg>
  );
}
