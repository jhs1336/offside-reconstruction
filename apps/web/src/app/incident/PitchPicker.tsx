/**
 * The Pitch step's map: every corner and line that can be marked. One is
 * picked here (or on the footage) and then placed on the footage. What is
 * placed has the same number here, in the list and on the footage.
 */
import { useEffect, useMemo, useRef, useState } from 'react';
import { targetAt, type P2, type Target } from '../pitch';
import { IconButton, Section } from '../ui/controls';
import { Ground, MapSpot, Reading, turnFor } from './PitchMap';
import { setPoint } from './pointer';
import type { WorkProps } from './work';

const EDGE = 4;
const MOST = 8;
/** How near (screen px) counts as on something. */
const REACH = 10;

export function PitchPicker({ work }: WorkProps) {
  const { pitch, dimensions, side, seen, lit, setLit, tool, take } = work;
  const { length, width } = dimensions ?? { length: 105, width: 68 };
  const svg = useRef<SVGSVGElement>(null);
  const { at, back } = useMemo(() => turnFor(side, length, width), [side, length, width]);
  /** The half in the frame when that is all it shows, else the whole pitch. */
  const base = useMemo<readonly [number, number, number, number]>(() => {
    const whole = [-EDGE, -EDGE, length + 2 * EDGE, width + 2 * EDGE] as const;
    if (seen.length === 0) return whole;
    const xs = seen.map((p) => at(p)[0]);
    const across = Math.max(...xs) - Math.min(...xs);
    if (across > length * 0.6) return whole;
    const mid = (Math.max(...xs) + Math.min(...xs)) / 2;
    const w = Math.min(length + 2 * EDGE, Math.max(length / 2 + 2 * EDGE, across + 2 * EDGE));
    return [Math.min(length + EDGE - w, Math.max(-EDGE, mid - w / 2)), -EDGE, w, width + 2 * EDGE];
  }, [seen, at, length, width]);
  const [zoom, setZoom] = useState<{ readonly by: number; readonly x: number; readonly y: number }>({ by: 1, x: 0, y: 0 });
  const [w, h] = [base[2] / zoom.by, base[3] / zoom.by];
  const within = (v: number, from: number, size: number, part: number) => Math.min(from + size - part, Math.max(from, v));
  const [x, y] = [within(zoom.x, base[0], base[2], w), within(zoom.y, base[1], base[3], h)];
  const view = useRef({ x, y, w, h, base });
  useEffect(() => {
    view.current = { x, y, w, h, base };
  });
  // The wheel zooms where the pointer is. React's own wheel listener could not stop the side bar scrolling.
  useEffect(() => {
    const el = svg.current!;
    const wheel = (e: WheelEvent) => {
      const v = view.current;
      const by = v.base[2] / v.w;
      const next = Math.min(MOST, Math.max(1, by * Math.exp(-(e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY) * 0.002)));
      // All the way out, it scrolls the side bar as anywhere else.
      if (next === by) return;
      e.preventDefault();
      const r = el.getBoundingClientRect();
      const [kx, ky] = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
      setZoom({ by: next, x: v.x + kx * (v.w - v.base[2] / next), y: v.y + ky * (v.h - v.base[3] / next) });
    };
    el.addEventListener('wheel', wheel, { passive: false });
    return () => el.removeEventListener('wheel', wheel);
  }, []);

  const inHand = tool?.id === 'line' || tool?.id === 'corner' ? tool.is : undefined;
  const found = new Set(pitch.fit?.found.map((f) => f.id));
  const numbers = new Map(pitch.drawn.flatMap((d, i) => (d.is === null ? [] : [[d.is, i + 1] as const])));
  /** Something was drawn and nobody knows what it follows: a click here says so. */
  const naming = tool === null ? pitch.drawn.find((d) => d.n === pitch.picked && d.is === null) : undefined;
  const lines = [...pitch.markings.filter((m) => m.straight), ...pitch.extra];
  const spotOf = (e: { readonly clientX: number; readonly clientY: number }): readonly [P2, number] => {
    const r = svg.current!.getBoundingClientRect();
    return [back([x + ((e.clientX - r.left) / r.width) * w, y + ((e.clientY - r.top) / r.height) * h]), (REACH * w) / r.width];
  };
  const targetOf = (spot: P2, reach: number): Target | null =>
    targetAt(spot, reach, naming?.kind === 'line' ? [] : pitch.corners.map((c) => ({ id: c.id, at: c.map })), naming?.kind === 'point' ? [] : lines);
  const px = w / 272;
  const look = (id: string) => ({
    'data-found': found.has(id) || undefined,
    'data-placed': numbers.has(id) || undefined,
    'data-missed': pitch.fit?.missed.has(id) || undefined,
    'data-lit': lit === id || inHand === id || undefined,
  });
  const say = lit ?? inHand;
  const off = say === undefined ? null : (pitch.fit?.off.get(say)?.px ?? pitch.fit?.found.find((f) => f.id === say)?.px ?? null);
  return (
    <Section
      title="From above"
      aside={
        <>
          <IconButton icon="undo" label="Undo" keys="Ctrl Z" disabled={pitch.undo === null} onClick={() => pitch.undo?.()} />
          <IconButton icon="forward" label="Do it again" keys="Ctrl Y" disabled={pitch.redo === null} onClick={() => pitch.redo?.()} />
        </>
      }
    >
      <svg
        ref={svg}
        className="map map--pick"
        viewBox={`${x} ${y} ${w} ${h}`}
        style={{ aspectRatio: base[2] / base[3] }}
        role="group"
        aria-label="Corners and lines of the pitch"
        data-on={lit !== null || undefined}
        onPointerMove={(e) => {
          const [spot, reach] = spotOf(e);
          setPoint(spot);
          const next = targetOf(spot, reach)?.id ?? null;
          if (next !== lit) setLit(next);
        }}
        onPointerLeave={() => {
          setPoint(null);
          setLit(null);
        }}
        onClick={(e) => {
          const t = targetOf(...spotOf(e));
          if (t === null) return;
          if (naming) pitch.name(naming.n, t.id);
          else take(t);
        }}
      >
        <Ground length={length} width={width} at={at} seen={seen} markings={pitch.markings}>
          {(path) => (
            <>
              {pitch.extra.map((m) => <path key={m.id} className="map__line map__line--other" d={path(m.points)} {...look(m.id)} />)}
              {pitch.markings.map((m) => <path key={m.id} className="map__line" d={path(m.points)} {...look(m.id)} />)}
            </>
          )}
        </Ground>
        {pitch.corners.map((c) => {
          const [cx, cy] = at(c.map);
          const on = lit === c.id || inHand === c.id;
          return <circle key={c.id} className="map__corner" cx={cx} cy={cy} r={(on ? 5 : numbers.has(c.id) ? 4 : 2.4) * px} strokeWidth={(on ? 1.75 : 1) * px} data-away={(pitch.fit !== null && c.px === null) || undefined} {...look(c.id)} />;
        })}
        {[...numbers].map(([id, n]) => {
          const line = lines.find((m) => m.id === id);
          const c = pitch.corners.find((k) => k.id === id);
          const spot: P2 | null = line ? [(line.points[0][0] + line.points[1][0]) / 2, (line.points[0][1] + line.points[1][1]) / 2] : (c?.map ?? null);
          if (spot === null) return null;
          const [cx, cy] = at(spot);
          const edge = cx > x + w - 22 * px;
          return <text key={id} className="map__number" textAnchor={edge ? 'end' : 'start'} x={cx + (edge ? -7 : 7) * px} y={cy - 7 * px} fontSize={11 * px} strokeWidth={3 * px} data-missed={pitch.fit?.missed.has(id) || undefined}>{n}</text>;
        })}
        <MapSpot at={at} r={4 * px} />
      </svg>
      {say === undefined ? (
        <Reading length={length} side={side} seenFrom={seen[0]?.[0] ?? 0} idle={naming ? 'Click what you drew along, here.' : 'Click a corner or a line, then place it on the footage. The wheel zooms in.'} />
      ) : (
        <p className="reading">
          <b>{pitch.nameOf(say)}</b>
          {numbers.has(say) ? `, placed by you${off === null ? '' : `, ${off.toFixed(1)} px off`}` : off === null ? '' : `, ${off.toFixed(1)} px off`}
          <br />
          {pitch.corners.some((c) => c.id === say && c.up > 0) ? 'It steadies the camera, for heights, and does not move the lines. ' : ''}
          {inHand === say ? 'Now place it on the footage.' : naming ? 'Click: this is what you drew.' : numbers.has(say) ? 'Click to place it again.' : 'Click to place it.'}
        </p>
      )}
    </Section>
  );
}
