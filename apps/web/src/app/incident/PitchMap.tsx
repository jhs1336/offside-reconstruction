/** The play from above. Pointing at it shows the same spot on the footage, and the other way round. */
import { useId, useMemo, useRef, type ReactNode } from 'react';
import type { Paint } from '../people';
import type { Marking, P2 } from '../pitch';
import { setPoint, usePoint } from './pointer';

export interface MapPerson {
  readonly key: string;
  readonly name: string;
  readonly badge: string;
  readonly at: P2;
  readonly paint: Paint;
}

/** The camera's side at the bottom, as the footage has it: seen from the far side, the map is turned round. */
function turnFor(side: 1 | -1, length: number, width: number) {
  const at = ([x, z]: P2): P2 => (side > 0 ? [x, z] : [length - x, width - z]);
  return { at, back: at };
}
const GOAL = 3.66;

/** The box of the map round some points: at least `least` metres each way, and no further than the pitch and its edge. */
function boxRound(points: readonly P2[], least: number, length: number, width: number): [number, number, number, number] {
  const EDGE = 4;
  const span = (values: readonly number[], all: number): [number, number] => {
    const [lo, hi] = [Math.min(...values) - 5, Math.max(...values) + 5];
    const size = Math.min(all + 2 * EDGE, Math.max(least, hi - lo));
    const from = Math.min(all + EDGE - size, Math.max(-EDGE, (lo + hi) / 2 - size / 2));
    return [from, size];
  };
  const [x, w] = span(points.map((p) => p[0]), length);
  const [z, h] = span(points.map((p) => p[1]), width);
  return [x, z, w, h];
}

export function PitchMap({ length, width, side, markings, seen, found, lit, onLight, onMarking, people = [], ball = null, current, hover, onPick, onHover, lineX = null, lineColour, focus = 'play' }: {
  readonly length: number;
  readonly width: number;
  readonly side: 1 | -1;
  readonly markings: readonly Marking[];
  /** The part of the pitch the frame shows. */
  readonly seen: readonly P2[];
  /** Markings found in the frame, drawn in blue. */
  readonly found?: ReadonlySet<string>;
  readonly lit?: string | null;
  readonly onLight?: (id: string | null) => void;
  /** Given: markings can be chosen. */
  readonly onMarking?: (id: string) => void;
  readonly people?: readonly MapPerson[];
  readonly ball?: P2 | null;
  readonly current?: string | null;
  readonly hover?: string | null;
  readonly onPick?: (key: string) => void;
  readonly onHover?: (key: string | null) => void;
  readonly lineX?: number | null;
  readonly lineColour?: string;
  readonly focus?: 'play' | 'pitch';
}) {
  const svg = useRef<SVGSVGElement>(null);
  const id = useId();
  const { at, back } = useMemo(() => turnFor(side, length, width), [side, length, width]);
  const path = (points: readonly P2[]) => points.map((p, i) => `${i ? 'L' : 'M'}${at(p).map((v) => v.toFixed(2)).join(' ')}`).join('');
  const box = useMemo(() => {
    if (focus === 'pitch') {
      if (seen.length === 0) return [-4, -4, length + 8, width + 8];
      const xs = seen.map((p) => at(p)[0]);
      const across = Math.max(...xs) - Math.min(...xs);
      if (across > length * 0.6) return [-4, -4, length + 8, width + 8];
      const mid = (Math.max(...xs) + Math.min(...xs)) / 2;
      const w = Math.min(length + 8, Math.max(length / 2 + 8, across + 8));
      return [Math.min(length + 4 - w, Math.max(-4, mid - w / 2)), -4, w, width + 8];
    }
    const points = [...people.map((p) => at(p.at)), ...(ball ? [at(ball)] : [])];
    return boxRound(points.length ? points : [at([length / 2, width / 2])], 44, length, width);
  }, [focus, seen, people, ball, at, length, width]);
  const [vx, vy, vw, vh] = box;
  const size = Math.max(vw, vh) / 50;
  return (
    <>
      <svg
        ref={svg}
        className="map"
        viewBox={box.join(' ')}
        role="group"
        aria-label="The pitch from above"
        onPointerMove={(e) => {
          const r = svg.current!.getBoundingClientRect();
          setPoint(back([vx + ((e.clientX - r.left) / r.width) * vw, vy + ((e.clientY - r.top) / r.height) * vh]));
        }}
        onPointerLeave={() => setPoint(null)}
      >
        <clipPath id={id}><rect x={0} y={0} width={length} height={width} /></clipPath>
        <rect className="map__grass" x={0} y={0} width={length} height={width} />
        {seen.length ? <path className="map__seen" d={`${path(seen)}Z`} clipPath={`url(#${id})`}><title>What the camera sees</title></path> : null}
        <g fill="none">
          {[-1, 1].map((end) => {
            const x = end < 0 ? 0 : length;
            return <path key={end} className="map__line" d={`M${x} ${width / 2 - GOAL}h${end * 2}v${2 * GOAL}h${-end * 2}`} />;
          })}
          {markings.map((m) => {
            const d = path(m.points);
            const choosable = onMarking !== undefined && m.straight;
            return (
              <g key={m.id}>
                <path className="map__line" d={d} data-found={found?.has(m.id) || undefined} data-lit={lit === m.id || undefined} />
                {found?.has(m.id) || choosable ? (
                  <path d={d} stroke="transparent" strokeWidth={2.6} style={{ cursor: choosable ? 'pointer' : undefined }} onPointerEnter={() => onLight?.(m.id)} onPointerLeave={() => onLight?.(null)} onClick={choosable ? () => onMarking(m.id) : undefined}>
                    <title>{m.name}</title>
                  </path>
                ) : null}
              </g>
            );
          })}
        </g>
        {lineX !== null ? <path d={path([[lineX, 0], [lineX, width]])} stroke={lineColour} strokeWidth={0.5} /> : null}
        {[...people].sort((a, b) => Number(a.key === current) - Number(b.key === current)).map((p) => {
          const [x, z] = at(p.at);
          const on = p.key === current || p.key === hover;
          return (
            <g key={p.key} className="map__person" data-lit={on || undefined} onPointerEnter={() => onHover?.(p.key)} onPointerLeave={() => onHover?.(null)} onClick={() => onPick?.(p.key)}>
              <title>{p.name}</title>
              <circle cx={x} cy={z} r={size * (on ? 1.6 : 1.3)} fill={p.paint.fill} strokeWidth={size * (on ? 0.35 : 0.22)} />
              <text x={x} y={z} fill={p.paint.ink} fontSize={size * (on ? 1.8 : 1.5)}>{p.badge}</text>
            </g>
          );
        })}
        {ball ? <circle className="map__ball" cx={at(ball)[0]} cy={at(ball)[1]} r={size * 0.5} /> : null}
        <Spot at={at} r={size * 0.9} />
      </svg>
      <Reading length={length} side={side} seenFrom={people.length ? people[0].at[0] : (seen[0]?.[0] ?? 0)} />
    </>
  );
}
function Spot({ at, r }: { readonly at: (p: P2) => P2; readonly r: number }) {
  const point = usePoint();
  if (point === null) return null;
  const [x, z] = at(point);
  return <circle className="map__spot" cx={x} cy={z} r={r} strokeWidth={r * 0.38} />;
}
function Reading({ length, side, seenFrom }: {
  readonly length: number;
  readonly side: 1 | -1;
  /** Which goal line to measure from: the one nearer this place along the pitch. */
  readonly seenFrom: number;
}) {
  const point = usePoint();
  const left = seenFrom < length / 2;
  let text: ReactNode = 'Point at the footage or the map to find the same spot on both.';
  if (point !== null) {
    text = (
      <>
        <b>{(left ? point[0] : length - point[0]).toFixed(1)} m</b> from the {left ? 'left' : 'right'} goal line, <b>{point[1].toFixed(1)} m</b> from the {side > 0 ? 'far' : 'near'} touchline
      </>
    );
  }
  return <p className="reading">{text}</p>;
}
