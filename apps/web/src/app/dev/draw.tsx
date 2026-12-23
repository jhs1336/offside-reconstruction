/** Small drawings over a frame, in its pixels. `u` is one screen pixel in them, so that lines keep their width however far it is zoomed in. */
import type { ReactNode } from 'react';
import type { BoundingBox } from '../../detection/detection-api';
import type { GroundPosition } from '../../ground/ground-api';
import { BONES } from '../../pose/pose-api';
import { LEVEL, sideColour } from './colours';

export type Px = readonly [number, number];
export const path = (points: readonly Px[]) => points.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)} ${y.toFixed(1)}`).join('');

export const Label = ({ x, y, u, colour, children }: { readonly x: number; readonly y: number; readonly u: number; readonly colour: string; readonly children: ReactNode }) => (
  <text x={x} y={y} fontSize={11 * u} fontWeight={600} fill={colour} stroke="#000" strokeOpacity={0.7} strokeWidth={3 * u} paintOrder="stroke">{children}</text>
);

export function Box({ box: b, u, colour, dashed, thick, label }: {
  readonly box: BoundingBox;
  readonly u: number;
  readonly colour: string;
  readonly dashed?: boolean;
  readonly thick?: boolean;
  readonly label?: string;
}) {
  return (
    <>
      <rect x={b.x_min} y={b.y_min} width={b.x_max - b.x_min} height={b.y_max - b.y_min} fill="none" stroke={colour} strokeWidth={(thick ? 2.5 : 1.25) * u} strokeDasharray={dashed ? `${4 * u} ${3 * u}` : undefined} />
      {label ? <Label x={b.x_min} y={b.y_max + 11 * u} u={u} colour={colour}>{label}</Label> : null}
    </>
  );
}

/** Where someone meets the pitch, with each foot that was seen; a lifted one is hollow. */
export function Foothold({ position: p, u, label }: { readonly position: GroundPosition; readonly u: number; readonly label?: string }) {
  const colour = LEVEL[p.confidence];
  const [x, y] = p.image;
  const up = p.airborne && p.airborne_height_m !== null ? `${p.airborne_height_m.toFixed(2)} m up` : null;
  const text = [label, up].filter(Boolean).join(' ');
  return (
    <g fill="none" stroke={colour}>
      {p.feet.map((f) => <circle key={f.side} cx={f.image[0]} cy={f.image[1]} r={2.2 * u} fill={f.planted === false ? 'none' : colour} strokeWidth={u} />)}
      <circle cx={x} cy={y} r={6 * u} strokeWidth={1.75 * u} strokeDasharray={p.airborne ? `${2.5 * u} ${2.5 * u}` : undefined} />
      <path d={`M${x - 9 * u} ${y}h${18 * u}`} strokeWidth={u} />
      {text ? <Label x={x + 9 * u} y={y + 4 * u} u={u} colour={colour}>{text}</Label> : null}
    </g>
  );
}

/** A stick figure from named points; `faint` ones are dashed. */
export function Figure({ at, u, colour }: {
  readonly at: ReadonlyMap<string, { readonly at: Px; readonly faint: boolean }>;
  readonly u: number;
  /** One colour for all of it, instead of the left and right side's. */
  readonly colour?: string;
}) {
  return (
    <g strokeLinecap="round">
      {BONES.map(([a, b]) => {
        const [p, q] = [at.get(a), at.get(b)];
        if (!p || !q) return null;
        const faint = p.faint || q.faint;
        return <line key={a + b} x1={p.at[0]} y1={p.at[1]} x2={q.at[0]} y2={q.at[1]} stroke={colour ?? sideColour(['neck', 'pelvis', 'nose'].includes(a) ? b : a)} strokeWidth={1.75 * u} strokeOpacity={faint ? 0.5 : 1} strokeDasharray={faint ? `${3 * u} ${3 * u}` : undefined} />;
      })}
      {[...at].map(([name, p]) => <circle key={name} cx={p.at[0]} cy={p.at[1]} r={2.2 * u} fill={p.faint ? 'none' : (colour ?? sideColour(name))} stroke={colour ?? sideColour(name)} strokeWidth={0.75 * u} />)}
    </g>
  );
}

/** The whole frame as something to click, over everything else. */
export function Catcher({ width, height, onAt }: { readonly width: number; readonly height: number; readonly onAt: (at: Px) => void }) {
  return (
    <rect width={width} height={height} fill="transparent" style={{ cursor: 'crosshair' }}
      onPointerDown={(e) => {
        if (e.button !== 0) return;
        // The picture would take it for the start of a pan.
        e.stopPropagation();
        const m = e.currentTarget.getScreenCTM();
        if (m === null) return;
        const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
        onAt([Math.round(p.x * 10) / 10, Math.round(p.y * 10) / 10]);
      }} />
  );
}
