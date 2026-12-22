/**
 * The play seen exactly from the side, to scale: every body's outline, the
 * goal line at 0, and the margin as a dimension with its tolerance.
 */
import { useEffect, useRef, useState } from 'react';
import type { BodyGeometry } from '../../src/bodies/glb';
import { attackers, ball, ballGap, distance, lineX, people, useBodies, type Attacker } from '../_shared/data';

const FROM = -2.6;
const TO = 21.4;
const SKY = 2.75;
/** Room under the ground for the dimensions, in metres of the drawing. */
const BELOW = 1.3;

/** One body's side outline in a colour: its triangles that face the viewer, filled as one shape. */
function silhouette(g: BodyGeometry, colour: string, width: number, height: number, scale: number) {
  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  const ctx = c.getContext('2d')!;
  const { positions: p, indices } = g;
  const px = (i: number) => (p[3 * i] - FROM) * scale;
  const py = (i: number) => (SKY - p[3 * i + 1]) * scale;
  ctx.beginPath();
  for (let t = 0; t < indices.length; t += 3) {
    const [a, b, d] = [indices[t], indices[t + 1], indices[t + 2]];
    const [ax, ay, bx, by, dx, dy] = [px(a), py(a), px(b), py(b), px(d), py(d)];
    if ((bx - ax) * (dy - ay) - (dx - ax) * (by - ay) >= 0) continue;
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.lineTo(dx, dy);
  }
  ctx.fillStyle = colour;
  ctx.fill();
  return c;
}

const FILL = { blue: '#9db9e6', gold: '#ecc877', keeper: '#c3cdd4' } as const;
const INK = '#16324a';

function Figures({ width, selected }: { readonly width: number; readonly selected: string }) {
  const bodies = useBodies();
  const canvas = useRef<HTMLCanvasElement>(null);
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const scale = (width * dpr) / (TO - FROM);
  const w = Math.round(width * dpr);
  const h = Math.round((SKY + 0.1) * scale);
  useEffect(() => {
    const ctx = canvas.current?.getContext('2d');
    if (!ctx || !bodies || w === 0) return;
    ctx.clearRect(0, 0, w, h);
    // Furthest from the viewer first; the one measured last, so nobody hides them.
    const order = [...people].sort((a, b) => Number(a.key === selected) - Number(b.key === selected) || a.z - b.z);
    for (const p of order) {
      const g = bodies.get(p.key);
      if (!g) continue;
      const key = p.key === selected || p.key === 'det_006' || p.kit === 'keeper';
      ctx.globalAlpha = key ? 1 : 0.4;
      const outline = silhouette(g, INK, w, h, scale);
      const r = (key ? 1.1 : 0.7) * dpr;
      for (let i = 0; i < 8; i += 1) ctx.drawImage(outline, r * Math.cos((i * Math.PI) / 4), r * Math.sin((i * Math.PI) / 4));
      ctx.globalAlpha = 1;
      ctx.drawImage(silhouette(g, key ? FILL[p.kit] : '#eef3f6', w, h, scale), 0, 0);
    }
  }, [bodies, w, h, scale, dpr, selected]);
  return <canvas ref={canvas} width={w} height={h} style={{ position: 'absolute', inset: 0, width: '100%' }} />;
}

/** A dimension between two places on the pitch, with ticks and its value. */
function Dimension({ a, b, y, text, u, main }: { readonly a: number; readonly b: number; readonly y: number; readonly text: string; readonly u: number; readonly main?: boolean }) {
  const [x0, x1] = [Math.min(a, b), Math.max(a, b)];
  const inside = (x1 - x0) / u > text.length * (main ? 11 : 8) + 14;
  return (
    <g className={main ? 'sv-dim sv-dim--main' : 'sv-dim'}>
      <line x1={x0} x2={x1} y1={y} y2={y} strokeWidth={(main ? 2 : 1) * u} />
      {[x0, x1].map((x) => <line key={x} x1={x - 4 * u} x2={x + 4 * u} y1={y + 4 * u} y2={y - 4 * u} strokeWidth={2 * u} />)}
      <text x={inside ? (x0 + x1) / 2 : x1 + 10 * u} y={inside ? y - 6 * u : y + 5 * u} textAnchor={inside ? 'middle' : 'start'} fontSize={(main ? 20 : 14) * u}>
        {text}
      </text>
    </g>
  );
}

export function Elevation({ a, onSelect }: { readonly a: Attacker; readonly onSelect: (key: string) => void }) {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const watch = new ResizeObserver(([e]) => setWidth(e.contentRect.width));
    watch.observe(box.current!);
    return () => watch.disconnect();
  }, []);
  /** One screen pixel, in metres of the drawing. */
  const u = width ? (TO - FROM) / width : 0.02;
  const x = a.point[0];
  const range = a.rangeCm / 100;
  const y = (m: number) => SKY - m;
  return (
    <div ref={box} className="sv-elevation" style={{ aspectRatio: `${TO - FROM} / ${SKY + BELOW}` }}>
      <svg viewBox={`${FROM} 0 ${TO - FROM} ${SKY + BELOW}`} role="img" aria-label={`Side elevation: ${a.name} is ${distance(a.cm)} from the line`}>
        <defs>
          <pattern id="sv-hatch" width={7 * u} height={7 * u} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" x2="0" y1="0" y2={7 * u} stroke="#d1341f" strokeWidth={2 * u} />
          </pattern>
        </defs>
        <rect x={x - range} width={2 * range} y={y(0)} height={0.24} fill="url(#sv-hatch)" />
        <line x1={FROM} x2={TO} y1={y(0)} y2={y(0)} stroke={INK} strokeWidth={2 * u} />
        {/* The goal, from the side. */}
        <path d={`M0 ${y(0)}V${y(2.44)}H-2V${y(0)}`} fill="none" stroke={INK} strokeWidth={1 * u} />
        <line x1={0} x2={0} y1={y(0)} y2={y(2.44)} stroke={INK} strokeWidth={5 * u} />
      </svg>
      <Figures width={width} selected={a.key} />
      <svg viewBox={`${FROM} 0 ${TO - FROM} ${SKY + BELOW}`} aria-hidden="true">
        <circle cx={ball.x} cy={y(0.11)} r={0.11} fill="#fff" stroke={INK} strokeWidth={1.4 * u} />
        <line x1={lineX} x2={lineX} y1={0.05} y2={y(-1.1)} stroke="#d1341f" strokeWidth={2.5 * u} />
        <line x1={x} x2={x} y1={y(a.point[1])} y2={y(-0.66)} stroke="#d1341f" strokeWidth={1 * u} />
        <line x1={0} x2={0} y1={y(0)} y2={y(-1.1)} stroke={INK} strokeWidth={1 * u} />
        <line x1={lineX + ballGap} x2={lineX + ballGap} y1={y(0)} y2={y(-1.1)} stroke={INK} strokeWidth={1 * u} />
        <Dimension main a={x} b={lineX} y={y(-0.58)} text={distance(a.cm)} u={u} />
        <Dimension a={0} b={lineX} y={y(-1.04)} text={`${lineX.toFixed(2)} m to the line`} u={u} />
        <Dimension a={lineX} b={lineX + ballGap} y={y(-1.04)} text={`${ballGap.toFixed(2)} m to the ball`} u={u} />
        {attackers.map((p) => (
          <g key={p.key} className="sv-tag" data-selected={p.key === a.key || undefined} onClick={() => onSelect(p.key)}>
            <rect x={p.point[0] - 0.55} width={1.7} y={0.1} height={SKY - 0.1} fill="transparent" />
            <text x={p.point[0] + (p.key === 'det_010' ? -0.12 : 0.45)} y={y(1.86)} textAnchor={p.key === 'det_010' ? 'end' : 'middle'} fontSize={15 * u}>{p.name}</text>
          </g>
        ))}
        <text x={lineX + 0.14} y={y(2.42)} fontSize={15 * u} fill="#b22513">Offside line, set by Defender 1</text>
        <text x={1.95} y={y(2.0)} fontSize={15 * u} textAnchor="middle" fill={INK}>Goalkeeper</text>
      </svg>
    </div>
  );
}
