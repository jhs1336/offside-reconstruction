/** The frame of a call, with what the app draws on it: the pitch's lines, everyone's number, and the offside plane, which passes behind people. */
import { useId, useMemo, type ReactNode } from 'react';
import { distance } from '../../../src/app/format';
import { badgeOf, paintOf, type Teams } from '../../../src/app/people';
import { markingsOf } from '../../../src/app/pitch';
import { planeOf, useSilhouettes } from '../../../src/app/incident/silhouettes';
import { scenePitch } from '../../../src/scene/incident-scene';
import { framePixel } from '../../../src/scene/virtual-camera';
import { useBodies, type Call } from './calls';

const W = 1280;
const H = 720;
export type Crop = readonly [x: number, y: number, width: number, height: number];
export const WHOLE: Crop = [0, 0, W, H];

export function Frame({ call, crop = WHOLE, fit = 'slice', image = true, px = crop[2] / 900, lines = false, linesBy = [0, 0], plane = false, people = 'none', attacker = null, teams = null, colour = '#ffb224', lineColour = '#6ab0ff', onPick, className, label = 'The frame from the video', children }: {
  readonly call: Call;
  readonly crop?: Crop;
  readonly fit?: 'meet' | 'slice';
  /** Without it, only what is drawn over it. */
  readonly image?: boolean;
  /** How large that is drawn: the pixels of the frame that make one of it (default: as on a picture 900 wide). */
  readonly px?: number;
  readonly lines?: boolean;
  /** The lines, this far (pixels of the frame) from where they belong. */
  readonly linesBy?: readonly [number, number];
  readonly plane?: boolean;
  /** `plain`: found, but nobody's team is known yet. */
  readonly people?: 'none' | 'plain' | 'teams';
  /** Whose distance is drawn, with the plane. */
  readonly attacker?: string | null;
  readonly teams?: Teams | null;
  readonly colour?: string;
  readonly lineColour?: string;
  readonly onPick?: (key: string) => void;
  readonly className?: string;
  readonly label?: string;
  /** Drawn on top, in pixels of the frame. */
  readonly children?: ReactNode;
}) {
  const id = useId();
  const { scene, line } = call;
  const camera = scene.world.camera!;
  const bodies = useBodies(call.id, plane);
  const silhouettes = useSilhouettes(camera, plane ? (bodies?.placed ?? null) : null, line.world_x_m);
  const drawn = useMemo(() => planeOf(camera, line.world_x_m, scene.world.dimensions.width, call.attackers[0].leading.point.world_m[2]), [camera, line, scene, call]);
  const paint = useMemo(() => markingsOf(scenePitch(scene.world.dimensions)).map((m) => {
    const points = m.points.length > 2 ? m.points : Array.from({ length: 49 }, (_, i) => [0, 1].map((k) => m.points[0][k] + ((m.points[1][k] - m.points[0][k]) * i) / 48));
    return points.map(([x, z]) => framePixel(camera, [x, 0, z])).filter((p) => p !== null && Math.abs(p[0]) < 3 * W && Math.abs(p[1]) < 3 * H).map((p) => `${p![0].toFixed(1)},${p![1].toFixed(1)}`).join(' ');
  }), [camera, scene]);
  const a = plane ? call.attackers.find((m) => m.key === attacker) : undefined;
  const [from, to] = a ? [framePixel(camera, a.leading.point.world_m), framePixel(camera, [line.world_x_m, a.leading.point.world_m[1], a.leading.point.world_m[2]])] : [null, null];
  return (
    <svg className={className} viewBox={crop.join(' ')} preserveAspectRatio={`xMidYMid ${fit}`} role="img" aria-label={label} style={{ display: 'block', width: '100%', height: '100%' }}>
      {image ? <image href={call.frame} width={W} height={H} /> : null}
      {lines ? <g transform={`translate(${linesBy.join(' ')})`}>{paint.map((points, i) => <polyline key={i} points={points} pathLength={1} fill="none" stroke={lineColour} strokeWidth={2.4 * px} />)}</g> : null}
      {plane && drawn ? (
        <>
          <defs>
            <linearGradient id={`${id}f`} gradientUnits="userSpaceOnUse" {...drawn.fade}><stop offset="0" stopColor={colour} stopOpacity="0.62" /><stop offset="1" stopColor={colour} stopOpacity="0.16" /></linearGradient>
            <mask id={`${id}m`} maskUnits="userSpaceOnUse" x="0" y="0" width={W} height={H}><rect width={W} height={H} fill="#fff" />{silhouettes?.inFront ? <image href={silhouettes.inFront} width={W} height={H} /> : null}</mask>
          </defs>
          <g mask={`url(#${id}m)`}>
            <path d={drawn.fill} fill={`url(#${id}f)`} />
            <path d={drawn.ground} fill="none" stroke={colour} strokeWidth={3.2 * px} />
            <path d={drawn.top} fill="none" stroke={colour} strokeWidth={px} opacity={0.6} />
          </g>
        </>
      ) : null}
      {people !== 'none' ? scene.selection.people.map((p) => {
        const b = p.box;
        if (b === null) return null;
        const { fill, ink } = paintOf(p, people === 'teams' ? (teams ?? call.teams) : null);
        const x = (b.x_min + b.x_max) / 2;
        return (
          <g key={p.key} onClick={onPick ? () => onPick(p.key) : undefined} style={onPick ? { cursor: 'pointer' } : undefined}>
            <rect x={b.x_min - 3} y={b.y_min - 3} width={b.x_max - b.x_min + 6} height={b.y_max - b.y_min + 6} rx={3 * px} fill="transparent" stroke={fill} strokeOpacity={plane ? 0 : 0.9} strokeWidth={1.6 * px} />
            <rect x={x - 11 * px} y={b.y_min - 24 * px} width={22 * px} height={17 * px} rx={4 * px} fill={fill} stroke={p.key === attacker ? '#fff' : 'rgb(0 0 0 / 45%)'} strokeWidth={(p.key === attacker ? 1.8 : 1) * px} />
            <text x={x} y={b.y_min - 11.4 * px} textAnchor="middle" fontSize={11.5 * px} fontWeight={700} fill={ink}>{badgeOf(p)}</text>
          </g>
        );
      }) : null}
      {a && from && to ? (
        <>
          <line x1={from[0]} y1={from[1]} x2={to[0]} y2={to[1]} stroke={colour} strokeWidth={3 * px} />
          <circle cx={from[0]} cy={from[1]} r={3.6 * px} fill={colour} />
          <g transform={`translate(${(from[0] + to[0]) / 2} ${Math.max(from[1], to[1]) + 10 * px})`}>
            <rect x={-32 * px} width={64 * px} height={22 * px} rx={4 * px} fill={colour} />
            <text y={15.6 * px} textAnchor="middle" fontSize={13.5 * px} fontWeight={700} fill="#17130a">{distance(a.margin_m)}</text>
          </g>
        </>
      ) : null}
      {children}
    </svg>
  );
}
