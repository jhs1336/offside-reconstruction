/** The attacking end from above. Pointing at it shows the same spot on the footage, and the other way round. */
import { useRef } from 'react';
import { ball, lineX, people, pitch, scene } from '../_shared/data';
import { found } from '../_shared/flow/facts';
import type { Flow } from '../_shared/flow/use-flow';
import { markings } from './markings';
import { badgeOf, setPoint, usePoint, type KitColours, type Ui } from './use-ui';

const SEEN = scene.world.camera!.frustum!.footprint_m.map((p) => p.join(' ')).join('L');
const PATHS = markings.map((m) => ({ ...m, d: `M${m.points.map((p) => p.join(' ')).join('L')}` }));

function Reading() {
  const at = usePoint();
  return (
    <p className="s2-reading">
      {at ? <><b>{at[0].toFixed(1)} m</b> from the goal line, <b>{at[1].toFixed(1)} m</b> from the far touchline</> : 'Point at the footage or the map to find the same spot on both.'}
    </p>
  );
}
function Spot() {
  const at = usePoint();
  return at ? <circle className="s2-map__spot" cx={at[0]} cy={at[1]} r={0.9} /> : null;
}

export function PitchMap({ flow, ui, kits }: { readonly flow: Flow; readonly ui: Ui; readonly kits: KitColours }) {
  const svg = useRef<SVGSVGElement>(null);
  const crowd = flow.at >= 2;
  const lines = flow.step === 'pitch';
  const box = lines ? [-4, -3, 62, 76.04] : [-4, 12, 50, 50];
  return (
    <>
      <svg
        ref={svg}
        className="s2-map"
        viewBox={box.join(' ')}
        role="group"
        aria-label="The pitch from above"
        onPointerMove={(e) => {
          const r = svg.current!.getBoundingClientRect();
          setPoint([box[0] + ((e.clientX - r.left) / r.width) * box[2], box[1] + ((e.clientY - r.top) / r.height) * box[3]]);
        }}
        onPointerLeave={() => setPoint(null)}
      >
        <clipPath id="s2-grass"><rect x={0} y={0} width={pitch.length} height={pitch.width} /></clipPath>
        <rect className="s2-map__grass" x={0} y={0} width={pitch.length} height={pitch.width} />
        <path className="s2-map__seen" d={`M${SEEN}Z`} clipPath="url(#s2-grass)"><title>What the camera sees</title></path>
        <g fill="none">
          <path className="s2-map__line" d={`M0 ${pitch.width / 2 - 3.66}H-2V${pitch.width / 2 + 3.66}H0`} />
          {PATHS.map((m) => (
            <g key={m.id}>
              <path className="s2-map__line" d={m.d} data-found={(lines && m.px !== null) || undefined} data-lit={ui.marking === m.id || undefined} />
              {lines && m.px !== null ? (
                <path d={m.d} stroke="transparent" strokeWidth={2.6} onPointerEnter={() => ui.setMarking(m.id)} onPointerLeave={() => ui.setMarking(null)} />
              ) : null}
            </g>
          ))}
        </g>
        {flow.step === 'offside' ? <path d={`M${lineX} 0V${pitch.width}`} stroke={ui.display.lineColour} strokeWidth={0.5} /> : null}
        {crowd ? (
          <>
            {[...people].sort((a, b) => Number(a.key === ui.current) - Number(b.key === ui.current)).map((p) => {
              const [x, z] = flow.at >= 4 && flow.built ? [p.x, p.z] : found.get(p.key)!.at;
              const lit = p.key === ui.current || p.key === ui.hover;
              return (
                <g key={p.key} className="s2-map__person" data-lit={lit || undefined} onPointerEnter={() => ui.setHover(p.key)} onPointerLeave={() => ui.setHover(null)} onClick={() => flow.setPerson(p.key)}>
                  <title>{ui.nameOf(p.key)}</title>
                  <circle cx={x} cy={z} r={lit ? 1.6 : 1.3} fill={kits.fill(p.kit)} />
                  <text x={x} y={z} fill={kits.ink(p.kit)} fontSize={lit ? 1.85 : 1.55}>{badgeOf(p.key)}</text>
                </g>
              );
            })}
            <circle className="s2-map__ball" cx={ball.x} cy={ball.z} r={0.5} />
          </>
        ) : null}
        <Spot />
      </svg>
      <Reading />
    </>
  );
}
