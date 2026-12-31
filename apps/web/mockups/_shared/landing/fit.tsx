/** The pitch's lines, knocked off the paint, with a ring to drag them back by. */
import { useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import { framePixel } from '../../../src/scene/virtual-camera';
import type { Call } from './calls';
import { Frame } from './Frame';
import './parts.css';

export type By = readonly [number, number];
/** How far the lines start from the paint, in pixels of the frame, and how near is near enough. */
const KNOCKED: By = [58, -34];
const SNAP = 11;
const ON: By = [0, 0];
const settled = ([x, y]: By): By => (Math.hypot(x, y) < SNAP ? ON : [x, y]);

export function useFit() {
  const [by, setBy] = useState<By>(KNOCKED);
  return { by, setBy, fits: by[0] === 0 && by[1] === 0, fit: () => setBy(ON), knock: () => setBy(KNOCKED) } as const;
}

export function FitFrame({ call, by, onBy }: { readonly call: Call; readonly by: By; readonly onBy: (by: By) => void }) {
  const held = useRef<By | null>(null);
  const fits = by[0] === 0 && by[1] === 0;
  /** The near corner of the penalty area, where the ring is. */
  const corner = useMemo(() => {
    const { camera, dimensions: d } = call.scene.world;
    return framePixel(camera!, [d.penalty_area_depth, 0, (d.width + d.penalty_area_width) / 2]);
  }, [call]);
  const inFrame = (e: PointerEvent<SVGGElement>): By => {
    const at = new DOMPoint(e.clientX, e.clientY).matrixTransform(e.currentTarget.ownerSVGElement!.getScreenCTM()!.inverse());
    return [at.x, at.y];
  };
  const letGo = () => {
    held.current = null;
    onBy(settled(by));
  };
  const onKey = (e: KeyboardEvent) => {
    const step = ({ ArrowLeft: [-4, 0], ArrowRight: [4, 0], ArrowUp: [0, -4], ArrowDown: [0, 4] } as Readonly<Record<string, By>>)[e.key];
    if (step === undefined) return;
    e.preventDefault();
    onBy(settled([by[0] + step[0], by[1] + step[1]]));
  };
  if (corner === null) return null;
  return (
    <Frame call={call} fit="meet" lines linesBy={by} lineColour={fits ? '#5be08f' : '#4db1ff'} label="The frame, with the pitch’s lines drawn over it">
      <g
        className="handle" data-fits={fits || undefined} transform={`translate(${corner[0] + by[0]} ${corner[1] + by[1]})`} tabIndex={0} role="button"
        aria-label="Corner of the penalty area. Drag it, or move it with the arrow keys."
        onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); const [x, y] = inFrame(e); held.current = [x - by[0], y - by[1]]; }}
        onPointerMove={(e) => { if (held.current === null) return; const [x, y] = inFrame(e); onBy([x - held.current[0], y - held.current[1]]); }}
        onPointerUp={letGo}
        onPointerCancel={letGo}
        onKeyDown={onKey}
      >
        <circle r="44" fill="transparent" />
        <circle className="handle__ring" r="17" />
        <circle className="handle__dot" r="3.5" />
      </g>
    </Frame>
  );
}
