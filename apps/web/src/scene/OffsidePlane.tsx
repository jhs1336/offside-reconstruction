import { Html, Line } from '@react-three/drei';
import type { ThreeEvent } from '@react-three/fiber';
import type { PitchDimensions } from './pitch-dimensions';
import { PLANE_COLOUR, type PlaneDistance } from './offside-scene';

/** three's THREE.DoubleSide enum value; inlined to avoid a `three` import. */
const DOUBLE_SIDE = 2;
/** Thickness (m) of the invisible target around the plane: seen edge-on, the plane itself has no area to click. */
const TARGET_M = 0.3;
/** Heights (m) of what lies on the pitch, over its markings. */
const BAND_Y = 0.02;
const LINE_Y = 0.03;

type Point = [number, number, number];

/**
 * The offside boundary: a vertical translucent plane across the whole pitch,
 * square to its length, with a bright line where it meets the ground, its
 * name, and on the pitch around it a band as wide as the uncertainty.
 *
 * Its label stays mounted (hidden) without a plane: drei's Html makes its own
 * React root, and unmounting one warns in React 19.
 */
export interface OffsidePlaneProps {
  readonly dimensions: PitchDimensions;
  /** World-X of the plane in metres (null: not drawn). Caller clamps this to the pitch. */
  readonly x: number | null;
  /** Plane height in metres. Defaults to twice the crossbar height. */
  readonly height?: number;
  readonly color?: string;
  /** What it is called, above its top edge at `labelZ` (undefined: never labelled). */
  readonly label?: string | null;
  readonly labelZ?: number;
  /** Half-width (m) of the uncertainty band on the ground (null: none). */
  readonly band?: number | null;
  readonly selected?: boolean;
  /** Clicked, with nobody behind the pointer to pick instead. Omit for a plane that cannot be selected. */
  readonly onPick?: () => void;
  readonly onHover?: (over: boolean) => void;
}

/** Whether the pointer is also on something that can be picked: the plane is see-through, so that goes first. */
const overSomeone = (event: ThreeEvent<PointerEvent | MouseEvent>) =>
  event.intersections.some((i) => i.eventObject.userData.pickable === true);
/** A press that moved this far (px) was an orbit, not a click. */
const CLICK_SLOP_PX = 4;

export function OffsidePlane({
  dimensions,
  x,
  height = dimensions.goalHeight * 2,
  color = PLANE_COLOUR,
  label,
  labelZ = dimensions.width / 2,
  band = null,
  selected = false,
  onPick,
  onHover,
}: OffsidePlaneProps) {
  const { width, length } = dimensions;
  const edge = selected ? '#ffffff' : color;
  const near = x === null || band === null ? 0 : Math.max(x - band, 0);
  const far = x === null || band === null ? 0 : Math.min(x + band, length);
  return (
    <group>
      {x !== null ? (
        <>
          {/* PlaneGeometry faces +Z; turned about Y it lies parallel to the goal lines. */}
          <mesh position={[x, height / 2, width / 2]} rotation={[0, -Math.PI / 2, 0]}>
            <planeGeometry args={[width, height]} />
            <meshBasicMaterial color={color} transparent opacity={selected ? 0.42 : 0.28} side={DOUBLE_SIDE} depthWrite={false} />
          </mesh>
          <Line points={[[x, LINE_Y, 0], [x, LINE_Y, width]] as Point[]} color={edge} lineWidth={selected ? 5 : 4} />
          {/* Its upright edges over both touchlines, and its top: seen edge-on (from the side, or standing on it)
              the plane is these lines, its fill having no area. */}
          {[0, width].map((z) => (
            <Line key={z} points={[[x, 0, z], [x, height, z]] as Point[]} color={edge} lineWidth={2} />
          ))}
          <Line points={[[x, height, 0], [x, height, width]] as Point[]} color={edge} lineWidth={1} transparent opacity={0.7} />
          {far > near ? (
            <mesh position={[(near + far) / 2, BAND_Y, width / 2]} rotation={[-Math.PI / 2, 0, 0]}>
              <planeGeometry args={[far - near, width]} />
              <meshBasicMaterial color={color} transparent opacity={0.2} side={DOUBLE_SIDE} depthWrite={false} />
            </mesh>
          ) : null}
          {onPick !== undefined ? (
            <mesh
              position={[x, height / 2, width / 2]}
              onClick={(e) => {
                if (overSomeone(e)) return;
                e.stopPropagation();
                if (e.delta <= CLICK_SLOP_PX) onPick();
              }}
              onPointerMove={(e) => {
                if (!overSomeone(e)) onHover?.(true);
              }}
              onPointerOut={() => onHover?.(false)}
            >
              <boxGeometry args={[TARGET_M, height, width]} />
              <meshBasicMaterial transparent opacity={0} depthWrite={false} />
            </mesh>
          ) : null}
        </>
      ) : null}
      {label !== undefined ? (
        <Html position={[x ?? 0, height + 0.35, labelZ]} center zIndexRange={[10, 0]} pointerEvents="none">
          <div
            className={selected ? 'scene-label scene-label--plane scene-label--selected' : 'scene-label scene-label--plane'}
            style={{ borderColor: color, display: x === null || label === null ? 'none' : undefined }}
          >
            <span className="scene-label__id">{label}</span>
          </div>
        </Html>
      ) : null}
    </group>
  );
}

/** Where the system's own boundary is, beside a corrected one: a dashed line on the pitch. */
export function SystemBoundary({ x, width }: { readonly x: number; readonly width: number }) {
  return (
    <Line points={[[x, LINE_Y, 0], [x, LINE_Y, width]] as Point[]} color="#ffffff" lineWidth={2} dashed dashSize={0.6} gapSize={0.4} />
  );
}

/** A dimension line from a person's deciding body point straight to the plane, with the distance. Drawn over their body. */
export function DistanceToPlane({ distance: d }: { readonly distance: PlaneDistance }) {
  const [x, y, z] = d.from;
  const end = d.to[0];
  const over = { depthTest: false, transparent: true } as const;
  return (
    <group>
      {d.shown ? (
        <>
          <Line points={[[x, y, z], [end, y, z]] as Point[]} color={d.colour} lineWidth={3} renderOrder={5} {...over} />
          <Line points={[[end, y - 0.15, z], [end, y + 0.15, z]] as Point[]} color={d.colour} lineWidth={3} renderOrder={5} {...over} />
          <mesh position={[x, y, z]} renderOrder={6}>
            <sphereGeometry args={[0.06, 12, 8]} />
            <meshBasicMaterial color={d.colour} {...over} />
          </mesh>
        </>
      ) : null}
      <Html position={[(x + end) / 2, y, z]} center zIndexRange={[20, 11]} pointerEvents="none">
        <div
          className="scene-label scene-label--distance"
          style={{ borderColor: d.colour, color: d.colour, display: d.shown ? undefined : 'none' }}
        >
          <span className="scene-label__id">{d.text}</span>
        </div>
      </Html>
    </group>
  );
}
