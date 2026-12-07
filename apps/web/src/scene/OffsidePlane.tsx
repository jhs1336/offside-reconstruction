import { useMemo } from 'react';
import { Line } from '@react-three/drei';
import type { PitchDimensions } from './pitch-dimensions';

/** three's THREE.DoubleSide enum value; inlined to avoid a `three` import. */
const DOUBLE_SIDE = 2;

/**
 * Vertical offside plane spanning the full width of the pitch.
 *
 * The plane is perpendicular to the pitch length (X axis) and parallel to
 * the goal lines, as required for a Law 11 offside-position boundary.
 * Its X position is the only thing that normally changes; height and
 * width come from the pitch configuration.
 */
export interface OffsidePlaneProps {
  readonly dimensions: PitchDimensions;
  /** World-X of the plane in metres. Caller clamps this to the pitch. */
  readonly x: number;
  /** Plane height in metres. Defaults to twice the crossbar height. */
  readonly height?: number;
  /** Fill colour of the plane. */
  readonly color?: string;
  /** Plane opacity (0..1). */
  readonly opacity?: number;
  /** Whether to draw a bright line on the ground along the plane. */
  readonly showGroundMarker?: boolean;
}

export function OffsidePlane({
  dimensions,
  x,
  height,
  color = '#ffeb3b',
  opacity = 0.28,
  showGroundMarker = true,
}: OffsidePlaneProps) {
  const planeHeight = height ?? dimensions.goalHeight * 2;
  const planeWidth = dimensions.width;
  const centreZ = dimensions.width / 2;

  // PlaneGeometry's default normal points along +Z; rotate -PI/2 around Y
  // so it ends up along +X, i.e. parallel to the goal lines.
  const rotation = useMemo<[number, number, number]>(
    () => [0, -Math.PI / 2, 0],
    [],
  );

  const markerPoints = useMemo<[number, number, number][]>(
    () => [
      [x, 0.015, 0],
      [x, 0.015, planeWidth],
    ],
    [x, planeWidth],
  );
  // Its upright edges over both touchlines: the plane seen edge-on (from
  // the side, or standing on it) is these lines, its fill having no area.
  const edges = useMemo<[number, number, number][][]>(
    () => [0, planeWidth].map((z) => [
      [x, 0, z],
      [x, planeHeight, z],
    ]),
    [x, planeWidth, planeHeight],
  );

  return (
    <group>
      <mesh position={[x, planeHeight / 2, centreZ]} rotation={rotation}>
        <planeGeometry args={[planeWidth, planeHeight]} />
        <meshBasicMaterial
          color={color}
          transparent
          opacity={opacity}
          side={DOUBLE_SIDE}
          depthWrite={false}
        />
      </mesh>
      {showGroundMarker ? (
        <Line points={markerPoints} color={color} lineWidth={3} />
      ) : null}
      {edges.map((points, i) => (
        <Line key={i} points={points} color={color} lineWidth={2} />
      ))}
    </group>
  );
}
