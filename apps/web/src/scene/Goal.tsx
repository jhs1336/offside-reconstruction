import type { PitchDimensions } from './pitch-dimensions';

/**
 * Goal placeholder: two posts, a crossbar, and a translucent net volume.
 *
 * The goal is centred on Z = width/2 at the given end (`end: 'near'` sits
 * at the X=0 goal line; `end: 'far'` sits at X=length). The net extends
 * away from the pitch, matching the real world.
 */
export interface GoalProps {
  readonly dimensions: PitchDimensions;
  readonly end: 'near' | 'far';
  readonly postColor?: string;
  readonly netColor?: string;
}

export function Goal({
  dimensions,
  end,
  postColor = '#ffffff',
  netColor = '#cfd8dc',
}: GoalProps) {
  const {
    length: L,
    width: W,
    goalWidth,
    goalHeight,
    goalNetDepth,
    postRadius,
  } = dimensions;

  // X position of the goal line and the direction the net faces.
  const goalLineX = end === 'near' ? 0 : L;
  const netDir = end === 'near' ? -1 : 1;

  const centreZ = W / 2;
  const leftZ = centreZ - goalWidth / 2;
  const rightZ = centreZ + goalWidth / 2;
  const netCentreX = goalLineX + (netDir * goalNetDepth) / 2;

  return (
    <group>
      {/* Left post. */}
      <mesh position={[goalLineX, goalHeight / 2, leftZ]} castShadow>
        <cylinderGeometry args={[postRadius, postRadius, goalHeight, 16]} />
        <meshStandardMaterial color={postColor} />
      </mesh>
      {/* Right post. */}
      <mesh position={[goalLineX, goalHeight / 2, rightZ]} castShadow>
        <cylinderGeometry args={[postRadius, postRadius, goalHeight, 16]} />
        <meshStandardMaterial color={postColor} />
      </mesh>
      {/* Crossbar (cylinder rotated along Z). */}
      <mesh
        position={[goalLineX, goalHeight, centreZ]}
        rotation={[Math.PI / 2, 0, 0]}
        castShadow
      >
        <cylinderGeometry args={[postRadius, postRadius, goalWidth, 16]} />
        <meshStandardMaterial color={postColor} />
      </mesh>

      {/* Net volume: translucent box behind the goal line.
          Using a box with wireframe-like transparency keeps the placeholder
          cheap while still reading as a "net" from any angle. */}
      <mesh position={[netCentreX, goalHeight / 2, centreZ]}>
        <boxGeometry args={[goalNetDepth, goalHeight, goalWidth]} />
        <meshStandardMaterial
          color={netColor}
          transparent
          opacity={0.25}
          wireframe
        />
      </mesh>
    </group>
  );
}
