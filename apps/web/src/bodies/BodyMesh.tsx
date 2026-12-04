import type { BodyGeometry } from './glb';

/** three.js's `DoubleSide`: the mesh is seen from inside where a limb is cut by the camera. */
const DOUBLE_SIDE = 2;

interface BodyMeshProps {
  readonly geometry: BodyGeometry;
  readonly colour: string;
  /** Drawn see-through (e.g. while comparing with the simple figure). */
  readonly opacity?: number;
}

/**
 * One reconstructed body: its mesh is already in world metres, so it is
 * drawn where it is, with no transform. Coloured by the person's team.
 */
export function BodyMesh({ geometry, colour, opacity = 1 }: BodyMeshProps) {
  return (
    <mesh castShadow receiveShadow>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[geometry.positions, 3]} />
        {geometry.normals !== null ? (
          <bufferAttribute attach="attributes-normal" args={[geometry.normals, 3]} />
        ) : null}
        <bufferAttribute attach="index" args={[geometry.indices, 1]} />
      </bufferGeometry>
      <meshStandardMaterial
        color={colour}
        roughness={0.75}
        metalness={0}
        side={DOUBLE_SIDE}
        transparent={opacity < 1}
        opacity={opacity}
      />
    </mesh>
  );
}
