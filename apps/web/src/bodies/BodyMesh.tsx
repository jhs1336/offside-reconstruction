import { useMemo } from 'react';
import { DEFAULT_THRESHOLDS, vertexColours, type Thresholds } from './confidence';
import { geometryKey, type BodyGeometry } from './glb';

/** three.js's `DoubleSide`: the mesh is seen from inside where a limb is cut by the camera. */
const DOUBLE_SIDE = 2;


interface BodyMeshProps {
  readonly geometry: BodyGeometry;
  readonly colour: string;
  /** Drawn see-through (e.g. while comparing with the simple figure). */
  readonly opacity?: number;
  /** Colour each part by its confidence instead of the team (when the mesh carries it). */
  readonly highlight?: boolean;
  readonly thresholds?: Thresholds;
}

/**
 * One reconstructed body: its mesh is already in world metres, so it is
 * drawn where it is, with no transform. Coloured by the person's team, or,
 * with `highlight`, by each body part's confidence (grey high, amber
 * medium, red low).
 */
export function BodyMesh({ geometry, colour, opacity = 1, highlight = false, thresholds = DEFAULT_THRESHOLDS }: BodyMeshProps) {
  const colours = useMemo(
    () => (highlight && geometry.confidence !== null ? vertexColours(geometry.confidence, thresholds) : null),
    [highlight, geometry.confidence, thresholds],
  );
  return (
    // Keyed by the geometry (its bounds, see GEOMETRY_IDS) and the colouring
    // (three.js compiles vertex colours into the material's program).
    <mesh key={`${geometryKey(geometry)}-${colours !== null ? 'confidence' : 'team'}`} castShadow receiveShadow>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[geometry.positions, 3]} />
        {geometry.normals !== null ? (
          <bufferAttribute attach="attributes-normal" args={[geometry.normals, 3]} />
        ) : null}
        {colours !== null ? <bufferAttribute attach="attributes-color" args={[colours, 3]} /> : null}
        <bufferAttribute attach="index" args={[geometry.indices, 1]} />
      </bufferGeometry>
      <meshStandardMaterial
        color={colours !== null ? '#ffffff' : colour}
        vertexColors={colours !== null}
        roughness={0.75}
        metalness={0}
        side={DOUBLE_SIDE}
        transparent={opacity < 1}
        opacity={opacity}
      />
    </mesh>
  );
}
