import { useEffect, useMemo } from 'react';
import { Html, Line } from '@react-three/drei';
import { Shape, ShapeGeometry, Vector2 } from 'three';
import type { WorldCamera } from '../world/world-api';
import { recordingCameraGeometry } from './recording-camera';
import { cameraQuaternion } from './virtual-camera';

const COLOUR = '#facc15';
const DOUBLE_SIDE = 2;

/**
 * The camera that recorded the video, where the calibration puts it: a
 * body turned by its rotation (lens towards its view), its frame a few
 * metres ahead, the frustum's edges to the pitch, its optical axis and the
 * part of the pitch it sees.
 */
export function RecordingCamera({ camera }: { readonly camera: WorldCamera }) {
  const geometry = useMemo(() => recordingCameraGeometry(camera), [camera]);
  const quaternion = useMemo(() => cameraQuaternion(camera), [camera]);
  const footprint = useMemo(() => {
    if (geometry === null || geometry.footprint.length < 3) return null;
    // A shape in the xy plane, laid on the pitch by turning it -90° about x: (x, y) -> (x, 0, -y).
    const shape = new Shape(geometry.footprint.map(([x, , z]) => new Vector2(x, -z)));
    return new ShapeGeometry(shape);
  }, [geometry]);
  useEffect(() => () => footprint?.dispose(), [footprint]);
  if (geometry === null) return null;
  const { centre, frame, upMark, edges, target } = geometry;
  const height = centre[1];
  return (
    <group>
      <group position={[...centre]} quaternion={quaternion}>
        {/* The body behind the lens: the camera looks along its -z. */}
        <mesh position={[0, 0, 0.9]}>
          <boxGeometry args={[1.1, 0.8, 1.6]} />
          <meshStandardMaterial color="#1f2937" />
        </mesh>
        <mesh position={[0, 0, -0.1]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.35, 0.3, 0.4, 16]} />
          <meshStandardMaterial color={COLOUR} />
        </mesh>
      </group>
      <Line points={[...frame, frame[0]].map((p) => [...p] as [number, number, number])} color={COLOUR} lineWidth={2} />
      <Line points={[...upMark, upMark[0]].map((p) => [...p] as [number, number, number])} color={COLOUR} lineWidth={2} />
      {edges.map((end, i) => (
        <Line
          key={i}
          points={[[...centre], [...end]] as [number, number, number][]}
          color={COLOUR}
          lineWidth={1}
          transparent
          opacity={0.5}
        />
      ))}
      {target !== null ? (
        <Line
          points={[[...centre], [...target]] as [number, number, number][]}
          color={COLOUR}
          lineWidth={1}
          dashed
          dashSize={1.5}
          gapSize={1}
        />
      ) : null}
      {footprint !== null ? (
        <>
          <mesh geometry={footprint} position={[0, geometry.footprint[0][1], 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <meshBasicMaterial color={COLOUR} transparent opacity={0.12} side={DOUBLE_SIDE} depthWrite={false} />
          </mesh>
          <Line
            points={[...geometry.footprint, geometry.footprint[0]].map((p) => [...p] as [number, number, number])}
            color={COLOUR}
            lineWidth={1.5}
          />
        </>
      ) : null}
      <Html position={[centre[0], centre[1] + 2, centre[2]]} center zIndexRange={[10, 0]} pointerEvents="none">
        <div className="scene-label">
          <span className="scene-label__id">Recording camera · {height.toFixed(1)} m up</span>
        </div>
      </Html>
    </group>
  );
}
