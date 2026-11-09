import { useEffect, useRef, type ComponentRef } from 'react';
import { useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import type { PitchDimensions } from './pitch-dimensions';
import { cameraPresetFor, type ViewRequest } from './camera-presets';

type OrbitControlsImpl = ComponentRef<typeof OrbitControls>;

/**
 * Lives inside the Canvas. Applies camera-preset requests from the HUD by
 * snapping both the camera and the OrbitControls target, then lets
 * OrbitControls take over for subsequent user input.
 */
export function CameraRig({
  dimensions,
  request,
}: {
  readonly dimensions: PitchDimensions;
  readonly request: ViewRequest;
}) {
  const { camera } = useThree();
  const cx = dimensions.length / 2;
  const cz = dimensions.width / 2;
  const controlsRef = useRef<OrbitControlsImpl | null>(null);

  useEffect(() => {
    if (request.view === 'free') return;
    const preset = cameraPresetFor(request.view, dimensions, request.offsideX ?? cx);
    camera.position.set(...preset.position);
    const controls = controlsRef.current;
    if (controls) {
      controls.target.set(...preset.target);
      controls.update();
    } else {
      camera.lookAt(preset.target[0], preset.target[1], preset.target[2]);
    }
    // nonce in deps lets the same preset re-apply on repeat clicks.
  }, [request.view, request.nonce, request.offsideX, dimensions, camera, cx]);

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      target={[cx, 0, cz]}
      // Allow a true top-down view while keeping the camera above the pitch.
      minPolarAngle={0}
      maxPolarAngle={Math.PI / 2 - 0.02}
      minDistance={5}
      maxDistance={400}
    />
  );
}
