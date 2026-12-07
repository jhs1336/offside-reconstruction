import { useEffect, useLayoutEffect, useMemo } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { useFBO } from '@react-three/drei';
import {
  HalfFloatType,
  Mesh,
  OrthographicCamera,
  PlaneGeometry,
  Scene,
  ShaderMaterial,
  Vector2,
  type Camera,
  type Matrix4,
} from 'three';
import type { WorldCamera } from '../world/world-api';
import {
  cameraQuaternion,
  intrinsicsOf,
  orbitUp,
  LENS_FRAGMENT_SHADER,
  LENS_VERTEX_SHADER,
  lensOverscan,
  lensSource,
  projectionMatrix,
  type FrameIntrinsics,
} from './virtual-camera';

const NEAR = 0.1;
const FAR = 1000;

function setProjection(camera: Camera, m: Matrix4) {
  camera.projectionMatrix.copy(m);
  camera.projectionMatrixInverse.copy(m).invert();
}

/**
 * The lens, after rendering: the scene is rendered through the pinhole
 * camera (enlarged by `overscan` for a barrel lens) into a texture, and
 * each frame pixel samples it where the lens says. Pointer events are
 * undistorted the same way, so clicks pick what is drawn under them.
 */
function LensPass({ k, exact }: { readonly k: FrameIntrinsics; readonly exact: Matrix4 }) {
  const { gl, scene, camera, size, viewport, setEvents, events } = useThree();
  const overscan = lensOverscan(k.lensK);
  const wide = useMemo(() => projectionMatrix(k, NEAR, FAR, overscan), [k, overscan]);
  const target = useFBO(
    Math.round(size.width * viewport.dpr * overscan),
    Math.round(size.height * viewport.dpr * overscan),
    { type: HalfFloatType, samples: 4 },
  );
  const quad = useMemo(() => {
    const material = new ShaderMaterial({
      uniforms: {
        tDiffuse: { value: null },
        frameSize: { value: new Vector2(k.width, k.height) },
        lensK: { value: k.lensK },
        overscan: { value: overscan },
      },
      vertexShader: LENS_VERTEX_SHADER,
      fragmentShader: LENS_FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
    });
    const geometry = new PlaneGeometry(2, 2);
    const s = new Scene();
    s.add(new Mesh(geometry, material));
    return { scene: s, camera: new OrthographicCamera(-1, 1, 1, -1, 0, 1), material, geometry };
  }, [k, overscan]);
  useEffect(
    () => () => {
      quad.material.dispose();
      quad.geometry.dispose();
    },
    [quad],
  );

  // Clicks: the pixel under the pointer shows the render at its undistorted point.
  useEffect(() => {
    const previous = events.compute;
    setEvents({
      compute: (event, state) => {
        const uv: [number, number] = [event.offsetX / state.size.width, 1 - event.offsetY / state.size.height];
        const [u, v] = lensSource(uv, k, 1);
        state.pointer.set(u * 2 - 1, v * 2 - 1);
        state.raycaster.setFromCamera(state.pointer, state.camera);
      },
    });
    return () => setEvents({ compute: previous });
    // eslint-disable-next-line react-hooks/exhaustive-deps -- restore the compute this pass replaced
  }, [k, setEvents]);

  useFrame(() => {
    setProjection(camera, wide);
    gl.setRenderTarget(target);
    gl.clear();
    gl.render(scene, camera);
    gl.setRenderTarget(null);
    setProjection(camera, exact);
    quad.material.uniforms.tDiffuse.value = target.texture;
    gl.render(quad.scene, quad.camera);
  }, 1);
  return null;
}

/**
 * Looks through the recording camera: the scene's camera gets the frame's
 * focal length and principal point every frame, and (`lens`) the lens is
 * applied after rendering. With `follow` it is also held at the camera's
 * centre, turned by its rotation (roll included); without, it starts there
 * and the orbit controls move it, about a target on its optical axis with
 * `orbitUp` as up, so the first frame is still its exact view. The canvas
 * must have the frame's aspect. Leaving restores the camera's own up and
 * projection.
 */
export function VirtualCamera({
  camera,
  lens = true,
  follow = true,
}: {
  readonly camera: WorldCamera;
  readonly lens?: boolean;
  readonly follow?: boolean;
}) {
  const k = useMemo(() => intrinsicsOf(camera), [camera]);
  const quaternion = useMemo(() => cameraQuaternion(camera), [camera]);
  const exact = useMemo(() => projectionMatrix(k, NEAR, FAR, 1), [k]);
  const own = useThree((s) => s.camera);
  const place = (c: Camera) => {
    const [x, y, z] = camera.position_m;
    c.position.set(x, y, z);
    c.quaternion.copy(quaternion);
    c.updateMatrixWorld();
  };
  // Entering (or a new camera): start at its exact view, with its up.
  useLayoutEffect(() => {
    own.up.set(...orbitUp(camera));
    place(own);
    return () => {
      own.up.set(0, 1, 0);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- place reads the same camera
  }, [own, camera, quaternion]);
  useEffect(
    () => () => {
      if ('updateProjectionMatrix' in own) (own as { updateProjectionMatrix: () => void }).updateProjectionMatrix();
    },
    [own],
  );
  useFrame(({ camera: c }) => {
    if (follow) place(c);
    setProjection(c, exact);
  });
  return lens && k.lensK !== 0 ? <LensPass k={k} exact={exact} /> : null;
}
