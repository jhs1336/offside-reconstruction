/** The 3D's camera: it glides to the view that is open, or closer to what was double-clicked, and is the user's to turn from there. */
import { useCallback, useEffect, useRef, type ComponentRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { Vector3, type PerspectiveCamera } from 'three';
import { orbitUp } from '../../scene/virtual-camera';
import type { WorldCamera } from '../../world/world-api';
import { near, positionOf, round } from './flight-path';
import { placeOn, type Subject, type Thing } from './focus';
import { fovOn, type P3, type Pose } from './views';

/** Seconds a move takes. */
const MOVE = 0.7;
/** A wide lens close to somebody bends them out of shape: no wider than this (degrees), on all of them and on a spot. */
const LENS = 26;
const LENS_CLOSE = 20;

/** Closer to something, instead of in the view. */
export interface Closer {
  readonly subject: Subject;
  /** The way to look at it from (a unit vector from it). Null: the way the camera looks now. */
  readonly back: P3 | null;
  /** Who may be in the way. Null: that way exactly, whoever is. */
  readonly things: readonly Thing[] | null;
}
interface Place {
  readonly position: P3;
  readonly target: P3;
  readonly fov: number;
  /** How far up leans along x and z. */
  readonly lean: readonly [number, number];
}
interface Move {
  /** Share of the time gone by. */
  t: number;
  done: number;
  readonly to: Place;
  /** All that is left to do, worked out as it starts. */
  by: { readonly target: Vector3; readonly azimuth: number; readonly elevation: number; readonly distance: number; readonly fov: number; readonly lean: readonly [number, number] } | null;
}

export function Rig({ pose, camera, shift, closer }: {
  readonly pose: Pose;
  readonly camera: WorldCamera | null;
  readonly shift: readonly [number, number];
  readonly closer: Closer | null;
}) {
  const cam = useThree((s) => s.camera) as PerspectiveCamera;
  const size = useThree((s) => s.size);
  const get = useThree((s) => s.get);
  const invalidate = useThree((s) => s.invalidate);
  const controls = useRef<ComponentRef<typeof OrbitControls> | null>(null);
  const move = useRef<Move | null>(null);
  const first = useRef(true);
  const fov = fovOn(pose, size);

  const go = useCallback((to: Place) => {
    const still = first.current || window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    first.current = false;
    move.current = { t: still ? 1 : 0, done: 0, to, by: null };
    invalidate();
  }, [invalidate]);

  useEffect(() => {
    cam.setViewOffset(size.width, size.height, shift[0] * size.width, shift[1] * size.height, size.width, size.height);
  }, [cam, size, shift]);
  const inView = closer === null;
  useEffect(() => {
    // Closer to something, it stays there while the view's place settles behind it.
    if (!inView) return;
    // The recording camera leans a little: standing the same way lines the 3D up with the video.
    const [x, y, z] = camera !== null ? orbitUp(camera) : [0, 1, 0];
    go({ position: pose.position, target: pose.target, fov, lean: [x / y, z / y] });
  }, [go, inView, pose, camera, fov]);
  const lens = useRef(fov);
  useEffect(() => {
    lens.current = fov;
  }, [fov]);
  useEffect(() => {
    if (closer === null || controls.current === null) return;
    const { subject, things } = closer;
    const narrow = Math.min(lens.current, subject.close ? LENS_CLOSE : LENS);
    const up = Math.tan((narrow * Math.PI) / 360);
    const now = get().size;
    const back = closer.back ?? (cam.position.clone().sub(controls.current.target).normalize().toArray() as P3);
    go({ position: placeOn(subject, back, { up, side: (up * now.width) / Math.max(1, now.height) }, things), target: subject.target, fov: narrow, lean: [0, 0] });
  }, [go, get, cam, closer]);

  useFrame((_, delta) => {
    const c = controls.current;
    if (c === null) return;
    const m = move.current;
    if (m !== null) {
      m.t += Math.min(delta, 0.05) / MOVE;
      // Round what it looks at, never through it. Added to wherever the camera is, so that turning and zooming work on the way too.
      const now = round(cam.position.toArray(), c.target.toArray());
      const lean = [cam.up.x / cam.up.y, cam.up.z / cam.up.y] as const;
      if (m.by === null) {
        const to = round(m.to.position, m.to.target);
        m.by = {
          target: new Vector3(...to.target).sub(c.target), azimuth: near(to.azimuth, now.azimuth) - now.azimuth, elevation: to.elevation - now.elevation,
          distance: to.distance / now.distance, fov: m.to.fov / cam.fov, lean: [m.to.lean[0] - lean[0], m.to.lean[1] - lean[1]],
        };
      }
      const e = 1 - (1 - Math.min(1, m.t)) ** 3;
      const d = e - m.done;
      m.done = e;
      c.target.addScaledVector(m.by.target, d);
      cam.position.set(...positionOf({ target: c.target.toArray(), azimuth: now.azimuth + m.by.azimuth * d, elevation: now.elevation + m.by.elevation * d, distance: now.distance * m.by.distance ** d }));
      cam.up.set(lean[0] + m.by.lean[0] * d, 1, lean[1] + m.by.lean[1] * d).normalize();
      cam.fov *= m.by.fov ** d;
      cam.updateProjectionMatrix();
      c.update();
      if (m.t >= 1) move.current = null;
      invalidate();
    }
    // What is seen from very far away is still there when the user comes near.
    const far = cam.position.distanceTo(c.target);
    const nearest = Math.max(0.3, far * 0.15);
    if (Math.abs(cam.near - nearest) > 0.01 * nearest) {
      cam.near = nearest;
      cam.far = far + 300;
      cam.updateProjectionMatrix();
    }
  });
  return <OrbitControls ref={controls} makeDefault enableDamping={false} maxPolarAngle={Math.PI / 2 - 0.01} minDistance={1.2} maxDistance={260} />;
}
