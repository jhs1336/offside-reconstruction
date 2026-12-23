/** What the developer tools add to the app's own 3D scene, and the video laid over it. */
import { useEffect, useMemo, useState } from 'react';
import { useThree } from '@react-three/fiber';
import { Line } from '@react-three/drei';
import { DoubleSide, Shape, ShapeGeometry, Vector2 } from 'three';
import { recordingCameraGeometry } from '../../scene/recording-camera';
import { cameraQuaternion } from '../../scene/virtual-camera';
import { VirtualCamera } from '../../scene/VirtualCamera';
import type { WorldCamera, WorldObject, WorldScene } from '../../world/world-api';
import { BAD, GOOD, LEVEL, QUIET, WARN } from './colours';
import type { SlotProps } from './slots';
import { useDev } from './store';

type P3 = [number, number, number];
const p3 = (p: readonly number[]): P3 => [p[0], p[1], p[2]];
/** A hair over the grass, so that nothing drawn on it flickers. */
const GROUND = 0.03;

/** The camera that recorded the video, its frame a few metres ahead of it, and the part of the pitch it sees. */
function Recording({ camera }: { readonly camera: WorldCamera }) {
  const g = useMemo(() => recordingCameraGeometry(camera), [camera]);
  const turned = useMemo(() => cameraQuaternion(camera), [camera]);
  const seen = useMemo(() => (g === null || g.footprint.length < 3 ? null : new ShapeGeometry(new Shape(g.footprint.map(([x, , z]) => new Vector2(x, -z))))), [g]);
  useEffect(() => () => seen?.dispose(), [seen]);
  if (g === null) return null;
  const line = (points: readonly (readonly number[])[], width: number, opacity = 1) => <Line points={points.map(p3)} color={WARN} lineWidth={width} transparent opacity={opacity} />;
  return (
    <>
      <group position={p3(g.centre)} quaternion={turned}>
        <mesh position={[0, 0, 0.9]}><boxGeometry args={[1.1, 0.8, 1.6]} /><meshStandardMaterial color="#5a5f68" /></mesh>
        <mesh position={[0, 0, -0.1]} rotation={[Math.PI / 2, 0, 0]}><cylinderGeometry args={[0.35, 0.3, 0.4, 16]} /><meshStandardMaterial color={WARN} /></mesh>
      </group>
      {line([...g.frame, g.frame[0]], 2)}
      {line([...g.upMark, g.upMark[0]], 2)}
      {g.edges.map((end, i) => <group key={i}>{line([g.centre, end], 1, 0.5)}</group>)}
      {g.target ? line([g.centre, g.target], 1, 0.8) : null}
      {seen !== null ? (
        <>
          <mesh geometry={seen} position={[0, GROUND, 0]} rotation={[-Math.PI / 2, 0, 0]}><meshBasicMaterial color={WARN} transparent opacity={0.12} side={DoubleSide} depthWrite={false} /></mesh>
          {line([...g.footprint, g.footprint[0]], 1.5)}
        </>
      ) : null}
    </>
  );
}

const EVERY = 5;
function Grid({ length, width }: { readonly length: number; readonly width: number }) {
  const lines = useMemo(() => {
    const out: { readonly at: string; readonly points: P3[]; readonly main: boolean }[] = [];
    for (let x = 0; x <= length; x += EVERY) out.push({ at: `x${x}`, points: [[x, GROUND, 0], [x, GROUND, width]], main: x % 20 === 0 });
    for (let z = 0; z <= width; z += EVERY) out.push({ at: `z${z}`, points: [[0, GROUND, z], [length, GROUND, z]], main: z % 20 === 0 });
    return out;
  }, [length, width]);
  return (
    <>
      {lines.map((l) => <Line key={l.at} points={l.points} color="#9cc7ff" lineWidth={l.main ? 1.5 : 0.75} transparent opacity={l.main ? 0.7 : 0.35} />)}
      {/* The axes, from the corner everything is measured from: x along the pitch, y up, z across. */}
      {([['#ff6b5e', [6, 0, 0]], ['#8fd0a6', [0, 6, 0]], ['#58a6ff', [0, 0, 6]]] as const).map(([colour, to]) => <Line key={colour} points={[[0, GROUND, 0], [to[0], to[1] + GROUND, to[2]]]} color={colour} lineWidth={4} />)}
    </>
  );
}

function Joints({ of }: { readonly of: WorldObject }) {
  return (
    <>
      {(of.pose ?? []).map((j) => (
        <mesh key={j.name} position={p3(j.position_m)} renderOrder={8}>
          <sphereGeometry args={[0.035, 10, 8]} />
          <meshBasicMaterial color={LEVEL[j.level ?? ''] ?? QUIET} depthTest={false} transparent />
        </mesh>
      ))}
    </>
  );
}
/** Where someone was found to stand (ring) and the feet of the body put there (dots), joined. */
function Standing({ of: o }: { readonly of: WorldObject }) {
  if (!o.ground) return null;
  const [x, z] = o.ground.pitch_m;
  const off = o.alignment.offset_m ?? 0;
  const colour = off < 0.15 ? GOOD : off < 0.4 ? WARN : BAD;
  return (
    <>
      <mesh position={[x, GROUND, z]} rotation={[-Math.PI / 2, 0, 0]}><ringGeometry args={[0.16, 0.2, 24]} /><meshBasicMaterial color={colour} side={DoubleSide} /></mesh>
      <Line points={[[x, GROUND, z], p3(o.position_m)]} color={colour} lineWidth={2} depthTest={false} />
      {(o.feet ?? []).map((f) => <mesh key={f.side} position={p3(f.position_m)} renderOrder={7}><sphereGeometry args={[0.03, 8, 6]} /><meshBasicMaterial color={f.on_ground ? GOOD : WARN} depthTest={false} transparent /></mesh>)}
    </>
  );
}
function BallPath({ world }: { readonly world: WorldScene }) {
  const path = world.objects.find((o) => o.kind === 'ball')?.ball?.trajectory?.path ?? [];
  if (path.length < 2) return null;
  return (
    <>
      <Line points={path.map((p) => p3(p.position_m))} color={WARN} lineWidth={2} />
      {path.map((p) => <mesh key={p.frame_index} position={p3(p.position_m)}><sphereGeometry args={[p.observed ? 0.09 : 0.05, 10, 8]} /><meshBasicMaterial color={p.observed ? WARN : QUIET} /></mesh>)}
    </>
  );
}

/**
 * The recording camera for a canvas of any shape: its frame is made as large
 * as the canvas is around it, with the lens bending about the same middle.
 */
export function widened(camera: WorldCamera, size: { readonly width: number; readonly height: number }): WorldCamera {
  const { image_width: w, image_height: h } = camera;
  const scale = Math.min(size.width / w, size.height / h);
  const [W, H] = [size.width / scale, size.height / scale];
  const [cx, cy] = camera.principal_point_px ?? [w / 2, h / 2];
  return { ...camera, image_width: W, image_height: H, principal_point_px: [cx + (W - w) / 2, cy + (H - h) / 2], lens_k: (camera.lens_k * (W * W + H * H)) / (w * w + h * h) };
}
function ExactCamera({ camera }: { readonly camera: WorldCamera }) {
  const size = useThree((s) => s.size);
  const invalidate = useThree((s) => s.invalidate);
  const wide = useMemo(() => widened(camera, size), [camera, size]);
  // Drawn when something changes only: once more, now that the camera stands there.
  useEffect(() => {
    invalidate();
    const again = requestAnimationFrame(() => invalidate());
    return () => {
      cancelAnimationFrame(again);
      invalidate();
    };
  }, [wide, invalidate]);
  return size.width > 0 && size.height > 0 ? <VirtualCamera camera={wide} /> : null;
}

export function WorldLayers({ scene }: SlotProps['world']) {
  const layers = useDev((s) => s.layers);
  const slid = useDev((s) => s.planeX);
  const { world } = scene;
  const { length, width } = world.dimensions;
  const x = slid ?? scene.offside?.result?.line?.world_x_m ?? length / 2;
  return (
    <>
      {layers.grid3d ? <Grid length={length} width={width} /> : null}
      {layers.camera3d && world.camera !== null && !layers.compare ? <Recording camera={world.camera} /> : null}
      {layers.joints3d ? world.objects.map((o) => <Joints key={o.key} of={o} />) : null}
      {layers.ground3d ? world.objects.map((o) => <Standing key={o.key} of={o} />) : null}
      {layers.ballPath3d ? <BallPath world={world} /> : null}
      {layers.plane3d ? (
        <mesh position={[x, 1.22, width / 2]} rotation={[0, Math.PI / 2, 0]} renderOrder={3}>
          <planeGeometry args={[width, 2.44]} />
          <meshBasicMaterial color="#9cc7ff" transparent opacity={0.3} side={DoubleSide} depthWrite={false} />
        </mesh>
      ) : null}
      {layers.compare && world.camera !== null ? <ExactCamera camera={world.camera} /> : null}
    </>
  );
}

/** The frame itself, exactly where the 3D's camera draws the same thing. */
export function VideoOver({ scene }: SlotProps['overWorld']) {
  const on = useDev((s) => s.layers.compare === true);
  const video = useDev((s) => s.video);
  const difference = useDev((s) => s.difference);
  const [box, setBox] = useState<HTMLElement | null>(null);
  const [size, setSize] = useState<readonly [number, number]>([0, 0]);
  const parent = box?.parentElement ?? null;
  useEffect(() => {
    if (parent === null) return;
    const watch = new ResizeObserver(([entry]) => setSize([entry.contentRect.width, entry.contentRect.height]));
    watch.observe(parent);
    return () => watch.disconnect();
  }, [parent]);
  if (!on || scene.world.camera === null) return null;
  const { frame_width: w, frame_height: h } = scene.incident;
  const scale = Math.min(size[0] / w, size[1] / h);
  return (
    <img ref={setBox} className="dev-video" src={scene.frame_url} alt="" width={w * scale} height={h * scale}
      style={{ left: (size[0] - w * scale) / 2, top: (size[1] - h * scale) / 2, opacity: difference ? 1 : video, mixBlendMode: difference ? 'difference' : 'normal' }} />
  );
}
