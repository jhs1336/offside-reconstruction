/** The rebuilt incident in 3D, coloured by the mockup's theme. */
import { useEffect, useMemo, useRef, type ComponentRef, type RefObject } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Line, OrbitControls, Outlines } from '@react-three/drei';
import { PerspectiveCamera, Vector3 } from 'three';
import { Pitch } from '../../src/scene/Pitch';
import { orbitUp } from '../../src/scene/virtual-camera';
import { WorldGoals } from '../../src/scene/WorldGoals';
import { attackerByKey, attackers, ball, distance, lineX, paneAt, people, pitch, scene, useBodies, WHOLE_PLANE, type View } from './data';

export interface SceneTheme {
  readonly sky: string;
  readonly ground: string;
  /** The other mowing stripe (omit: plain). */
  readonly mown?: string;
  readonly line: string;
  readonly blue: string;
  readonly gold: string;
  readonly keeper: string;
  readonly plane: string;
  readonly planeOpacity?: number;
  /** Ink outline round everybody: a drawing rather than a render. */
  readonly ink?: string;
  readonly shadows?: boolean;
}

interface Pose {
  readonly position: readonly [number, number, number];
  readonly target: readonly [number, number, number];
  /** Degrees up and down, on a canvas `aspect` wide; narrower ones keep the width. */
  readonly fov: number;
  readonly aspect: number;
}
const camera = scene.world.camera!;
const UPRIGHT = [0, 1, 0] as const;
const POSES: Readonly<Record<View, Pose>> = {
  camera: { position: camera.position_m, target: camera.target_m!, fov: camera.fov_deg[1], aspect: 16 / 9 },
  behind: { position: [18.5, 5, 63], target: [9.9, 0.7, 38], fov: 20, aspect: 1.7 },
  line: { position: [lineX + 0.6, 2.3, 58], target: [lineX - 0.4, 0.85, 37], fov: 21, aspect: 1.7 },
  side: { position: [lineX + 1.2, 1.6, 240], target: [lineX + 1.2, 1.5, 37], fov: 1.9, aspect: 1.9 },
  top: { position: [9.5, 120, 42.02], target: [9.5, 0, 42], fov: 15, aspect: 1.4 },
};

/** The two close views stand by whoever is selected; they are set up for the most forward attacker. */
function poseFor(view: View, selected: string): Pose {
  const pose = POSES[view];
  if (view !== 'behind' && view !== 'line') return pose;
  const [a, b] = [attackerByKey(selected).point, attackers[0].point];
  const [dx, dz] = [(a[0] - b[0]) / 2, a[2] - b[2]];
  const by = ([x, y, z]: readonly [number, number, number]) => [x + dx, y, z + dz] as const;
  return { ...pose, position: by(pose.position), target: by(pose.target) };
}

/** The view's angle up and down on this canvas (degrees). */
function fovOf(pose: Pose, size: { readonly width: number; readonly height: number }, zoom: number): number {
  const across = Math.tan((pose.fov * Math.PI) / 360) * Math.max(1, pose.aspect / (size.width / size.height));
  return (2 * Math.atan(across / zoom) * 180) / Math.PI;
}

/** Keeps the distance's label (outside the canvas) over the middle of its line. */
export function LabelAt({ label, at }: { readonly label: RefObject<HTMLSpanElement | null>; readonly at: readonly [number, number, number] }) {
  const invalidate = useThree((s) => s.invalidate);
  useEffect(() => invalidate(), [at, invalidate]);
  useFrame(({ camera: cam, size }) => {
    if (label.current === null) return;
    cam.updateMatrixWorld();
    const p = new Vector3(...at).project(cam);
    const [x, y] = [((p.x + 1) / 2) * size.width, ((1 - p.y) / 2) * size.height];
    label.current.style.transform = `translate(${x}px, ${y}px) translate(-50%, 45%)`;
    label.current.style.visibility = p.z < 1 ? 'inherit' : 'hidden';
  });
  return null;
}

export function Rig({ view, selected, zoom, shift }: { readonly view: View; readonly selected: string; readonly zoom: number; readonly shift: readonly [number, number] }) {
  const cam = useThree((s) => s.camera) as PerspectiveCamera;
  const size = useThree((s) => s.size);
  const invalidate = useThree((s) => s.invalidate);
  const controls = useRef<ComponentRef<typeof OrbitControls> | null>(null);
  const move = useRef<{ t: number; from: Vector3; target: Vector3; fov: number } | null>(null);
  const first = useRef(true);
  const pose = useMemo(() => poseFor(view, selected), [view, selected]);
  const fov = fovOf(pose, size, zoom);

  useEffect(() => {
    cam.setViewOffset(size.width, size.height, shift[0] * size.width, shift[1] * size.height, size.width, size.height);
  }, [cam, size, shift]);

  useEffect(() => {
    const still = first.current || window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    first.current = false;
    // The recording camera leans a little: standing the same way lines the 3D up with the video.
    cam.up.set(...(view === 'camera' ? orbitUp(camera) : UPRIGHT));
    move.current = {
      t: still ? 1 : 0,
      from: cam.position.clone(),
      target: controls.current?.target.clone() ?? new Vector3(),
      fov: cam.fov,
    };
    invalidate();
  }, [cam, invalidate, view, pose, fov]);

  useFrame((_, delta) => {
    const m = move.current;
    if (m === null || controls.current === null) return;
    m.t = Math.min(1, m.t + Math.min(delta, 0.05) / 0.7);
    const e = 1 - (1 - m.t) ** 3;
    cam.position.lerpVectors(m.from, new Vector3(...pose.position), e);
    controls.current.target.lerpVectors(m.target, new Vector3(...pose.target), e);
    cam.fov = m.fov + (fov - m.fov) * e;
    const far = cam.position.distanceTo(controls.current.target);
    cam.near = Math.max(0.3, far * 0.15);
    cam.far = far + 300;
    cam.updateProjectionMatrix();
    controls.current.update();
    if (m.t === 1) move.current = null;
    invalidate();
  });

  return <OrbitControls ref={controls} makeDefault enableDamping={false} maxPolarAngle={Math.PI / 2 - 0.01} minDistance={3} maxDistance={260} />;
}

const STRIPE = 5.5;
const goals = scene.world.goals ?? [];

export function Scene3D({
  theme,
  view,
  selected,
  onSelect,
  offside = true,
  zoom = 1,
  shift = NO_SHIFT,
  showDistance = true,
  person,
  onPerson,
  wholePlane = false,
}: {
  readonly theme: SceneTheme;
  readonly view: View;
  readonly selected: string;
  readonly onSelect?: (key: string) => void;
  /** Draw the line, its pane and the margin: only once that step is reached. */
  readonly offside?: boolean;
  readonly zoom?: number;
  /** Slide the picture, as a share of the canvas, to leave room for what lies over it. */
  readonly shift?: readonly [number, number];
  readonly showDistance?: boolean;
  /** Anyone, not only the attackers: who is picked before the offside step. */
  readonly person?: string;
  readonly onPerson?: (key: string) => void;
  readonly wholePlane?: boolean;
}) {
  const bodies = useBodies();
  const a = attackerByKey(selected);
  const [x, y, z] = a.point;
  const pane = wholePlane ? WHOLE_PLANE : paneAt(selected);
  const label = useRef<HTMLSpanElement>(null);
  const middle = useMemo(() => [(x + lineX) / 2, y, z] as const, [x, y, z]);
  // Outlines are measured in the canvas's own pixels.
  const dpr = Math.min(2, Math.max(1, window.devicePixelRatio));
  return (
    <div style={{ position: 'relative', overflow: 'hidden', width: '100%', height: '100%' }}>
      <Canvas frameloop="demand" shadows={theme.shadows ? 'percentage' : false} dpr={[1, 2]} flat camera={{ position: [30, 7, 53], fov: 26 }} aria-label="3D reconstruction">
        <color attach="background" args={[theme.sky]} />
        <Rig view={view} selected={selected} zoom={zoom} shift={shift} />
        <hemisphereLight args={['#ffffff', theme.ground, theme.ink ? 3.2 : 1.7]} />
        <directionalLight
          position={[34, 30, 20]}
          intensity={theme.ink ? 0.4 : 2.2}
          castShadow={theme.shadows}
          shadow-mapSize={[2048, 2048]}
          shadow-camera-left={-30}
          shadow-camera-right={30}
          shadow-camera-top={30}
          shadow-camera-bottom={-30}
          shadow-bias={-0.0006}
          target-position={[10, 0, 42]}
        />
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[pitch.length / 2, -0.06, pitch.width / 2]}>
          <planeGeometry args={[600, 600]} />
          <meshBasicMaterial color={theme.ink ? theme.ground : theme.sky} />
        </mesh>
        <Pitch dimensions={pitch} groundColor={theme.ground} lineColor={theme.line} lineWidth={theme.ink ? 1.4 : 2} />
        {theme.mown
          ? Array.from({ length: 10 }, (_, i) => (
              <mesh key={i} rotation={[-Math.PI / 2, 0, 0]} position={[STRIPE * (2 * i + 0.5), -0.004, pitch.width / 2]} receiveShadow>
                <planeGeometry args={[STRIPE, pitch.width + 10]} />
                <meshStandardMaterial color={theme.mown} />
              </mesh>
            ))
          : null}
        {theme.ink ? (
          goals.flatMap((g) => g.members.map((m) => <Line key={g.side + m.name} points={[m.a_m, m.b_m] as [number, number, number][]} color={theme.ink} lineWidth={m.standard ? 3 : 1} />))
        ) : (
          <WorldGoals goals={goals} />
        )}
        {bodies
          ? people.map((p) => {
              const g = bodies.get(p.key);
              if (!g) return null;
              return (
                <mesh key={p.key} castShadow onClick={onPerson ? () => onPerson(p.key) : onSelect && attackerByKey(p.key).key === p.key ? () => onSelect(p.key) : undefined}>
                  <bufferGeometry>
                    <bufferAttribute attach="attributes-position" args={[g.positions, 3]} />
                    {g.normals ? <bufferAttribute attach="attributes-normal" args={[g.normals, 3]} /> : null}
                    <bufferAttribute attach="index" args={[g.indices, 1]} />
                  </bufferGeometry>
                  <meshStandardMaterial color={theme[p.kit]} roughness={0.8} />
                  {theme.ink || p.key === (offside ? selected : person) ? (
                    <Outlines thickness={(p.key === (offside ? selected : person) ? 2.4 : 1.2) * dpr} color={theme.ink ?? '#ffffff'} />
                  ) : null}
                </mesh>
              );
            })
          : null}
        <mesh position={[ball.x, 0.11, ball.z]} castShadow>
          <sphereGeometry args={[0.11, 24, 16]} />
          <meshStandardMaterial color="#ffffff" />
          {theme.ink ? <Outlines thickness={1.2 * dpr} color={theme.ink} /> : null}
        </mesh>
        {offside ? (
          <>
            <mesh position={[lineX, pane.height / 2, (pane.from + pane.to) / 2]} rotation={[0, Math.PI / 2, 0]}>
              <planeGeometry args={[pane.to - pane.from, pane.height]} />
              <meshBasicMaterial color={theme.plane} transparent opacity={theme.planeOpacity ?? 0.28} side={2} depthWrite={false} />
            </mesh>
            <Line points={[[lineX, 0.03, 0], [lineX, 0.03, pitch.width]]} color={theme.plane} lineWidth={4} />
            <Line
              points={[[lineX, 0, pane.from], [lineX, pane.height, pane.from], [lineX, pane.height, pane.to], [lineX, 0, pane.to]]}
              color={theme.plane}
              lineWidth={2}
            />
            <Line points={[[x, y, z], [lineX, y, z]]} color={theme.plane} lineWidth={4} depthTest={false} renderOrder={5} />
          </>
        ) : null}
        <LabelAt label={label} at={middle} />
      </Canvas>
      <span ref={label} className="scene-distance" hidden={!showDistance || !offside}>
        {distance(a.cm)}
      </span>
    </div>
  );
}
const NO_SHIFT = [0, 0] as const;
