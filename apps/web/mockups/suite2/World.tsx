/** The 3D: the pitch under floodlights, everyone's body with their number, and the offside plane from touchline to touchline. */
import { memo, useEffect, useMemo, useRef, type RefObject } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Line, Outlines } from '@react-three/drei';
import { BufferGeometry, CanvasTexture, Color, Float32BufferAttribute, SRGBColorSpace, Vector3 } from 'three';
import { WorldGoals } from '../../src/scene/WorldGoals';
import { attackerByKey, attackers, ball, distance, lineX, people, pitch, scene, useBodies, type View } from '../_shared/data';
import { partOf } from '../_shared/flow/facts';
import { LabelAt, Rig } from '../_shared/Scene3D';
import { PLANE_HEIGHT } from './camera';
import { markings } from './markings';
import { badgeOf, KIT_INK, KITS, type Display } from './use-ui';

const DARK = '#131416';
const SIZE = 220;
const MIDDLE = [16, 36] as const;
type P3 = [number, number, number];

/** The ground as light falls on it: bright round the play, gone by the far half. Mown in the usual bands. */
function groundTexture(grass: boolean): CanvasTexture {
  const n = 2048;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = n;
  const ctx = canvas.getContext('2d')!;
  const k = n / SIZE;
  ctx.fillStyle = grass ? '#3a6444' : '#35383e';
  ctx.fillRect(0, 0, n, n);
  const bandWidth = pitch.penaltyAreaDepth / 3;
  ctx.fillStyle = grass ? 'rgb(255 255 255 / 4.5%)' : 'rgb(255 255 255 / 2%)';
  for (let x = -20 * bandWidth; x < SIZE; x += 2 * bandWidth) ctx.fillRect(n / 2 + (x - MIDDLE[0]) * k, 0, bandWidth * k, n);
  const light = ctx.createRadialGradient(n / 2, n / 2, 14 * k, n / 2, n / 2, 88 * k);
  for (const [at, alpha] of [[0, 0], [0.3, 0.12], [0.6, 0.5], [0.85, 0.88], [1, 1]] as const) light.addColorStop(at, `rgb(19 20 22 / ${alpha})`);
  ctx.fillStyle = light;
  ctx.fillRect(0, 0, n, n);
  const texture = new CanvasTexture(canvas);
  texture.colorSpace = SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}
/** White at the bottom, fading up: the plane is firmest where it meets the grass. */
function fadeTexture(): CanvasTexture {
  const canvas = document.createElement('canvas');
  [canvas.width, canvas.height] = [2, 128];
  const ctx = canvas.getContext('2d')!;
  const g = ctx.createLinearGradient(0, 128, 0, 0);
  g.addColorStop(0, '#b0b0b0');
  g.addColorStop(1, '#303030');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 2, 128);
  return new CanvasTexture(canvas);
}

/** The painted lines, dimming with the light. */
const LINES = markings.map((m) => {
  const points: P3[] = [];
  m.points.forEach(([x, z], i) => {
    const before = m.points[i - 1];
    const n = !before || m.points.length > 8 ? 1 : 24;
    for (let j = 1; j <= n; j += 1) {
      const t = j / n;
      points.push(before ? [before[0] + (x - before[0]) * t, 0.012, before[1] + (z - before[1]) * t] : [x, 0.012, z]);
    }
  });
  const colours = points.map(([x, , z]) => {
    const t = Math.min(1, Math.max(0, (Math.hypot(x - MIDDLE[0], z - MIDDLE[1]) - 14) / 74));
    return new Color('#eef1ee').lerp(new Color(DARK), t ** 1.15);
  });
  return { id: m.id, points, colours };
});
/** The same lines as paint: flat on the grass, 12 cm wide, so that they narrow with the pitch. */
const PAINT = (() => {
  const positions: number[] = [];
  const colours: number[] = [];
  const index: number[] = [];
  for (const { points, colours: c } of LINES) {
    const first = positions.length / 3;
    points.forEach(([x, , z], i) => {
      const [a, b] = [points[Math.max(0, i - 1)], points[Math.min(points.length - 1, i + 1)]];
      const length = Math.hypot(b[0] - a[0], b[2] - a[2]) || 1;
      const [nx, nz] = [(-(b[2] - a[2]) / length) * 0.06, ((b[0] - a[0]) / length) * 0.06];
      // The ends run on by half a width, so that corners meet.
      const over = i === 0 ? -0.06 : i === points.length - 1 ? 0.06 : 0;
      const [ox, oz] = [((b[0] - a[0]) / length) * over, ((b[2] - a[2]) / length) * over];
      positions.push(x + nx + ox, 0.01, z + nz + oz, x - nx + ox, 0.01, z - nz + oz);
      for (let k = 0; k < 2; k += 1) colours.push(c[i].r, c[i].g, c[i].b);
      if (i > 0) {
        const at = first + 2 * i;
        index.push(at - 2, at - 1, at, at - 1, at + 1, at);
      }
    });
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new Float32BufferAttribute(positions, 3));
  g.setAttribute('color', new Float32BufferAttribute(colours, 3));
  g.setIndex(index);
  return g;
})();

/** Keeps the numbers (outside the canvas) over people's heads. */
function Numbers({ tags, heads }: { readonly tags: RefObject<Map<string, HTMLElement>>; readonly heads: ReadonlyMap<string, P3> }) {
  const invalidate = useThree((s) => s.invalidate);
  useEffect(() => invalidate(), [heads, invalidate]);
  useFrame(({ camera, size }) => {
    camera.updateMatrixWorld();
    for (const [key, el] of tags.current) {
      const at = heads.get(key);
      if (!at) continue;
      const p = new Vector3(...at).project(camera);
      el.style.transform = `translate(${((p.x + 1) / 2) * size.width}px, ${((1 - p.y) / 2) * size.height}px) translate(-50%, -130%)`;
      el.style.visibility = p.z < 1 && Math.abs(p.x) < 1.05 && Math.abs(p.y) < 1.05 ? 'inherit' : 'hidden';
    }
  });
  return null;
}

function Plane({ colour, range }: { readonly colour: string; readonly range: number }) {
  const fade = useMemo(fadeTexture, []);
  const w = pitch.width;
  const edge = (points: P3[], width: number, opacity = 1) => <Line points={points} color={colour} lineWidth={width} transparent={opacity < 1} opacity={opacity} />;
  return (
    <>
      <mesh position={[lineX, PLANE_HEIGHT / 2, w / 2]} rotation={[0, Math.PI / 2, 0]} renderOrder={2}>
        <planeGeometry args={[w, PLANE_HEIGHT]} />
        <meshBasicMaterial color={colour} alphaMap={fade} transparent opacity={0.52} side={2} depthWrite={false} />
      </mesh>
      {/* How far off the line could be for whoever is selected. */}
      <mesh position={[lineX, 0.016, w / 2]} rotation={[-Math.PI / 2, 0, 0]}>
        <planeGeometry args={[2 * range, w]} />
        <meshBasicMaterial color={colour} transparent opacity={0.1} depthWrite={false} />
      </mesh>
      {edge([[lineX, 0.03, 0], [lineX, 0.03, w]], 3)}
      {edge([[lineX, PLANE_HEIGHT, 0], [lineX, PLANE_HEIGHT, w]], 1, 0.6)}
      {edge([[lineX, 0, 0], [lineX, PLANE_HEIGHT, 0]], 1.5)}
      {edge([[lineX, 0, w], [lineX, PLANE_HEIGHT, w]], 1.5)}
    </>
  );
}

export const World = memo(function World({ view, selected, current, hover, offside, display, zoom = 1, onPick, onHover }: {
  readonly view: View;
  /** The attacker the offside picture is about, and where the close views stand. */
  readonly selected: string;
  readonly current: string;
  readonly hover: string | null;
  readonly offside: boolean;
  readonly display: Display;
  readonly zoom?: number;
  readonly onPick: (key: string) => void;
  readonly onHover: (key: string | null) => void;
}) {
  const bodies = useBodies();
  const ground = useMemo(() => groundTexture(display.grass), [display.grass]);
  const heads = useMemo(() => {
    const at = new Map<string, P3>();
    bodies?.forEach((g, key) => {
      let top = 1;
      for (let i = 1; i < g.positions.length; i += 3) if (g.positions[i] > g.positions[top]) top = i;
      at.set(key, [g.positions[top - 1], g.positions[top] + 0.06, g.positions[top + 1]]);
    });
    return at;
  }, [bodies]);
  const tags = useRef(new Map<string, HTMLElement>());
  const label = useRef<HTMLSpanElement>(null);
  const a = attackerByKey(selected);
  const [x, y, z] = a.point;
  const middle = useMemo(() => [(x + lineX) / 2, y, z] as const, [x, y, z]);
  const dpr = Math.min(2, Math.max(1, window.devicePixelRatio));
  const pickable = (key: string) => !offside || attackers.some((p) => p.key === key);
  const showPlane = offside && display.plane;
  return (
    <div className="s2-world">
      <Canvas frameloop="demand" shadows="percentage" dpr={[1, 2]} flat camera={{ position: [30, 7, 53], fov: 26 }} aria-label="3D reconstruction">
        <color attach="background" args={[DARK]} />
        <Rig view={view} selected={selected} zoom={zoom} shift={NO_SHIFT} />
        <hemisphereLight args={['#f4f7ff', '#2c4433', 1.25]} />
        <directionalLight
          position={[36, 34, 66]} intensity={2.1} color="#fff6e6" castShadow
          shadow-mapSize={[4096, 4096]} shadow-camera-left={-30} shadow-camera-right={30} shadow-camera-top={30} shadow-camera-bottom={-30}
          shadow-bias={-0.0005} shadow-radius={3} target-position={[12, 0, 42]}
        />
        {/* From behind, so that everyone stands clear of the dark. */}
        <directionalLight position={[-20, 16, -10]} intensity={1.5} color="#cfe0ff" />
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[MIDDLE[0], 0, MIDDLE[1]]}>
          <planeGeometry args={[SIZE, SIZE]} />
          <meshBasicMaterial key={String(display.grass)} map={ground} />
        </mesh>
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[16, 0.006, 36]} receiveShadow>
          <planeGeometry args={[70, 80]} />
          <shadowMaterial transparent opacity={0.38} depthWrite={false} />
        </mesh>
        <mesh geometry={PAINT}><meshBasicMaterial vertexColors side={2} /></mesh>
        {/* A hair line on top keeps the far ones from breaking up. */}
        {LINES.map((l) => <Line key={l.id} points={l.points} vertexColors={l.colours} lineWidth={1} transparent opacity={0.55} />)}
        <WorldGoals goals={scene.world.goals ?? []} />
        {bodies ? people.map((p) => {
          const g = bodies.get(p.key);
          if (!g) return null;
          const lit = p.key === current ? 1.7 : p.key === hover ? 1.1 : 0;
          return (
            <mesh
              key={p.key}
              castShadow
              onClick={(e) => { if (e.delta < 5 && pickable(p.key)) { e.stopPropagation(); onPick(p.key); } }}
              onPointerOver={(e) => { e.stopPropagation(); onHover(p.key); }}
              onPointerOut={() => onHover(null)}
            >
              <bufferGeometry>
                <bufferAttribute attach="attributes-position" args={[g.positions, 3]} />
                {g.normals ? <bufferAttribute attach="attributes-normal" args={[g.normals, 3]} /> : null}
                <bufferAttribute attach="index" args={[g.indices, 1]} />
              </bufferGeometry>
              <meshStandardMaterial color={KITS[p.kit]} roughness={0.62} />
              {lit > 0 ? <Outlines thickness={lit * dpr} color="#ffffff" /> : null}
            </mesh>
          );
        }) : null}
        <mesh position={[ball.x, 0.11, ball.z]} castShadow>
          <sphereGeometry args={[0.11, 24, 16]} />
          <meshStandardMaterial color="#ffffff" roughness={0.5} />
        </mesh>
        {showPlane ? <Plane colour={display.lineColour} range={a.rangeCm / 100} /> : null}
        {showPlane && display.distance ? (
          <>
            <Line points={[[x, y, z], [lineX, y, z]]} color={display.lineColour} lineWidth={3} depthTest={false} renderOrder={5} />
            <mesh position={[x, y, z]} renderOrder={6}>
              <sphereGeometry args={[0.05, 12, 8]} />
              <meshBasicMaterial color={display.lineColour} depthTest={false} transparent />
            </mesh>
          </>
        ) : null}
        <LabelAt label={label} at={middle} />
        {bodies ? <Numbers tags={tags} heads={heads} /> : null}
      </Canvas>
      {bodies && display.numbers ? people.map((p) => (
        <span
          key={p.key}
          ref={(el) => { if (el) tags.current.set(p.key, el); return () => void tags.current.delete(p.key); }}
          className="s2-tag s2-tag--world"
          data-on={p.key === current || undefined}
          data-open={p.key === hover || undefined}
          style={{ background: KITS[p.kit], color: KIT_INK[p.kit] }}
        >
          {badgeOf(p.key)}
          {p.key === hover && p.key !== current ? <span>{partOf(p.key)}</span> : null}
        </span>
      )) : null}
      <span ref={label} className="s2-distance s2-distance--world" hidden={!showPlane || !display.distance}>{distance(a.cm)}</span>
    </div>
  );
});
const NO_SHIFT = [0, 0] as const;
