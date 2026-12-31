/**
 * The same reconstruction by day, for the pages that need a scene of their
 * own instead of the app's viewer: the players in chosen shirts, mown grass,
 * painted lines and the sun. No footage is in it.
 */
import { useEffect, useMemo, useState } from 'react';
import { BufferGeometry, CanvasTexture, Float32BufferAttribute, Object3D, RepeatWrapping, SRGBColorSpace, Vector2 } from 'three';
import { dress, canDress, loadLook, type BodyLook } from '../../../src/bodies/dress';
import { kitMaterial, kitOf, type Kit } from '../../../src/bodies/kit-material';
import { markingsOf } from '../../../src/app/pitch';
import { scenePitch } from '../../../src/scene/incident-scene';
import type { Bodies, Call } from './calls';

export function useLook(): BodyLook | null {
  const [look, setLook] = useState<BodyLook | null>(null);
  useEffect(() => {
    let on = true;
    void loadLook().then((l) => { if (on) setLook(l); });
    return () => { on = false; };
  }, []);
  return look;
}

export interface Shirts {
  readonly attack: Kit | string;
  readonly defence: Kit | string;
  readonly keeper: Kit | string;
}
const kit = (k: Kit | string) => (typeof k === 'string' ? kitOf(k) : k);

/** `only`: just these (default: everyone). */
export function Players({ call, bodies, look, shirts, only, shadows = true }: {
  readonly call: Call; readonly bodies: Bodies; readonly look: BodyLook; readonly shirts: Shirts; readonly only?: readonly string[]; readonly shadows?: boolean;
}) {
  const paints = useMemo(() => ({ attack: kitMaterial(kit(shirts.attack)), defence: kitMaterial(kit(shirts.defence)), keeper: kitMaterial(kit(shirts.keeper)) }), [shirts]);
  useEffect(() => () => { for (const m of Object.values(paints)) m.dispose(); }, [paints]);
  const { selection } = call.scene;
  return bodies.placed.filter((b) => !only || only.includes(b.key)).map(({ key, geometry, offset }) => {
    if (!canDress(geometry, look)) return null;
    const { positions, normals } = dress(geometry, look);
    const { team } = selection.people.find((p) => p.key === key)!;
    return (
      <mesh key={key} position={[...offset]} material={paints[team === null ? 'keeper' : team === selection.attack.team ? 'attack' : 'defence']} castShadow={shadows}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[positions, 3]} />
          <bufferAttribute attach="attributes-normal" args={[normals, 3]} />
          <bufferAttribute attach="attributes-rest" args={[look.rest, 3]} />
          <bufferAttribute attach="index" args={[geometry.indices, 1]} />
        </bufferGeometry>
      </mesh>
    );
  });
}

/** Blades, close up: what keeps a flat green from looking like felt. `size` metres to a side, tiled. */
function blades(): CanvasTexture {
  const n = 512;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = n;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, n, n);
  // The same every time: a page should not look different on each visit.
  let seed = 7;
  const random = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  for (let i = 0; i < 9000; i += 1) {
    const [x, y, l] = [random() * n, random() * n, 4 + random() * 9];
    ctx.strokeStyle = random() > 0.5 ? `rgb(20 50 10 / ${0.05 + random() * 0.16})` : `rgb(255 255 215 / ${0.1 + random() * 0.4})`;
    ctx.lineWidth = 0.8 + random();
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + (random() - 0.5) * 5, y - l);
    ctx.stroke();
  }
  const texture = new CanvasTexture(canvas);
  texture.wrapS = texture.wrapT = RepeatWrapping;
  texture.colorSpace = SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

const REACH = 420;
export function Grass({ call, light, dark }: { readonly call: Call; readonly light: string; readonly dark: string }) {
  const pitch = scenePitch(call.scene.world.dimensions);
  const band = pitch.penaltyAreaDepth / 3;
  const texture = useMemo(blades, []);
  const far = useMemo(() => { const t = texture.clone(); t.repeat = new Vector2(REACH / 3, REACH / 3); t.needsUpdate = true; return t; }, [texture]);
  const near = useMemo(() => { const t = texture.clone(); t.repeat = new Vector2(band / 3, REACH / 3); t.needsUpdate = true; return t; }, [texture, band]);
  return (
    <>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[pitch.length / 2, 0, pitch.width / 2]} receiveShadow>
        <planeGeometry args={[REACH, REACH]} />
        <meshStandardMaterial color={light} map={far} roughness={1} />
      </mesh>
      {Array.from({ length: Math.ceil(pitch.length / band / 2) }, (_, i) => (
        <mesh key={i} rotation={[-Math.PI / 2, 0, 0]} position={[band * (2 * i + 0.5), 0.003, pitch.width / 2]} receiveShadow>
          <planeGeometry args={[band, pitch.width + 8]} />
          <meshStandardMaterial color={dark} map={near} roughness={1} polygonOffset polygonOffsetFactor={-1} polygonOffsetUnits={-1} />
        </mesh>
      ))}
    </>
  );
}

/** The painted lines, 12 cm wide. */
export function Lines({ call, colour }: { readonly call: Call; readonly colour: string }) {
  const geometry = useMemo(() => {
    const at: number[] = [];
    const index: number[] = [];
    for (const { points } of markingsOf(scenePitch(call.scene.world.dimensions))) {
      const first = at.length / 3;
      points.forEach(([x, z], i) => {
        const [a, b] = [points[Math.max(0, i - 1)], points[Math.min(points.length - 1, i + 1)]];
        const n = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
        const [dx, dz] = [((b[0] - a[0]) / n) * 0.06, ((b[1] - a[1]) / n) * 0.06];
        const over = i === 0 ? -1 : i === points.length - 1 ? 1 : 0;
        at.push(x - dz + dx * over, 0.012, z + dx + dz * over, x + dz + dx * over, 0.012, z - dx + dz * over);
        const k = first + 2 * i;
        // Facing up: they are lit from above.
        if (i > 0) index.push(k - 2, k, k - 1, k - 1, k, k + 1);
      });
    }
    const g = new BufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute(at, 3));
    g.setAttribute('normal', new Float32BufferAttribute(at.map((_, i) => (i % 3 === 1 ? 1 : 0)), 3));
    g.setIndex(index);
    return g;
  }, [call]);
  return <mesh geometry={geometry} receiveShadow><meshStandardMaterial color={colour} roughness={1} polygonOffset polygonOffsetFactor={-3} polygonOffsetUnits={-3} /></mesh>;
}

export function Sun({ at, from = [26, 34, 24], strength = 2.6, reach = 34 }: { readonly at: readonly [number, number]; readonly from?: readonly [number, number, number]; readonly strength?: number; readonly reach?: number }) {
  const target = useMemo(() => new Object3D(), []);
  return (
    <>
      <hemisphereLight args={['#eaf4ff', '#5c7d3c', 1.7]} />
      <primitive object={target} position={[at[0], 0, at[1]]} />
      <directionalLight
        position={[at[0] + from[0], from[1], at[1] + from[2]]} target={target} intensity={strength} color="#fff4dc" castShadow
        shadow-mapSize={[4096, 4096]} shadow-camera-left={-reach} shadow-camera-right={reach} shadow-camera-top={reach} shadow-camera-bottom={-reach} shadow-camera-far={140} shadow-bias={-0.0004} shadow-radius={3}
      />
    </>
  );
}
