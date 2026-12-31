/**
 * The pitch the page scrolls through: a real reconstruction by day, with
 * words painted on the grass. Each is painted as pitchside adverts are:
 * stretched over the ground so that from one camera, and from nowhere else,
 * it stands upright and reads.
 */
import { useEffect, useMemo, useRef, useState, type RefObject } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import {
  BufferGeometry, CanvasTexture, Float32BufferAttribute, PerspectiveCamera, SRGBColorSpace, Vector3, type Group, type MeshStandardMaterial,
} from 'three';
import { ease, positionOf, poseShot, recordingShot, shotAt, type Shot } from '../../src/app/incident/flight-path';
import { distance } from '../../src/app/format';
import type { Stage } from '../../src/app/incident/views';
import { projectionMatrix } from '../../src/scene/virtual-camera';
import { WorldGoals } from '../../src/scene/WorldGoals';
import type { Bodies, Call } from '../_shared/landing/calls';
import { Grass, Lines, Players, Sun, useLook, type Shirts } from '../_shared/landing/Daylight';

export const ORANGE = '#ff5a1f';
const SKY = '#dbe8ee';
const PAINT = '#fbfdf5';
const SHIRTS: Shirts = {
  attack: { shirt: '#ffffff', shorts: '#20283c', socks: '#ffffff' },
  defence: { shirt: '#2347b8', shorts: '#2347b8', socks: '#2347b8' },
  keeper: { shirt: '#f0c419', shorts: '#20283c', socks: '#f0c419' },
};
const PLANE = 2.44;
/** The page's stops: the TV camera, beside the first words, along the line, above. A move takes most of the way between two. */
const MOVES = [[0.14, 0.76], [1.14, 0.76], [2.14, 0.76]] as const;
export const STOPS = MOVES.length;

interface Size { readonly width: number; readonly height: number }
const small = (s: Size) => s.width < 760;

function stageOf(call: Call): Stage {
  const { selection, world } = call.scene;
  const [x, , z] = call.attackers[0].leading.point.world_m;
  return {
    camera: world.camera, side: 1, upfield: selection.attack.direction === 'left' ? 1 : -1, focus: [x, z], lineX: call.line.world_x_m, decider: call.line3d.at,
    people: world.objects.filter((o) => o.key !== 'ball').map((o) => [o.position_m[0], o.position_m[2]]),
  };
}
const DEG = Math.PI / 180;
function shotsFor(call: Call, size: Size): readonly Shot[] {
  const { width: w, height: h } = size;
  const stage = stageOf(call);
  const phone = small(size);
  // The TV frame, laid so that the play is in the upper half and the grass in front of it is free.
  const k = phone ? w / 430 : Math.max(w / 1280, h / 760);
  const frame = phone ? { x: w / 2 - 800 * k, y: h * 0.33 - 400 * k, width: 1280 * k, height: 720 * k } : { x: w / 2 - 655 * k, y: h * 0.285 - 350 * k, width: 1280 * k, height: 720 * k };
  const about = (target: readonly [number, number, number], azimuth: number, elevation: number, far: number, focal: number, centre: readonly [number, number]): Shot =>
    ({ target, azimuth: azimuth * DEG, elevation: elevation * DEG, distance: far, focal, centre, lean: [0, 0] });
  const across = Math.min(w, h * 1.5);
  return [
    recordingShot(call.scene.world.camera!, frame, stage.focus),
    phone ? about([15, 0, 46], 62, 24, 42, w * 1.9, [w * 0.5, h * 0.33]) : about([14.5, 0, 48], 74, 21, 34, across * 1.15, [w * 0.56, h * 0.5]),
    // As good as on the line, so that the plane is seen from its edge and hides nobody.
    poseShot({ position: [stage.lineX - 0.16, 2.15, stage.focus[1] + 15.5], target: [stage.lineX - 0.1, 0.85, stage.focus[1]], fov: 21, aspect: 1.7 }, phone ? { x: 0, y: h * 0.02, width: w, height: h * 0.56 } : { x: w * 0.14, y: -h * 0.04, width: w * 0.86, height: h }),
    about([phone ? 12 : 21, 0, phone ? 44 : 45], 0, 89.4, 90, (phone ? w / 31 : Math.min(w / 78, h / 45)) * 90, [w * (phone ? 0.5 : 0.62), h * (phone ? 0.34 : 0.5)]),
  ];
}
function place(cam: PerspectiveCamera, shot: Shot, size: Size) {
  cam.position.set(...positionOf(shot));
  cam.up.set(shot.lean[0], 1, shot.lean[1]).normalize();
  cam.lookAt(...shot.target);
  cam.updateMatrixWorld();
  [cam.near, cam.far] = [Math.max(0.3, shot.distance * 0.05), shot.distance + 420];
  cam.projectionMatrix.copy(projectionMatrix({ focal: shot.focal, cx: shot.centre[0], cy: shot.centre[1], width: size.width, height: size.height, lensK: 0 }, cam.near, cam.far));
  cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
}

const FONT = (px: number) => `900 ${px}px Anybody`;
/** The words, as tightly as they go, worn a little where the grass has grown through. */
function lettering(lines: readonly string[]): { readonly texture: CanvasTexture; readonly aspect: number } {
  const px = 260;
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d')!;
  const set = () => { ctx.font = FONT(px); ctx.fontStretch = 'ultra-expanded'; ctx.textBaseline = 'alphabetic'; };
  set();
  const wide = Math.max(...lines.map((l) => ctx.measureText(l).width));
  [canvas.width, canvas.height] = [Math.ceil(wide) + 20, Math.ceil(px * 0.98 * lines.length + px * 0.12)];
  set();
  ctx.fillStyle = '#fff';
  lines.forEach((l, i) => ctx.fillText(l, 10, px * (0.8 + 0.98 * i)));
  ctx.globalCompositeOperation = 'destination-out';
  let seed = 11;
  const random = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  for (let i = 0; i < canvas.width * 2.2; i += 1) {
    ctx.fillStyle = `rgb(0 0 0 / ${0.08 + random() * 0.4})`;
    ctx.fillRect(random() * canvas.width, random() * canvas.height, 1 + random() * 2, 3 + random() * 9);
  }
  const texture = new CanvasTexture(canvas);
  texture.colorSpace = SRGBColorSpace;
  texture.anisotropy = 16;
  return { texture, aspect: canvas.width / canvas.height };
}
interface Words {
  readonly lines: readonly string[];
  /** On the canvas of its own stop, in CSS pixels: from here, this wide. */
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly stop: number;
  /** Painted from this far along the page (stops). */
  readonly from: number;
}
function wordsFor({ width: w, height: h }: Size): readonly Words[] {
  if (small({ width: w, height: h })) {
    return [
      { lines: ['Hard to', 'tell from', 'here'], x: w * 0.05, y: h * 0.445, width: w * 0.72, stop: 0, from: -1 },
      { lines: ['Easy', 'from here'], x: w * 0.05, y: h * 0.415, width: w * 0.9, stop: 2, from: 1.3 },
      { lines: ['Now yours'], x: w * 0.3, y: h * 0.05, width: w * 0.64, stop: 3, from: 2.3 },
    ];
  }
  return [
    { lines: ['Hard to tell', 'from here'], x: w * 0.21, y: h * 0.555, width: Math.min(w * 0.66, h * 1.28), stop: 0, from: -1 },
    { lines: ['Easy from here'], x: w * 0.3, y: h * 0.72, width: w * 0.62, stop: 2, from: 1.3 },
    { lines: ['Now', 'yours'], x: w * 0.68, y: h * 0.13, width: w * 0.215, stop: 3, from: 2.3 },
  ];
}
/** The grass each part of the words covers, seen from their stop. */
function Painting({ words, shots, size, at }: { readonly words: Words; readonly shots: readonly Shot[]; readonly size: Size; readonly at: RefObject<number> }) {
  const paint = useRef<MeshStandardMaterial>(null);
  const { texture, aspect } = useMemo(() => lettering(words.lines), [words]);
  const geometry = useMemo(() => {
    const cam = new PerspectiveCamera();
    place(cam, shots[words.stop], size);
    const { focal, centre } = shots[words.stop];
    const [columns, rows] = [48, 32];
    const height = words.width / aspect;
    const points: number[] = [];
    const uv: number[] = [];
    const index: number[] = [];
    for (let r = 0; r <= rows; r += 1) {
      for (let c = 0; c <= columns; c += 1) {
        const [u, v] = [c / columns, r / rows];
        const ray = new Vector3((words.x + u * words.width - centre[0]) / focal, -(words.y + v * height - centre[1]) / focal, -1).applyQuaternion(cam.quaternion);
        // Nothing is painted on the sky.
        const far = ray.y < -1e-4 ? (cam.position.y - 0.015) / -ray.y : 300;
        points.push(cam.position.x + ray.x * far, 0.015, cam.position.z + ray.z * far);
        uv.push(u, 1 - v);
        const i = r * (columns + 1) + c;
        if (c < columns && r < rows) index.push(i, i + columns + 1, i + 1, i + 1, i + columns + 1, i + columns + 2);
      }
    }
    const g = new BufferGeometry();
    g.setAttribute('position', new Float32BufferAttribute(points, 3));
    g.setAttribute('normal', new Float32BufferAttribute(points.map((_, i) => (i % 3 === 1 ? 1 : 0)), 3));
    g.setAttribute('uv', new Float32BufferAttribute(uv, 2));
    g.setIndex(index);
    return g;
  }, [words, shots, size, aspect]);
  useEffect(() => () => { geometry.dispose(); texture.dispose(); }, [geometry, texture]);
  useFrame(() => { if (paint.current) paint.current.opacity = ease((at.current - words.from) / 0.4); }, -0.5);
  return (
    <mesh geometry={geometry} receiveShadow renderOrder={1}>
      <meshStandardMaterial ref={paint} map={texture} color={PAINT} transparent roughness={1} side={2} depthWrite={false} polygonOffset polygonOffsetFactor={-5} polygonOffsetUnits={-5} />
    </mesh>
  );
}

function Travel({ call, shots, size, at, wanted, look, tag, plane }: {
  readonly call: Call; readonly shots: readonly Shot[]; readonly size: Size;
  readonly at: RefObject<number>; readonly wanted: RefObject<number>; readonly look: RefObject<{ x: number; y: number; held: boolean }>;
  readonly tag: RefObject<HTMLSpanElement | null>; readonly plane: RefObject<Group | null>;
}) {
  const invalidate = useThree((s) => s.invalidate);
  const [still] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  useEffect(() => invalidate());
  useFrame(({ camera }, delta) => {
    const dt = Math.min(delta, 0.05);
    // It follows the page a little behind it, so that a wheel's steps are not felt.
    const goal = still ? Math.round(wanted.current) : wanted.current;
    const gap = goal - at.current;
    at.current = still || Math.abs(gap) < 0.0005 ? goal : at.current + gap * (1 - Math.exp(-dt * 7));
    // Let go, or carried on, it looks where the page does again.
    const l = look.current;
    if (!l.held && Math.abs(gap) > 0.02) { l.x *= Math.exp(-dt * 6); l.y *= Math.exp(-dt * 6); }
    const shot = shotAt(shots, MOVES, at.current);
    const cam = camera as PerspectiveCamera;
    place(cam, { ...shot, azimuth: shot.azimuth - l.x, elevation: Math.min(89.4 * DEG, Math.max(3 * DEG, shot.elevation + l.y)) }, size);

    const up = ease((at.current - 1.3) / 0.45);
    if (plane.current) {
      plane.current.visible = up > 0;
      plane.current.scale.set(1, Math.max(0.004, up), 1);
    }
    const label = tag.current;
    if (label !== null) {
      const [x, y, z] = call.attackers[0].leading.point.world_m;
      const p = new Vector3((x + call.line.world_x_m) / 2, y, z).project(cam);
      label.style.transform = `translate(${((p.x + 1) / 2) * size.width}px, ${((1 - p.y) / 2) * size.height}px) translate(-50%, 9px)`;
      label.style.opacity = String(ease((at.current - 1.6) / 0.25));
    }
    if (Math.abs(goal - at.current) > 0.0005 || l.held) invalidate();
  }, -1);
  return null;
}

/** Tells the canvas that the page moved. */
function Nudge({ into }: { readonly into: RefObject<() => void> }) {
  const invalidate = useThree((s) => s.invalidate);
  useEffect(() => { into.current = () => invalidate(); }, [into, invalidate]);
  return null;
}

export function Pitch({ call, bodies, wanted, nudge, onReady }: {
  readonly call: Call; readonly bodies: Bodies;
  /** How far down the page the visitor is, in stops. */
  readonly wanted: RefObject<number>;
  readonly nudge: RefObject<() => void>;
  readonly onReady: () => void;
}) {
  const root = useRef<HTMLDivElement>(null);
  const body = useLook();
  const [size, setSize] = useState<Size | null>(null);
  const [lettered, setLettered] = useState(false);
  const at = useRef(wanted.current);
  const look = useRef({ x: 0, y: 0, held: false });
  const tag = useRef<HTMLSpanElement>(null);
  const plane = useRef<Group>(null);
  useEffect(() => {
    const el = root.current!;
    // A phone's address bar comes and goes: the pitch is not painted again for that.
    const measure = () => setSize((s) => (s !== null && s.width === el.clientWidth && Math.abs(s.height - el.clientHeight) < 90 ? s : { width: el.clientWidth, height: el.clientHeight }));
    const sized = new ResizeObserver(measure);
    sized.observe(el);
    return () => sized.disconnect();
  }, []);
  useEffect(() => {
    let on = true;
    void document.fonts.load("900 100px Anybody", 'Hard').catch(() => undefined).then(() => { if (on) setLettered(true); });
    return () => { on = false; };
  }, []);
  const shots = useMemo(() => (size === null ? null : shotsFor(call, size)), [call, size]);
  const words = useMemo(() => (size === null ? [] : wordsFor(size)), [size]);
  const a = call.attackers[0];
  const [x, y, z] = a.leading.point.world_m;
  const lineX = call.line.world_x_m;
  const { width } = call.scene.world.dimensions;
  const ball = call.scene.selection.ball!.world_m!;
  const ready = body !== null && lettered && size !== null && shots !== null;
  useEffect(() => { if (ready) { const timer = setTimeout(onReady, 120); return () => clearTimeout(timer); } }, [ready, onReady]);

  const drag = useRef<readonly [number, number] | null>(null);
  return (
    <div
      ref={root} className="pitch"
      onPointerDown={(e) => { if (e.button === 0) { drag.current = [e.clientX, e.clientY]; look.current.held = true; e.currentTarget.setPointerCapture(e.pointerId); nudge.current(); } }}
      onPointerMove={(e) => {
        if (drag.current === null) return;
        look.current.x += (e.clientX - drag.current[0]) * 0.004;
        look.current.y += (e.clientY - drag.current[1]) * 0.003;
        drag.current = [e.clientX, e.clientY];
      }}
      onPointerUp={() => { drag.current = null; look.current.held = false; }}
      onPointerCancel={() => { drag.current = null; look.current.held = false; }}
    >
      {ready ? (
        <Canvas frameloop="demand" shadows="percentage" dpr={[1, 2]} flat aria-hidden="true">
          <color attach="background" args={[SKY]} />
          <fog attach="fog" args={[SKY, 95, 260]} />
          <Travel call={call} shots={shots} size={size} at={at} wanted={wanted} look={look} tag={tag} plane={plane} />
          <Nudge into={nudge} />
          <Sun at={[14, 44]} from={[-22, 30, 18]} />
          <Grass call={call} light="#73a03f" dark="#649236" />
          <Lines call={call} colour={PAINT} />
          <WorldGoals goals={call.scene.world.goals ?? []} />
          {words.map((w) => <Painting key={w.lines[0]} words={w} shots={shots} size={size} at={at} />)}
          <Players call={call} bodies={bodies} look={body} shirts={SHIRTS} />
          <mesh position={[ball[0], 0.11, ball[2]]} castShadow><sphereGeometry args={[0.11, 24, 16]} /><meshStandardMaterial color="#ffffff" /></mesh>
          <group ref={plane} visible={false}>
            {/* It ends in front of the players, where the page looks along it: further on it would fill the picture. */}
            <mesh position={[lineX, PLANE / 2, (z + 5) / 2]} rotation={[0, Math.PI / 2, 0]} renderOrder={2}><planeGeometry args={[z + 5, PLANE]} /><meshBasicMaterial color={ORANGE} transparent opacity={0.3} side={2} depthWrite={false} /></mesh>
            <mesh position={[lineX, 0.03, width / 2]} rotation={[-Math.PI / 2, 0, 0]} renderOrder={3}><planeGeometry args={[0.09, width]} /><meshBasicMaterial color={ORANGE} /></mesh>
            <mesh position={[(x + lineX) / 2, y, z]} renderOrder={4}><boxGeometry args={[Math.abs(x - lineX), 0.045, 0.045]} /><meshBasicMaterial color={ORANGE} depthTest={false} transparent /></mesh>
          </group>
        </Canvas>
      ) : null}
      <span ref={tag} className="pitch__tag" aria-hidden="true">{distance(a.margin_m)}</span>
    </div>
  );
}
