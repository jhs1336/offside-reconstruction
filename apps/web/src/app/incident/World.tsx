/** The 3D: the pitch under floodlights, everyone's body with their number, and the offside plane from touchline to touchline. */
import { memo, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState, type ComponentProps, type MouseEvent, type Ref, type RefObject } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Line, Outlines } from '@react-three/drei';
import {
  BufferGeometry, CanvasTexture, Color, Float32BufferAttribute, Object3D, PerspectiveCamera, Raycaster, SRGBColorSpace, Vector2, Vector3,
  type Group, type Mesh, type Scene, type WebGLRenderer,
} from 'three';
import { geometryKey, type BodyGeometry } from '../../bodies/glb';
import { vertexColours, type Thresholds } from '../../bodies/confidence';
import { canDress, dress, loadLook, type BodyLook } from '../../bodies/dress';
import { kitMaterial, kitOf } from '../../bodies/kit-material';
import type { AttackerMargin } from '../../offside/offside-api';
import { cameraSide, sceneBall, sceneFigures, scenePitch, worldBodies, type SceneFigure } from '../../scene/incident-scene';
import type { PitchDimensions } from '../../scene/pitch-dimensions';
import { Player } from '../../scene/Player';
import { WorldGoals } from '../../scene/WorldGoals';
import type { FinalScene } from '../../world/scene-api';
import { BALL_KEY } from '../../selection/selection';
import { DevSlot } from '../dev/slots';
import { distance } from '../format';
import { badgeOf, paintOf, type Teams } from '../people';
import { markingsOf, type P2 } from '../pitch';
import { Boundary } from '../ui/Boundary';
import { Alert, Button } from '../ui/controls';
import { laidOut, paintOfDistance, tagBox, type Box } from './distances';
import { FlyRig, type Flying } from './FlyRig';
import { subjectAt, thingsOf, whole } from './focus';
import { Rig, type Closer } from './Rig';
import { drawTag } from './tags';
import { poseOf, type P3, type Stage, type View } from './views';

export const PLANE_HEIGHT = 2.44;
const SIZE = 220;

export interface WorldLook {
  readonly sky: string;
  readonly grass: string;
  readonly plain: string;
}
export interface Line3d {
  /** The offside line, along the pitch. */
  readonly x: number;
  /** The system's own, when the user moved it. */
  readonly own: number | null;
  /** What it stands at, up to its top (null: where the user put it). */
  readonly at: readonly [number, number, number] | null;
}
export const FLOODLIT: WorldLook = { sky: '#131416', grass: '#3a6444', plain: '#35383e' };

/** The ground as light falls on it: bright round the play, gone by the far half. Mown in the usual bands. */
function groundTexture(grass: boolean, look: WorldLook, middle: P2, band: number): CanvasTexture {
  const n = 2048;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = n;
  const ctx = canvas.getContext('2d')!;
  const k = n / SIZE;
  ctx.fillStyle = grass ? look.grass : look.plain;
  ctx.fillRect(0, 0, n, n);
  ctx.fillStyle = grass ? 'rgb(255 255 255 / 4.5%)' : 'rgb(255 255 255 / 2%)';
  for (let x = -40 * band; x < SIZE; x += 2 * band) ctx.fillRect(n / 2 + (x - middle[0]) * k, 0, band * k, n);
  const sky = new Color(look.sky).getStyle().match(/[\d.]+/g)!.slice(0, 3).join(' ');
  const light = ctx.createRadialGradient(n / 2, n / 2, 14 * k, n / 2, n / 2, 88 * k);
  for (const [at, alpha] of [[0, 0], [0.3, 0.12], [0.6, 0.5], [0.85, 0.88], [1, 1]] as const) light.addColorStop(at, `rgb(${sky} / ${alpha})`);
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

/** The painted lines, dimming with the light: as paint 12 cm wide, and as hair lines on top. */
function paintLines(pitch: PitchDimensions, middle: P2, sky: string) {
  const lines = markingsOf(pitch).map((m) => {
    const points: [number, number, number][] = [];
    m.points.forEach(([x, z], i) => {
      const before = m.points[i - 1];
      const n = !before || !m.straight ? 1 : 24;
      for (let j = 1; j <= n; j += 1) {
        const t = j / n;
        points.push(before ? [before[0] + (x - before[0]) * t, 0.012, before[1] + (z - before[1]) * t] : [x, 0.012, z]);
      }
    });
    const colours = points.map(([x, , z]) => {
      const t = Math.min(1, Math.max(0, (Math.hypot(x - middle[0], z - middle[1]) - 14) / 74));
      return new Color('#eef1ee').lerp(new Color(sky), t ** 1.15);
    });
    return { id: m.id, points, colours };
  });
  const positions: number[] = [];
  const colours: number[] = [];
  const index: number[] = [];
  for (const { points, colours: c } of lines) {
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
  const paint = new BufferGeometry();
  paint.setAttribute('position', new Float32BufferAttribute(positions, 3));
  paint.setAttribute('color', new Float32BufferAttribute(colours, 3));
  paint.setIndex(index);
  return { lines, paint };
}

const NO_SHIFT = [0, 0] as const;
interface Spot {
  x: number;
  y: number;
  shown: boolean;
}
/** A distance to the line: from the part of the body that is furthest forward. */
interface Measured {
  readonly key: string;
  readonly text: string;
  readonly main: boolean;
  readonly pointed: boolean;
  readonly from: readonly [number, number, number];
}
/** Keeps what is written over the 3D (outside the canvas) where it belongs. */
function Anchors({ at, spots, elements, measured, lineX, written }: {
  /** The top of everyone's head, for their number. */
  readonly at: ReadonlyMap<string, readonly [number, number, number]>;
  readonly spots: RefObject<Map<string, Spot>>;
  readonly elements: RefObject<Map<string, HTMLElement>>;
  readonly measured: readonly Measured[];
  readonly lineX: number;
  /** Where the distances were written last. */
  readonly written: RefObject<ReadonlyMap<string, Box>>;
}) {
  const invalidate = useThree((s) => s.invalidate);
  useEffect(() => invalidate(), [at, measured, lineX, invalidate]);
  useFrame(({ camera, size }) => {
    camera.updateMatrixWorld();
    spots.current.clear();
    const seen = (p3: readonly [number, number, number]): Spot => {
      const p = new Vector3(...p3).project(camera);
      return {
        x: ((p.x + 1) / 2) * size.width,
        y: ((1 - p.y) / 2) * size.height,
        shown: p.z < 1 && Math.abs(p.x) < 1.05 && Math.abs(p.y) < 1.05,
      };
    };
    const put = (el: HTMLElement | undefined, transform: string | null) => {
      if (!el) return;
      if (transform !== null) el.style.transform = transform;
      el.style.visibility = transform !== null ? 'inherit' : 'hidden';
    };
    const tags: Box[] = [];
    for (const [key, p3] of at) {
      const spot = seen(p3);
      spots.current.set(key, spot);
      const el = elements.current.get(key);
      if (el && spot.shown) tags.push(tagBox(spot.x, spot.y - 5));
      put(el, spot.shown ? `translate(${spot.x}px, ${spot.y}px) translate(-50%, -130%)` : null);
    }
    written.current = laidOut(measured.flatMap(({ key, text, main, pointed, from: [x, y, z] }) => {
      const spot = seen([(x + lineX) / 2, y, z]);
      return spot.shown ? [{ key, text, main, pointed, x: spot.x, y: spot.y }] : [];
    }), tags);
    for (const { key } of measured) {
      const box = written.current.get(key);
      put(elements.current.get(toLine(key)), box ? `translate(${box.x + box.width / 2}px, ${box.y}px) translateX(-50%)` : null);
    }
  });
  return null;
}

/** The element with somebody's distance, beside the one with their number. */
const toLine = (key: string) => `${key} to the line`;

/** `onLost`: the graphics card dropped it, as it does when a model needs all its memory. */
function Keep({ into, onLost }: { readonly onLost: () => void; readonly into: RefObject<{ gl: WebGLRenderer; scene: Scene; camera: PerspectiveCamera } | null> }) {
  const { gl, scene, camera } = useThree();
  useEffect(() => {
    into.current = { gl, scene, camera: camera as PerspectiveCamera };
  }, [into, gl, scene, camera]);
  useEffect(() => {
    const canvas = gl.domElement;
    canvas.addEventListener('webglcontextlost', onLost);
    return () => canvas.removeEventListener('webglcontextlost', onLost);
  }, [gl, onLost]);
  return null;
}

function Plane({ x, width, colour, range }: { readonly x: number; readonly width: number; readonly colour: string; readonly range: number }) {
  const fade = useMemo(fadeTexture, []);
  const edge = (points: [number, number, number][], thick: number, opacity = 1) => <Line points={points} color={colour} lineWidth={thick} transparent={opacity < 1} opacity={opacity} />;
  return (
    <>
      <mesh position={[x, PLANE_HEIGHT / 2, width / 2]} rotation={[0, Math.PI / 2, 0]} renderOrder={2}>
        <planeGeometry args={[width, PLANE_HEIGHT]} />
        <meshBasicMaterial color={colour} alphaMap={fade} transparent opacity={0.52} side={2} depthWrite={false} />
      </mesh>
      {/* How far off the line could be for whoever is looked at. */}
      {range > 0 ? (
        <mesh position={[x, 0.016, width / 2]} rotation={[-Math.PI / 2, 0, 0]}>
          <planeGeometry args={[2 * range, width]} />
          <meshBasicMaterial color={colour} transparent opacity={0.1} depthWrite={false} />
        </mesh>
      ) : null}
      {edge([[x, 0.03, 0], [x, 0.03, width]], 3)}
      {edge([[x, PLANE_HEIGHT, 0], [x, PLANE_HEIGHT, width]], 1, 0.6)}
      {edge([[x, 0, 0], [x, PLANE_HEIGHT, 0]], 1.5)}
      {edge([[x, 0, width], [x, PLANE_HEIGHT, width]], 1.5)}
    </>
  );
}

/** Marks the measured spot. Seen from close by it shrinks, so that it does not cover what it marks. */
function Dot({ at, size, colour, order }: { readonly at: P3; readonly size: number; readonly colour: string; readonly order: number }) {
  const dot = useRef<Mesh>(null);
  useFrame(({ camera }) => {
    // Half of the picture's height, in metres there.
    const half = camera.position.distanceTo(dot.current!.position) / camera.projectionMatrix.elements[5];
    dot.current!.scale.setScalar(Math.min(1, half / 3));
  });
  return (
    <mesh ref={dot} position={[...at]} renderOrder={order}>
      <sphereGeometry args={[size, 12, 8]} />
      <meshBasicMaterial color={colour} depthTest={false} transparent />
    </mesh>
  );
}

/** What the bodies are dressed with, once it is wanted and loaded (undefined: still loading). Without it they are drawn plain. */
function useLook(wanted: boolean): BodyLook | null | undefined {
  const [look, setLook] = useState<BodyLook | null | undefined>(undefined);
  useEffect(() => {
    if (!wanted) return;
    let live = true;
    loadLook().then((l) => { if (live) setLook(l); }, () => { if (live) setLook(null); });
    return () => { live = false; };
  }, [wanted]);
  return wanted ? look : null;
}

function Body({ geometry, offset, colour, lit, unsure, look }: {
  readonly geometry: BodyGeometry;
  readonly offset: readonly [number, number, number];
  readonly colour: string;
  /** Thickness of the outline round them (0: none). */
  readonly lit: number;
  /** Show how sure each part is instead of the team's colour. */
  readonly unsure: Thresholds | null;
  /** Dress them as a footballer with this (null: the body exactly as reconstructed, in one colour). */
  readonly look: BodyLook | null;
}) {
  const colours = useMemo(() => (unsure !== null && geometry.confidence !== null ? vertexColours(geometry.confidence, unsure) : null), [unsure, geometry]);
  const dressed = look !== null && colours === null && canDress(geometry, look) ? dress(geometry, look) : null;
  const inKit = dressed !== null;
  const kit = useMemo(() => (inKit ? kitMaterial(kitOf(colour)) : null), [inKit, colour]);
  useEffect(() => () => kit?.dispose(), [kit]);
  if (look !== null && dressed !== null && kit !== null) {
    return (
      <mesh key={`${geometryKey(geometry)}-kit`} position={[...offset]} material={kit} castShadow>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[dressed.positions, 3]} />
          <bufferAttribute attach="attributes-normal" args={[dressed.normals, 3]} />
          <bufferAttribute attach="attributes-rest" args={[look.rest, 3]} />
          <bufferAttribute attach="index" args={[geometry.indices, 1]} />
        </bufferGeometry>
        {lit > 0 ? <Outlines thickness={lit} color="#ffffff" /> : null}
      </mesh>
    );
  }
  return (
    <mesh key={`${geometryKey(geometry)}-${colours !== null}`} position={[...offset]} castShadow>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[geometry.positions, 3]} />
        {geometry.normals ? <bufferAttribute attach="attributes-normal" args={[geometry.normals, 3]} /> : null}
        {colours ? <bufferAttribute attach="attributes-color" args={[colours, 3]} /> : null}
        <bufferAttribute attach="index" args={[geometry.indices, 1]} />
      </bufferGeometry>
      <meshStandardMaterial color={colours ? '#ffffff' : colour} vertexColors={colours !== null} roughness={0.62} />
      {lit > 0 ? <Outlines thickness={lit} color="#ffffff" /> : null}
    </mesh>
  );
}

/** The top of a figure: where its number goes. */
function headOf(f: SceneFigure): readonly [number, number, number] {
  const [x, y, z] = f.position;
  if (f.body === null) return [x, y + 1.86, z];
  const p = f.body.positions;
  let top = 1;
  for (let i = 4; i < p.length; i += 3) if (p[i] > p[top]) top = i;
  return [p[top - 1] + f.bodyOffset[0], p[top] + f.bodyOffset[1] + 0.06, p[top + 1] + f.bodyOffset[2]];
}

export interface WorldDisplay {
  readonly plane: boolean;
  readonly distance: boolean;
  readonly numbers: boolean;
  readonly grass: boolean;
  readonly lineColour: string;
  /** Colour the bodies by how sure each part is. */
  readonly unsure: boolean;
  /** Draw them as footballers, rather than as the bare reconstructed bodies. */
  readonly kit: boolean;
}
export interface WorldHandle {
  /** The 3D as it is on screen, with its numbers. */
  readonly picture: () => HTMLCanvasElement | null;
  /** Where it is on screen. */
  readonly place: () => DOMRect | null;
  /** One step back out from what was double-clicked. False: it was not closer to anything. */
  readonly back: () => boolean;
}

const NOBODY = new Map<string, BodyGeometry>();
const NONE: readonly AttackerMargin[] = [];

const Drawn = memo(function Drawn({ onLost, scene, meshes, teams, view, turn = 0, line, attacker, others = NONE, current, hover, display, look = FLOODLIT, shift = NO_SHIFT, fly = null, onPick, onHover, ref }: {
  readonly onLost: () => void;
  readonly scene: FinalScene;
  readonly meshes: ReadonlyMap<string, BodyGeometry> | null;
  readonly teams: Teams;
  readonly view: View;
  /** Changes when the same view is asked for again: back to its place. */
  readonly turn?: number;
  /** Null: not that far yet. */
  readonly line: Line3d | null;
  /** Whose distance to the line is drawn, and whose are drawn with it, more quietly. */
  readonly attacker: AttackerMargin | null;
  readonly others?: readonly AttackerMargin[];
  readonly current: string | null;
  readonly hover: string | null;
  readonly display: WorldDisplay;
  readonly look?: WorldLook;
  /** Slide the picture, as a share of the canvas, to leave room for what lies over it. */
  readonly shift?: readonly [number, number];
  /** Fly in from the footage, instead of being there. */
  readonly fly?: Flying | null;
  readonly onPick: (key: string) => void;
  readonly onHover: (key: string | null) => void;
  readonly ref?: Ref<WorldHandle>;
}) {
  const { selection, world } = scene;
  const pitch = useMemo(() => scenePitch(world.dimensions), [world.dimensions]);
  const figures = useMemo(() => sceneFigures(selection, null, worldBodies(world, meshes ?? NOBODY), world), [selection, world, meshes]);
  const ball = useMemo(() => sceneBall(selection, null, world), [selection, world]);
  const people = useMemo(() => new Map(selection.people.map((p) => [p.key, p])), [selection]);
  const spread = figures.map((f): P2 => [f.position[0], f.position[2]]);
  const mean = (i: 0 | 1, otherwise: number) => (spread.length ? spread.reduce((sum, p) => sum + p[i], 0) / spread.length : otherwise);
  // To a metre, so that a small correction does not paint the ground again.
  const middleKey = `${Math.round(mean(0, pitch.length / 2))},${Math.round(mean(1, pitch.width / 2))}`;
  const middle = useMemo(() => middleKey.split(',').map(Number) as unknown as P2, [middleKey]);
  const side = cameraSide(world.camera?.position_m[2] ?? null, pitch);
  const upfield = (selection.attack.direction === null ? middle[0] < pitch.length / 2 : selection.attack.direction === 'left') ? 1 : -1;

  const from = attacker?.leading.point.world_m ?? null;
  const standing = figures.find((f) => f.key === current)?.position ?? null;
  const focus: P2 = line !== null && from !== null ? [from[0], from[2]] : standing !== null ? [standing[0], standing[2]] : middle;
  // To half a metre: a view keeps still while the numbers settle.
  const half = (v: number) => Math.round(v * 2) / 2;
  const stageKey = JSON.stringify([half(focus[0]), half(focus[1]), line === null ? half(focus[0]) : Math.round(line.x * 20) / 20, line?.at?.map(half) ?? null]);
  const asked = `${view} ${turn} ${line === null} ${fly === null}`;
  /** Somebody picked with a click in the 3D is only picked: the view stays where it stood. Going to them takes two clicks. */
  const [stay, setStay] = useState<{ readonly stageKey: string; readonly asked: string; readonly current: string } | null>(null);
  const staying = stay !== null && stay.asked === asked && stay.current === current;
  if (stay !== null && !staying) setStay(null);
  const standKey = staying ? stay.stageKey : stageKey;
  const pickHere = (key: string) => {
    if (key !== current) setStay({ stageKey: standKey, asked, current: key });
    onPick(key);
  };
  const { pose, stage } = useMemo(() => {
    const [fx, fz, lineX, decider] = JSON.parse(standKey) as [number, number, number, P3 | null];
    const at: Stage = { camera: world.camera, side, upfield, focus: [fx, fz], lineX, decider, people: figures.map((f) => [f.position[0], f.position[2]]) };
    return { pose: poseOf(view, at), stage: at };
    // `figures` only frames the view from above; people moving must not move the camera. `turn` asks again.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view, turn, standKey, side, upfield, world.camera]);

  const ground = useMemo(() => groundTexture(display.grass, look, middle, pitch.penaltyAreaDepth / 3), [display.grass, look, middle, pitch]);
  const lines = useMemo(() => paintLines(pitch, middle, look.sky), [pitch, middle, look]);
  const target = useMemo(() => new Object3D(), []);
  const dpr = Math.min(2, Math.max(1, window.devicePixelRatio));
  const showPlane = line !== null && display.plane;
  const [flownTo, setFlownTo] = useState(false);
  const showDistance = showPlane && display.distance && from !== null && (fly === null || flownTo);
  const unsure = useMemo<Thresholds | null>(() => (display.unsure ? { high: 0.6, medium: 0.25 } : null), [display.unsure]);

  // --- closer to what is double-clicked ------------------------------------------
  const things = useMemo(() => thingsOf(figures, ball), [figures, ball]);
  const lineX = showPlane ? line.x : null;
  // Looking along the line, side on or from above is what those views are for: closer, they still do.
  const around = view === 'camera' || view === 'behind' ? things : null;
  const [closer, setCloser] = useState<Closer | null>(null);
  const [was, setWas] = useState({ asked, current });
  if (was.asked !== asked || was.current !== current) {
    setWas({ asked, current });
    // Whoever is picked next, other than here, is looked at from just as near.
    const next = closer !== null && current !== closer.subject.key ? things.find((t) => t.key === current) : undefined;
    if (was.asked !== asked) setCloser(null);
    else if (next && !staying) setCloser({ subject: whole(next, lineX), back: null, things: around });
  }
  const back = () => {
    if (closer === null) return false;
    const { subject } = closer;
    const all = subject.close ? things.find((t) => t.key === subject.key) : undefined;
    setCloser(all ? { subject: whole(all, lineX), back: null, things: null } : null);
    return true;
  };
  const goCloser = (e: MouseEvent) => {
    const t = three.current;
    if (t === null || solids.current === null || fly !== null) return;
    const r = t.gl.domElement.getBoundingClientRect();
    const at = new Raycaster();
    at.setFromCamera(new Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), t.camera);
    const { ray } = at;
    const [hit] = at.intersectObject(solids.current, true);
    let on: Object3D | null = hit?.object ?? null;
    while (on !== null && on.userData.key === undefined) on = on.parent;
    const subject = subjectAt(ray, on === null ? null : { key: on.userData.key as string, point: hit.point.toArray() }, things, closer?.subject ?? null, Math.tan((t.camera.fov * Math.PI) / 360), middle, lineX);
    if (subject === null) back();
    // Along the way it was seen: nothing was in front of it there.
    else setCloser({ subject, back: around === null ? null : ray.origin.clone().sub(new Vector3(...subject.target)).normalize().toArray(), things: around });
  };

  const loadedLook = useLook(display.kit);
  const bodyLook = loadedLook ?? null;
  const solids = useRef<Group | null>(null);
  const plane = useRef<Group | null>(null);
  const obstacles = useMemo(() => [
    ...figures.map((f): P2 => [f.position[0], f.position[2]]),
    ...(world.goals ?? []).flatMap((g) => g.members.flatMap(({ a_m: a, b_m: b }): P2[] => [0, 0.5, 1].map((t) => [a[0] + (b[0] - a[0]) * t, a[2] + (b[2] - a[2]) * t]))),
  ], [figures, world.goals]);

  const anchors = useMemo(() => new Map(figures.map((f) => [f.key, headOf(f)] as const)), [figures]);
  const measured = useMemo<readonly Measured[]>(
    () => (showDistance && attacker !== null ? [attacker, ...others] : []).map((a) => ({ key: a.key, text: distance(a.margin_m), main: a === attacker, pointed: a.key === hover, from: a.leading.point.world_m })),
    [showDistance, attacker, others, hover],
  );
  const written = useRef<ReadonlyMap<string, Box>>(new Map());
  const elements = useRef(new Map<string, HTMLElement>());
  const spots = useRef(new Map<string, Spot>());
  const three = useRef<{ gl: WebGLRenderer; scene: Scene; camera: PerspectiveCamera } | null>(null);
  const hold = (key: string) => (el: HTMLElement | null) => {
    if (el) elements.current.set(key, el);
    return () => void elements.current.delete(key);
  };

  useImperativeHandle(ref, () => ({
    back,
    place: () => three.current?.gl.domElement.getBoundingClientRect() ?? null,
    picture: () => {
      const t = three.current;
      if (t === null) return null;
      // Larger than on screen when it is shown small there.
      const before = t.gl.getPixelRatio();
      const from3d = t.gl.domElement;
      t.gl.setPixelRatio(Math.max(before, Math.min(4, 1920 / from3d.clientWidth)));
      t.gl.render(t.scene, t.camera);
      const out = document.createElement('canvas');
      [out.width, out.height] = [from3d.width, from3d.height];
      const ctx = out.getContext('2d')!;
      ctx.drawImage(from3d, 0, 0);
      const k = from3d.width / from3d.clientWidth;
      t.gl.setPixelRatio(before);
      t.gl.render(t.scene, t.camera);
      if (display.numbers) {
        for (const p of selection.people) {
          const s = spots.current.get(p.key);
          if (s?.shown) drawTag(ctx, s.x * k, (s.y - 6) * k, badgeOf(p), paintOf(p, teams), k, p.key === current);
        }
      }
      for (const { key, text, main } of measured) {
        const box = written.current.get(key);
        if (box) drawTag(ctx, (box.x + box.width / 2) * k, (box.y + box.height) * k, text, paintOfDistance(main, display.lineColour), (main ? 1.25 : 1) * k);
      }
      return out;
    },
  }));

  return (
    <div
      className="world"
      onDoubleClick={(e) => { if (!(e.target as Element).closest('button')) goCloser(e); }}
    >
      <Canvas frameloop="demand" shadows="percentage" dpr={[1, 2]} flat camera={{ position: [...pose.position], fov: 26 }} aria-label="3D reconstruction">
        <color attach="background" args={[look.sky]} />
        {fly !== null && world.camera !== null ? (
          <FlyRig
            {...fly} ready={(!display.kit || loadedLook !== undefined) && (scene.bodies === null || meshes !== null)} camera={world.camera} pose={pose} stage={stage} pitch={pitch} sky={look.sky}
            solids={solids} plane={plane} obstacles={obstacles} onLine={() => setFlownTo(true)}
          />
        ) : <Rig pose={pose} camera={view === 'camera' ? world.camera : null} shift={shift} closer={closer} />}
        <Keep into={three} onLost={onLost} />
        <hemisphereLight args={['#f4f7ff', '#2c4433', 1.25]} />
        <primitive object={target} position={[middle[0], 0, middle[1]]} />
        <directionalLight
          position={[middle[0] + upfield * 24, 36, middle[1] + side * 26]} target={target} intensity={2.1} color="#fff6e6" castShadow
          shadow-mapSize={[4096, 4096]} shadow-camera-left={-34} shadow-camera-right={34} shadow-camera-top={34} shadow-camera-bottom={-34}
          shadow-bias={-0.0005} shadow-radius={3}
        />
        {/* From behind, so that everyone stands clear of the dark. */}
        <directionalLight position={[-upfield * 20, 16, -side * 46]} intensity={1.5} color="#cfe0ff" />
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[middle[0], 0, middle[1]]}>
          <planeGeometry args={[SIZE, SIZE]} />
          <meshBasicMaterial key={ground.uuid} map={ground} />
        </mesh>
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[middle[0], 0.006, middle[1]]} receiveShadow>
          <planeGeometry args={[80, 80]} />
          <shadowMaterial transparent opacity={0.38} depthWrite={false} />
        </mesh>
        <mesh geometry={lines.paint}><meshBasicMaterial vertexColors side={2} /></mesh>
        {/* A hair line on top keeps the far ones from breaking up. */}
        {lines.lines.map((l) => <Line key={l.id} points={l.points} vertexColors={l.colours} lineWidth={1} transparent opacity={0.55} />)}
        <WorldGoals goals={world.goals ?? []} />
        <group ref={solids}>
          {figures.map((f) => {
            const paint = paintOf(people.get(f.key)!, teams);
            const lit = fly !== null ? 0 : f.key === current ? 1.7 : f.key === hover ? 1.1 : 0;
            return (
              <group
                key={f.key}
                userData={{ key: f.key }}
                onClick={(e) => { if (e.delta < 5) { e.stopPropagation(); pickHere(f.key); } }}
                onPointerOver={(e) => { e.stopPropagation(); onHover(f.key); }}
                onPointerOut={() => onHover(null)}
              >
                {f.body !== null
                  ? <Body geometry={f.body} offset={f.bodyOffset} colour={paint.fill} lit={lit * dpr} unsure={unsure} look={bodyLook} />
                  : <Player position={[...f.position]} rotation={[...f.rotation]} teamColor={paint.fill} />}
                {f.body === null && lit > 0 ? (
                  <mesh position={[f.position[0], 0.03, f.position[2]]} rotation={[-Math.PI / 2, 0, 0]}>
                    <ringGeometry args={[0.55, 0.62, 40]} />
                    <meshBasicMaterial color="#ffffff" />
                  </mesh>
                ) : null}
              </group>
            );
          })}
          {ball !== null ? (
            <>
              <mesh userData={{ key: BALL_KEY }} position={[...ball.position]} castShadow onClick={(e) => { if (e.delta < 5) { e.stopPropagation(); pickHere(BALL_KEY); } }}>
                <sphereGeometry args={[0.11, 24, 16]} />
                <meshStandardMaterial color="#ffffff" roughness={0.5} />
              </mesh>
              {ball.raised ? <Line points={[[ball.position[0], 0.02, ball.position[2]], [...ball.position]]} color="#ffffff" lineWidth={1} dashed dashSize={0.15} gapSize={0.1} /> : null}
            </>
          ) : null}
        </group>
        <group ref={plane}>
          {showPlane ? <Plane x={line.x} width={pitch.width} colour={display.lineColour} range={attacker?.uncertainty.range_m ?? 0} /> : null}
          {showPlane && line.own !== null ? <Line points={[[line.own, 0.03, 0], [line.own, 0.03, pitch.width]]} color="#ffffff" lineWidth={1.5} dashed dashSize={0.6} gapSize={0.4} /> : null}
        </group>
        {line !== null ? measured.map(({ key, main, from: at }) => (
          <group key={key}>
            <Line points={[[...at], [line.x, at[1], at[2]]]} color={display.lineColour} lineWidth={main ? 3 : 1.5} transparent opacity={main ? 1 : 0.8} depthTest={false} renderOrder={main ? 5 : 3} />
            <Dot at={at} size={main ? 0.05 : 0.035} colour={display.lineColour} order={main ? 6 : 4} />
          </group>
        )) : null}
        <Anchors at={anchors} spots={spots} elements={elements} measured={measured} lineX={line?.x ?? 0} written={written} />
        {__DEV_TOOLS__ ? <DevSlot name="world" scene={scene} /> : null}
      </Canvas>
      {__DEV_TOOLS__ ? <DevSlot name="overWorld" scene={scene} /> : null}
      {display.numbers ? selection.people.map((p) => {
        const paint = paintOf(p, teams);
        return (
          <span key={p.key} ref={hold(p.key)} className="tag tag--world" data-on={p.key === current || undefined} data-open={p.key === hover || undefined} style={{ background: paint.fill, color: paint.ink }}>
            {badgeOf(p)}
          </span>
        );
      }) : null}
      {measured.map(({ key, text, main }) => {
        const paint = paintOfDistance(main, display.lineColour);
        return <span key={key} ref={hold(toLine(key))} className="distance distance--world" data-other={!main || undefined} style={{ background: paint.fill, color: paint.ink }}>{text}</span>;
      })}
      {closer !== null ? <button type="button" className="bar world__out" onClick={back}>Zoom out<kbd>Esc</kbd></button> : null}
    </div>
  );
});

/** The 3D, or why it is not there: the footage and the answer go on without it. */
export function World(props: Omit<ComponentProps<typeof Drawn>, 'onLost'>) {
  const [lost, setLost] = useState(false);
  const { fly } = props;
  const drop = useCallback(() => {
    setLost(true);
    // There is nothing to fly through: it lands at once.
    fly?.onEnd();
  }, [fly]);
  const instead = (again: () => void) => (
    <div className="world empty">
      <Alert title="The 3D stopped"><p>The graphics card could not draw it. The footage and the answer are not affected.</p><Button onClick={again}>Show it again</Button></Alert>
    </div>
  );
  if (lost) return instead(() => setLost(false));
  return <Boundary onError={fly?.onEnd} instead={(_, again) => instead(again)}><Drawn {...props} onLost={drop} /></Boundary>;
}
