/**
 * Flies the 3D's camera out of the footage, and lays the footage over the
 * 3D while it does (`photo.ts`).
 *
 * Each frame is drawn in three goes: the 3D as always; everyone's body once
 * more, only for how far away it is; and then the picture on screen, where
 * every pixel is looked up in the photograph by the spot of the world it
 * shows (a body, the grass, or the stands, taken as walls round the pitch).
 * At the start the camera is the recording one, so that this gives the frame
 * itself back, pixel for pixel, whatever the bodies or the calibration are
 * worth. The 3D then comes through from the play outwards.
 */
import { useEffect, useMemo, useRef, type RefObject } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import {
  Color, DepthTexture, DoubleSide, FramebufferTexture, LinearFilter, Matrix3, Matrix4, Mesh, MeshBasicMaterial, OrthographicCamera,
  PerspectiveCamera, PlaneGeometry, Scene, ShaderMaterial, SRGBColorSpace, Vector2, Vector3, Vector4, WebGLRenderTarget, type Group,
} from 'three';
import { cameraWorldMatrix, intrinsicsOf, projectionMatrix } from '../../scene/virtual-camera';
import type { WorldCamera } from '../../world/world-api';
import type { P2 } from '../pitch';
import { clearWay, coveredAt, ease, fitted, poseShot, positionOf, recordingShot, shotAt, shotsBetween, TIMING, type FlightKind, type Rect } from './flight-path';
import type { Photo } from './photo';
import type { Pose, Stage } from './views';

export interface Flying {
  readonly kind: FlightKind;
  /** Null while it is being made. */
  readonly photo: Photo | null;
  /** Off it goes. Until then everything is drawn once, unseen, so that nothing has to be made ready on the way. */
  readonly going: boolean;
  /** Where the frame lies on the canvas now, and where the 3D will (null: not on screen). */
  readonly from: () => Rect | null;
  readonly to: () => Rect | null;
  readonly onReady: () => void;
  /** Each frame: how much of the canvas is still covered. */
  readonly onCover: (covered: Rect) => void;
  readonly onEnd: () => void;
}

/** Bodies and the ball are drawn into this layer too: what the photograph is laid over, besides the pitch. */
const SOLID = 1;
/** Frames drawn unseen before the start. */
const WARM = 4;
/** The stands begin this far outside the lines (m). */
const STANDS = 5;
/** How soft the photograph's edge is as it gives way (m), and how far it reaches. */
const SOFT = 9;
const REACH = 95;

const VERTEX = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;
const FRAGMENT = /* glsl */ `
uniform sampler2D tScene, tFrame, tEmpty, tBodies, tSeen;
uniform vec2 canvas;
// The camera now: focal length and where straight ahead is; the frame's middle, half its diagonal squared, and the lens.
uniform vec3 eye;
uniform vec4 lens;
uniform vec2 depths;
uniform mat4 toWorld;
// The recording camera: rotation, place, focal length and principal point, frame size and lens.
uniform mat3 turn;
uniform vec3 stand;
uniform vec3 shot;
uniform vec3 frame;
uniform vec2 seenDepths;
uniform vec4 walls;
uniform vec2 play;
uniform vec3 dark;
// How far the 3D has come through (m from the play), how much of the people is off the grass, and how much of the world past the frame shows.
uniform float spread, emptied, beyond;
varying vec2 vUv;

float away(float depth, vec2 d) { return d.x * d.y / (d.y - depth * (d.y - d.x)); }

// No blurred seam where neighbouring pixels show far apart spots of the frame.
vec3 look(sampler2D t, vec2 at, vec2 dx, vec2 dy) { return textureGrad(t, at, dx, dy).rgb; }

void main() {
  vec2 p = vec2(vUv.x, 1.0 - vUv.y) * canvas;
  vec2 off = p - lens.xy;
  vec2 q = lens.xy + off / max(0.4, 1.0 + lens.w * dot(off, off) / lens.z);
  vec2 at = vec2(q.x, canvas.y - q.y) / canvas;
  vec3 made = texture2D(tScene, at).rgb;

  // The spot of the world this pixel shows.
  vec3 ray = mat3(toWorld) * vec3((q.x - eye.y) / eye.x, -(q.y - eye.z) / eye.x, -1.0);
  vec3 from = toWorld[3].xyz;
  float depth = texture2D(tBodies, at).r;
  bool body = depth < 1.0;
  float far;
  if (body) far = away(depth, depths);
  else {
    vec2 wall = max((walls.xy - from.xz) / ray.xz, (walls.zw - from.xz) / ray.xz);
    far = min(wall.x, wall.y);
    if (far <= 0.0) far = 500.0;
    if (ray.y < 0.0) far = min(far, -from.y / ray.y);
  }
  vec3 spot = from + ray * far;

  // Where that is in the frame.
  vec3 c = turn * (spot - stand);
  vec2 flat_ = shot.yz + shot.x * c.xy / c.z;
  vec2 d = flat_ - 0.5 * frame.xy;
  float s2 = dot(frame.xy, frame.xy) / 4.0;
  vec2 px = 0.5 * frame.xy + d * 2.0 / (1.0 + sqrt(max(0.0, 1.0 - 4.0 * frame.z * dot(d, d) / s2)));
  vec2 uv = vec2(px.x, frame.y - px.y) / frame.xy;
  vec2 dx = dFdx(uv), dy = dFdy(uv);
  float jump = max(length(dx * frame.xy), length(dy * frame.xy));
  float calm = min(1.0, 6.0 / max(jump, 1e-6));
  dx *= calm;
  dy *= calm;
  vec3 photo = body ? look(tFrame, uv, dx, dy) : mix(look(tFrame, uv, dx, dy), look(tEmpty, uv, dx, dy), emptied);

  vec2 border = min(px, frame.xy - px);
  float inside = c.z <= 0.0 ? 0.0 : clamp(0.5 + min(border.x, border.y) / mix(max(1.0, min(jump, 6.0)), 0.07 * frame.x, beyond) - 0.5 * beyond, 0.0, 1.0);
  if (body) {
    // Their far side, and whoever stood behind somebody: the photograph does not show it.
    vec2 st = vec2(flat_.x, frame.y - flat_.y) / frame.xy;
    if (all(greaterThan(st, vec2(0.0))) && all(lessThan(st, vec2(1.0)))) {
      float first = away(texture2D(tSeen, st).r, seenDepths);
      inside *= 1.0 - smoothstep(0.18, 0.4, c.z - first);
    }
  }
  float kept = smoothstep(spread - ${SOFT.toFixed(1)}, spread + ${SOFT.toFixed(1)}, distance(spot.xz, play));
  gl_FragColor = vec4(mix(mix(dark, made, max(beyond, 1.0 - kept)), photo, inside * kept), 1.0);
}
`;

const step = (t: number, [from, to]: readonly [number, number]) => ease((t - from) / (to - from));

function useStage(camera: WorldCamera, walls: Vector4, sky: string) {
  const made = useMemo(() => {
    const k = intrinsicsOf(camera);
    const [r0, r1, r2] = camera.rotation_world_to_camera;
    const depths = new Vector2(1, 400);
    const dark = new Color(sky).getRGB({ r: 0, g: 0, b: 0 }, SRGBColorSpace);
    const material = new ShaderMaterial({
      uniforms: {
        tScene: { value: null }, tFrame: { value: null }, tEmpty: { value: null }, tBodies: { value: null }, tSeen: { value: null },
        canvas: { value: new Vector2() }, eye: { value: new Vector3() }, lens: { value: new Vector4() }, depths: { value: new Vector2() }, toWorld: { value: new Matrix4() },
        turn: { value: new Matrix3().set(...r0, ...r1, ...r2) }, stand: { value: new Vector3(...camera.position_m) }, shot: { value: new Vector3(k.focal, k.cx, k.cy) },
        frame: { value: new Vector3(k.width, k.height, k.lensK) }, seenDepths: { value: depths }, walls: { value: walls }, play: { value: new Vector2() },
        dark: { value: new Vector3(dark.r, dark.g, dark.b) }, spread: { value: 0 }, emptied: { value: 0 }, beyond: { value: 0 },
      },
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
    });
    const geometry = new PlaneGeometry(2, 2);
    const screen = new Scene();
    screen.add(new Mesh(geometry, material));
    const target = (width: number, height: number) => new WebGLRenderTarget(width, height, { depthTexture: new DepthTexture(width, height) });
    const recording = new PerspectiveCamera();
    recording.matrixAutoUpdate = false;
    recording.matrix.copy(cameraWorldMatrix(camera));
    recording.matrixWorldNeedsUpdate = true;
    recording.projectionMatrix.copy(projectionMatrix(k, depths.x, depths.y));
    recording.projectionMatrixInverse.copy(recording.projectionMatrix).invert();
    recording.layers.set(SOLID);
    const eye = new PerspectiveCamera();
    eye.matrixAutoUpdate = false;
    eye.layers.set(SOLID);
    return {
      material, geometry, screen, flat: new OrthographicCamera(-1, 1, 1, -1, 0, 1), recording, eye,
      seen: target(k.width, k.height), bodies: target(1, 1), copy: null as FramebufferTexture | null,
      only: new MeshBasicMaterial({ colorWrite: false, side: DoubleSide }),
    };
  }, [camera, walls, sky]);
  useEffect(() => () => {
    for (const x of [made.material, made.geometry, made.seen, made.bodies, made.copy, made.only]) x?.dispose();
    made.seen.depthTexture?.dispose();
    made.bodies.depthTexture?.dispose();
  }, [made]);
  return made;
}

export function FlyRig({ kind, photo, going, from, to, onReady, onCover, onEnd, ready, camera, pose, stage, pitch, sky, solids, plane, obstacles, onLine }: Flying & {
  /** The bodies are there, dressed. */
  readonly ready: boolean;
  readonly camera: WorldCamera;
  /** The view it ends in. */
  readonly pose: Pose;
  readonly stage: Stage;
  readonly pitch: { readonly length: number; readonly width: number };
  readonly sky: string;
  /** Holds everyone and the ball. */
  readonly solids: RefObject<Group | null>;
  readonly plane: RefObject<Group | null>;
  /** What the camera must not run into, on the pitch. */
  readonly obstacles: readonly P2[];
  /** The plane is up. */
  readonly onLine: () => void;
}) {
  const { gl, scene, invalidate } = useThree();
  const walls = useMemo(() => new Vector4(-STANDS, -STANDS, pitch.length + STANDS, pitch.width + STANDS), [pitch.length, pitch.width]);
  const s = useStage(camera, walls, sky);
  const at = useRef({ t: 0, warm: 0, line: false, ended: false, way: null as readonly [number, number] | null });
  const buffer = useMemo(() => new Vector2(), []);
  const timing = TIMING[kind];

  useEffect(() => invalidate());
  // Before anything else looks through the camera in this frame.
  useFrame(({ camera: c, size }, delta) => {
    const now = at.current;
    if (going) now.t += Math.min(delta, 1 / 20);
    const { t } = now;
    const first = recordingShot(camera, from() ?? fitted(camera, size), stage.focus);
    const place = to() ?? { x: 0, y: 0, width: size.width, height: size.height };
    const last = poseShot(pose, place);
    if (!going || now.way === null) now.way = clearWay(kind, first, last, stage, size, obstacles);
    const shot = shotAt([first, ...shotsBetween(kind, stage, size, now.way), last], timing.moves, t);

    const cam = c as PerspectiveCamera;
    cam.position.set(...positionOf(shot));
    cam.up.set(shot.lean[0], 1, shot.lean[1]).normalize();
    cam.lookAt(...shot.target);
    cam.updateMatrixWorld();
    [cam.near, cam.far] = [Math.max(0.3, shot.distance * 0.05), shot.distance + 300];
    cam.projectionMatrix.copy(projectionMatrix({ focal: shot.focal, cx: shot.centre[0], cy: shot.centre[1], ...size, lensK: 0 }, cam.near, cam.far));
    cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();

    const u = s.material.uniforms;
    const k = shot.focal / camera.focal_px;
    const [px, py] = camera.principal_point_px ?? [camera.image_width / 2, camera.image_height / 2];
    const { image_width: w, image_height: h } = camera;
    u.canvas.value.set(size.width, size.height);
    u.eye.value.set(shot.focal, ...shot.centre);
    u.lens.value.set(shot.centre[0] + (w / 2 - px) * k, shot.centre[1] + (h / 2 - py) * k, ((w * w + h * h) / 4) * k * k, camera.lens_k * (1 - step(t, [timing.moves[0][0], timing.photo[0] + 0.4])));
    u.depths.value.set(cam.near, cam.far);
    u.toWorld.value.copy(cam.matrixWorld);
    u.play.value.set(...stage.focus);
    // Slowly at first, while it goes through the people.
    u.spread.value = -SOFT + (REACH + 2 * SOFT) * Math.min(1, Math.max(0, (t - timing.photo[0]) / (timing.photo[1] - timing.photo[0]))) ** 2.2;
    u.emptied.value = step(t, [timing.moves[0][0], timing.moves[0][0] + 1.3]);
    u.beyond.value = step(t, [0.5, 2.2]);

    // The line runs across the pitch from the camera's side; then the plane rises from it.
    const across = now.warm < WARM ? 1 : step(t, [timing.plane[0], mix(timing.plane, 0.6)]);
    const up = now.warm < WARM ? 1 : step(t, [mix(timing.plane, 0.45), timing.plane[1]]);
    if (plane.current !== null) {
      plane.current.visible = across > 0;
      plane.current.scale.set(1, Math.max(0.004, up), Math.max(0.001, across));
      plane.current.position.z = stage.side > 0 ? pitch.width * (1 - across) : 0;
    }
    if (!now.line && t >= timing.plane[1]) {
      now.line = true;
      onLine();
    }
    onCover(coveredAt(kind, t, size, place));
    if (t >= timing.total && !now.ended) {
      now.ended = true;
      onEnd();
    }
    invalidate();
  }, -1);

  useFrame(({ camera: c }) => {
    const now = at.current;
    const u = s.material.uniforms;
    // Once nothing of the photograph is left, the 3D is drawn as it always is.
    if (photo === null || now.t >= timing.photo[1]) {
      gl.render(scene, c);
      return;
    }
    gl.getDrawingBufferSize(buffer);
    if (s.copy === null || s.copy.image.width !== buffer.x || s.copy.image.height !== buffer.y) {
      s.copy?.dispose();
      s.copy = new FramebufferTexture(buffer.x, buffer.y);
      s.copy.minFilter = s.copy.magFilter = LinearFilter;
      s.bodies.setSize(buffer.x, buffer.y);
    }
    gl.setRenderTarget(null);
    gl.render(scene, c);
    gl.copyFramebufferToTexture(s.copy);

    solids.current?.traverse((o) => { if (o.castShadow) o.layers.enable(SOLID); });
    s.eye.matrix.copy(c.matrixWorld);
    s.eye.matrixWorldNeedsUpdate = true;
    s.eye.projectionMatrix.copy(c.projectionMatrix);
    s.eye.projectionMatrixInverse.copy(c.projectionMatrixInverse);
    const shadows = gl.shadowMap.autoUpdate;
    gl.shadowMap.autoUpdate = false;
    scene.overrideMaterial = s.only;
    if (now.warm < WARM) {
      gl.setRenderTarget(s.seen);
      gl.render(scene, s.recording);
    }
    gl.setRenderTarget(s.bodies);
    gl.render(scene, s.eye);
    gl.setRenderTarget(null);
    scene.overrideMaterial = null;
    gl.shadowMap.autoUpdate = shadows;

    u.tScene.value = s.copy;
    u.tFrame.value = photo.frame;
    u.tEmpty.value = photo.empty;
    u.tBodies.value = s.bodies.depthTexture;
    u.tSeen.value = s.seen.depthTexture;
    gl.render(s.screen, s.flat);

    if (ready && now.warm < WARM) {
      now.warm += 1;
      if (now.warm === WARM) onReady();
    }
  }, 1);
  return null;
}
const mix = ([a, b]: readonly [number, number], t: number) => a + (b - a) * t;
