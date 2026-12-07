/**
 * A virtual camera that looks through the recording camera: placed at its
 * centre, turned by its rotation (roll included), with the frame's focal
 * length and principal point, and the lens applied after rendering. The
 * scene it renders lines up with the video frame pixel for pixel, as far
 * as the calibration does.
 *
 * Axes. The backend's rotation R takes world axes to OpenCV camera axes
 * (x right, y down, z forward). A three.js camera looks down its -z with
 * y up, so its local axes in the world are R's rows: right, -down, -forward.
 *
 * Projection. A pinhole render of the undistorted frame, enlarged by
 * `overscan` about the frame centre, so the lens can be applied by
 * sampling it (a copy of the canvas): each frame pixel d shows the
 * undistorted pixel o + (d - o) / (1 + k r²), r = |d - o| / s (o the frame centre, s half the
 * diagonal: the backend's division model). Undistorting is closed form, so
 * the lens is one texture lookup per pixel (`LENS_FRAGMENT_SHADER`).
 */
import { Matrix4, Quaternion } from 'three';
import type { Vector3 } from '../selection/selection-api';
import type { WorldCamera } from '../world/world-api';

export interface FrameIntrinsics {
  readonly focal: number;
  readonly cx: number;
  readonly cy: number;
  readonly width: number;
  readonly height: number;
  readonly lensK: number;
}

export function intrinsicsOf(camera: WorldCamera): FrameIntrinsics {
  const [cx, cy] = camera.principal_point_px ?? [camera.image_width / 2, camera.image_height / 2];
  return {
    focal: camera.focal_px,
    cx,
    cy,
    width: camera.image_width,
    height: camera.image_height,
    lensK: camera.lens_k,
  };
}

/** The camera's orientation as a three.js camera's: local x, y, z = right, up, back. */
export function cameraQuaternion(camera: WorldCamera): Quaternion {
  const [r0, r1, r2] = camera.rotation_world_to_camera;
  // Columns: R's first row, minus its second, minus its third.
  const m = new Matrix4().set(
    r0[0], -r1[0], -r2[0], 0,
    r0[1], -r1[1], -r2[1], 0,
    r0[2], -r1[2], -r2[2], 0,
    0, 0, 0, 1,
  );
  return new Quaternion().setFromRotationMatrix(m);
}

/**
 * The up vector for orbiting from the camera: the direction nearest world
 * up that is square to the camera's right. Looking from the camera's
 * centre at a point on its optical axis with this up gives its exact
 * orientation, roll included; orbiting about world up then keeps the
 * horizon as level as the camera had it. (The camera's own image up leans
 * with its tilt, and turns into a roll as soon as the view swings.)
 */
export function orbitUp(camera: WorldCamera): Vector3 {
  const [rx, ry, rz] = camera.right;
  const u: Vector3 = [-ry * rx, 1 - ry * ry, -ry * rz];
  const n = Math.hypot(...u);
  return [u[0] / n, u[1] / n, u[2] / n];
}

/** The camera's world matrix (local to world), as three.js keeps it. */
export function cameraWorldMatrix(camera: WorldCamera): Matrix4 {
  const [x, y, z] = camera.position_m;
  return new Matrix4().makeRotationFromQuaternion(cameraQuaternion(camera)).setPosition(x, y, z);
}

/**
 * How much bigger than the frame the pinhole render must be for the lens
 * to find every frame pixel in it: 1 / (1 + k) at the corners for a
 * barrel lens (k < 0), 1 otherwise. Capped at 2.
 */
export function lensOverscan(lensK: number): number {
  if (lensK >= 0) return 1;
  return Math.min(2, 1 / Math.max(1 + lensK, 0.5));
}

/**
 * The OpenGL projection of the frame's pinhole camera, enlarged by
 * `overscan` about the frame centre: a point at (x, y, z) in the three.js
 * camera's axes lands at the undistorted frame pixel
 * u = focal x / -z + cx, v = cy - focal y / -z.
 */
export function projectionMatrix(k: FrameIntrinsics, near: number, far: number, overscan = 1): Matrix4 {
  const sx = (2 * k.focal) / (overscan * k.width);
  const sy = (2 * k.focal) / (overscan * k.height);
  const ox = (2 * (k.cx - k.width / 2)) / (overscan * k.width);
  const oy = (2 * (k.cy - k.height / 2)) / (overscan * k.height);
  return new Matrix4().set(
    sx, 0, -ox, 0,
    0, sy, oy, 0,
    0, 0, -(far + near) / (far - near), (-2 * far * near) / (far - near),
    0, 0, -1, 0,
  );
}

/**
 * Where the pinhole render (texture coordinates, 0-1, y up) is sampled for
 * a point of the frame (the same coordinates over the frame): the lens's
 * undistortion. `LENS_FRAGMENT_SHADER` does the same on the GPU.
 */
export function lensSource(
  uv: readonly [number, number],
  k: FrameIntrinsics,
  overscan = 1,
): [number, number] {
  const dx = (uv[0] - 0.5) * k.width;
  const dy = (uv[1] - 0.5) * k.height;
  const s2 = (k.width * k.width + k.height * k.height) / 4;
  const scale = 1 / (overscan * (1 + (k.lensK * (dx * dx + dy * dy)) / s2));
  return [0.5 + (uv[0] - 0.5) * scale, 0.5 + (uv[1] - 0.5) * scale];
}

/** A frame pixel (u right, v down from the top-left corner) as texture coordinates over the frame. */
export function pixelToUv(pixel: readonly [number, number], k: FrameIntrinsics): [number, number] {
  return [pixel[0] / k.width, 1 - pixel[1] / k.height];
}

/**
 * A world point's pixel in the virtual camera's pinhole render (undistorted,
 * the frame's own pixels when `overscan` is 1), through the three.js
 * matrices: what the GPU computes for it. Null behind the camera.
 */
export function renderPixel(
  camera: WorldCamera,
  point: Vector3,
  near = 0.1,
  far = 1000,
  overscan = 1,
): [number, number] | null {
  const k = intrinsicsOf(camera);
  const view = cameraWorldMatrix(camera).invert();
  const clip = projectionMatrix(k, near, far, overscan).multiply(view);
  const e = clip.elements;
  const [x, y, z] = point;
  const w = e[3] * x + e[7] * y + e[11] * z + e[15];
  if (w <= 0) return null;
  const ndcX = (e[0] * x + e[4] * y + e[8] * z + e[12]) / w;
  const ndcY = (e[1] * x + e[5] * y + e[9] * z + e[13]) / w;
  // Texture coordinates of the render, then frame pixels (about the frame centre).
  const tu = (ndcX + 1) / 2;
  const tv = (ndcY + 1) / 2;
  return [k.width / 2 + (tu - 0.5) * overscan * k.width, k.height / 2 - (tv - 0.5) * overscan * k.height];
}

export const LENS_VERTEX_SHADER = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

/**
 * `lensSource` on the GPU. It samples a copy of the canvas, already tone
 * mapped and in the screen's colours, so the colour is passed through.
 */
export const LENS_FRAGMENT_SHADER = /* glsl */ `
uniform sampler2D tDiffuse;
uniform vec2 frameSize;
uniform float lensK;
uniform float overscan;
varying vec2 vUv;
void main() {
  vec2 d = (vUv - 0.5) * frameSize;
  float s2 = dot(frameSize, frameSize) / 4.0;
  vec2 src = 0.5 + (vUv - 0.5) / (overscan * (1.0 + lensK * dot(d, d) / s2));
  gl_FragColor = texture2D(tDiffuse, src);
}
`;

/**
 * An undistorted pixel (the pinhole render's, `renderPixel`) moved through
 * the lens into the frame: the inverse of `lensSource`'s division model
 * (r_u = r_d / (1 + k r_d² / s²) about the frame centre). Null where the
 * lens folds back (a strong barrel lens, far outside the frame).
 */
export function distortPixel(pixel: readonly [number, number], k: FrameIntrinsics): [number, number] | null {
  const cx = k.width / 2;
  const cy = k.height / 2;
  const dx = pixel[0] - cx;
  const dy = pixel[1] - cy;
  const ru = Math.hypot(dx, dy);
  if (k.lensK === 0 || ru === 0) return [pixel[0], pixel[1]];
  const s2 = (k.width * k.width + k.height * k.height) / 4;
  const a = (k.lensK * ru) / s2;
  const disc = 1 - 4 * a * ru;
  if (disc < 0) return null;
  const rd = (1 - Math.sqrt(disc)) / (2 * a);
  return [cx + (dx * rd) / ru, cy + (dy * rd) / ru];
}

/** A world point's pixel in the video frame (lens included). Null behind the camera. */
export function framePixel(camera: WorldCamera, point: Vector3): [number, number] | null {
  const p = renderPixel(camera, point);
  return p === null ? null : distortPixel(p, intrinsicsOf(camera));
}
