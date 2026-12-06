/**
 * An incident's offside selection as 3D scene content, kept pure so it can
 * be tested without WebGL.
 *
 * The backend's pitch frame and the scene's world frame are the same: x
 * along the length from the left goal line, y up, z across from the top
 * (far) touchline, in metres. Where the backend's world scene (`world`)
 * has an object, its final world position is used as it is; until it has
 * loaded, a person stands at world (x, 0, z) of their pitch point. Every
 * object keeps the key it has on the frame.
 *
 * A person's role rings are drawn on the pitch under them as drawn (their
 * body's feet, where its reconstruction put it), and a player in the air
 * has a line straight down to the pitch. The ball is drawn where its
 * 3D reading puts it, with its fitted path through the neighbouring frames.
 */
import type { BodyGeometry } from '../bodies/glb';
import type { OffsideRole, OffsideSelection, PitchSize, Point2, SceneCamera, Vector3 } from '../selection/selection-api';
import { BALL_KEY, membersByKey, personColour, ROLE_COLOUR } from '../selection/selection';
import { DEFAULT_PITCH, type PitchDimensions } from './pitch-dimensions';
import { objectsByKey, type WorldCamera, type WorldScene } from '../world/world-api';

export type IncidentView = 'camera' | 'default' | 'top' | 'sideline' | 'line';

export const VIEW_LABEL: Record<IncidentView, string> = {
  camera: 'Video camera',
  default: 'Overview',
  top: 'Top-down',
  sideline: 'Sideline',
  line: 'Along the line',
};

/** A reconstructed body (`bodies`): its mesh in world metres, where its feet are, and its quality score. */
export interface SceneBody {
  readonly geometry: BodyGeometry;
  readonly support: Point2;
  /** 0-1, when the record has summaries. */
  readonly quality?: number | null;
}

export interface SceneFigure {
  readonly key: string;
  /** Ground-contact point, world metres: the body's feet when there is one (above the pitch in the air). */
  readonly position: Vector3;
  /** In the air at this frame (their track says so). */
  readonly airborne: boolean;
  /** The reconstructed body drawn instead of the simple figure. */
  readonly body: BodyGeometry | null;
  /** Added to the body's stored mesh by the world scene's alignment (metres). */
  readonly bodyOffset: Vector3;
  /** The body's quality score (0-1), when known. */
  readonly quality: number | null;
  /** Their estimated facing when known, else facing the ball (or the attacked goal without one). */
  readonly rotation: Vector3;
  readonly colour: string;
  readonly role: OffsideRole | null;
  readonly roleColour: string | null;
  readonly selected: boolean;
}

export interface SceneBallFigure {
  readonly position: Vector3;
  readonly selected: boolean;
  /** Draw a line down to the pitch: the ball is above the ground. */
  readonly raised: boolean;
  /** Its fitted path through the neighbouring frames (world metres), when read from them. */
  readonly path: readonly Vector3[] | null;
  /** In the air by its 3D reading (or the user's height). */
  readonly airborne: boolean;
}

/** The scene's pitch for the calibration's size; posts and nets keep the defaults. */
export function scenePitch(size: PitchSize): PitchDimensions {
  return {
    ...DEFAULT_PITCH,
    length: size.length,
    width: size.width,
    goalWidth: size.goal_width,
    penaltyAreaDepth: size.penalty_area_depth,
    penaltyAreaWidth: size.penalty_area_width,
    goalAreaDepth: size.goal_area_depth,
    goalAreaWidth: size.goal_area_width,
    penaltySpotDistance: size.penalty_spot_distance,
    centreCircleRadius: size.centre_circle_radius,
  };
}

/**
 * Yaw (radians about +y) that turns a player, who faces +z, towards a
 * point: +z rotated by `yaw` is (sin yaw, 0, cos yaw).
 */
export function yawTowards(from: readonly [number, number], to: readonly [number, number]): number {
  return Math.atan2(to[0] - from[0], to[1] - from[1]);
}

/** Yaw of a heading on the pitch (0° towards +x, 90° towards +z), for a figure that faces +z. */
export function yawOfFacing(facingDeg: number): number {
  const a = (facingDeg * Math.PI) / 180;
  return Math.atan2(Math.cos(a), Math.sin(a));
}

const NO_OFFSET: Vector3 = [0, 0, 0];

export function sceneFigures(
  selection: OffsideSelection,
  selectedKey: string | null,
  bodies: ReadonlyMap<string, SceneBody> | null = null,
  world: WorldScene | null = null,
): SceneFigure[] {
  const members = membersByKey(selection);
  const placed = objectsByKey(world);
  const ball = selection.ball?.pitch_m ?? null;
  const goalYaw = selection.attack.direction === 'left' ? -Math.PI / 2 : Math.PI / 2;
  return selection.people.map((p) => {
    const role = members.get(p.key)?.role ?? null;
    const w = placed.get(p.key);
    // A body the loaded world scene placed no body for (left out: stale, or of
    // other detections) is not drawn: the person stands where the world puts them.
    const dropped = world !== null && world.approach !== null && w !== undefined && w.body === null;
    const body = dropped ? null : (bodies?.get(p.key) ?? null);
    // The world scene's placement, when it is of the same body (or of none).
    const own = w !== undefined && (w.body !== null) === (body !== null) ? w : null;
    const at = body !== null ? body.support : p.pitch_m;
    const facing = own?.facing_deg ?? null;
    const yaw = facing !== null
      ? yawOfFacing(facing)
      : ball !== null && Math.hypot(ball[0] - p.pitch_m[0], ball[1] - p.pitch_m[1]) > 0.05
        ? yawTowards(p.pitch_m, ball)
        : goalYaw;
    return {
      key: p.key,
      position: own !== null ? own.position_m : [at[0], 0, at[1]],
      airborne: (own?.ground?.airborne ?? p.airborne ?? false) === true,
      body: body?.geometry ?? null,
      bodyOffset: own?.body?.scene_offset_m ?? NO_OFFSET,
      quality: body?.quality ?? null,
      rotation: [0, yaw, 0],
      colour: personColour(p),
      role,
      roleColour: role === null ? null : ROLE_COLOUR[role],
      selected: p.key === selectedKey,
    };
  });
}

/** Balls this high (centre, m) or more are drawn off the ground. */
const RAISED_M = 0.2;

export function sceneBall(
  selection: OffsideSelection,
  selectedKey: string | null,
  world: WorldScene | null = null,
): SceneBallFigure | null {
  const ball = selection.ball;
  if (ball === null) return null;
  const own = objectsByKey(world).get(BALL_KEY);
  const position = own?.position_m ?? ball.world_m;
  const reading = own?.ball ?? ball.reconstruction ?? null;
  const path = reading?.trajectory?.path.map((q) => q.position_m) ?? null;
  return {
    position,
    selected: selectedKey === BALL_KEY,
    raised: position[1] >= RAISED_M,
    path: path !== null && path.length >= 2 ? path : null,
    airborne: reading?.state === 'airborne',
  };
}

export interface CameraView {
  readonly position: Vector3;
  /** A point straight ahead: where the optical axis meets the pitch. */
  readonly target: Vector3;
  /** Vertical field of view, degrees. */
  readonly fov: number;
  /** Width over height of the video frame. */
  readonly aspect: number;
}

/** Looking ahead this far when the optical axis never meets the pitch (m). */
const FALLBACK_DISTANCE = 60;

/**
 * The view of the calibration's camera, for the scene to be seen as the
 * video sees it: from the world scene's camera (its target on the pitch
 * and field of view) when loaded, else from the selection's (the forward
 * axis is the third row of R, world to camera). The lens distortion and
 * any roll are left out.
 */
export function sourceCameraView(camera: SceneCamera, world: WorldCamera | null = null): CameraView {
  if (world !== null && world.target_m !== null) {
    return {
      position: world.position_m,
      target: world.target_m,
      fov: world.fov_deg[1],
      aspect: world.image_width / world.image_height,
    };
  }
  const [cx, cy, cz] = camera.position_m;
  const [fx, fy, fz] = camera.rotation_world_to_camera[2];
  const distance = fy < -1e-6 ? -cy / fy : FALLBACK_DISTANCE;
  return {
    position: [cx, cy, cz],
    target: [cx + fx * distance, cy + fy * distance, cz + fz * distance],
    fov: (2 * Math.atan(camera.image_height / 2 / camera.focal_px) * 180) / Math.PI,
    aspect: camera.image_width / camera.image_height,
  };
}
