import { useMemo, type ReactNode } from 'react';
import { computePlayerDimensions } from './player-dimensions';

/**
 * Placeholder player built from primitives. Each limb segment hangs off
 * its own joint group so a pose can later be driven from keypoints.
 *
 * Player-local frame (before `rotation` is applied):
 *   +Y up (feet at Y = 0), +Z forward, +X the player's LEFT, -X the RIGHT.
 *
 * Joint rotation conventions (Euler radians, Three.js right-hand rule):
 *   shoulder/hip X:  negative swings the limb forward, positive backward
 *   elbow X:         negative bends the forearm forward
 *   knee X:          positive bends the shin backward
 *   shoulder/hip Z:  away from the body is +Z on the left, -Z on the right
 */

export type Vec3 = [number, number, number];

export interface PlayerPose {
  /** Head rotation around the neck pivot (top of the torso). */
  readonly head?: Vec3;
  readonly leftShoulder?: Vec3;
  readonly rightShoulder?: Vec3;
  readonly leftElbow?: Vec3;
  readonly rightElbow?: Vec3;
  readonly leftHip?: Vec3;
  readonly rightHip?: Vec3;
  readonly leftKnee?: Vec3;
  readonly rightKnee?: Vec3;
}

export interface PlayerProps {
  /** Ground-contact point in world metres. */
  readonly position: Vec3;
  /** Whole-player rotation (Euler radians). [0, PI/2, 0] faces +X. */
  readonly rotation?: Vec3;
  /** Uniform scale multiplier applied on top of `height`. */
  readonly scale?: number;
  /** Feet-to-top-of-head height in metres. */
  readonly height?: number;
  readonly teamColor?: string;
  readonly skinColor?: string;
  /** Per-joint rotations; unspecified joints use REST_POSE. */
  readonly pose?: PlayerPose;
}

export const DEFAULT_PLAYER_HEIGHT = 1.8;

/** Standing, arms hanging slightly away from the body. */
const REST_POSE: Required<PlayerPose> = {
  head: [0, 0, 0],
  leftShoulder: [0, 0, 0.08],
  rightShoulder: [0, 0, -0.08],
  leftElbow: [0, 0, 0],
  rightElbow: [0, 0, 0],
  leftHip: [0, 0, 0],
  rightHip: [0, 0, 0],
  leftKnee: [0, 0, 0],
  rightKnee: [0, 0, 0],
};

function Joint({
  position,
  rotation,
  children,
}: {
  readonly position: Vec3;
  readonly rotation: Vec3;
  readonly children: ReactNode;
}) {
  return (
    <group position={position} rotation={rotation}>
      {children}
    </group>
  );
}

/** Cylinder hanging straight down (-Y) from its joint pivot. */
function LimbSegment({
  length,
  radius,
  color,
}: {
  readonly length: number;
  readonly radius: number;
  readonly color: string;
}) {
  return (
    <mesh position={[0, -length / 2, 0]} castShadow>
      <cylinderGeometry args={[radius, radius, length, 12]} />
      <meshStandardMaterial color={color} />
    </mesh>
  );
}

export function Player({
  position,
  rotation = [0, 0, 0],
  scale = 1,
  height = DEFAULT_PLAYER_HEIGHT,
  teamColor = '#1e88e5',
  skinColor = '#f1c27d',
  pose,
}: PlayerProps) {
  const d = useMemo(() => computePlayerDimensions(height), [height]);
  const p = { ...REST_POSE, ...pose };
  const torsoCentreY = (d.torsoTopY + d.torsoBottomY) / 2;
  const neckRadius = d.armRadius * 1.5;
  // The neck cylinder runs from half a head-radius inside the torso to half
  // a head-radius inside the head, so there is no visible gap at either end.
  const neckCylinderLength = d.neckLength + d.headRadius;

  return (
    <group position={position} rotation={rotation} scale={scale}>
      {/* Torso: capsule spanning torsoBottomY..torsoTopY, flattened in Z. */}
      <mesh
        position={[0, torsoCentreY, 0]}
        scale={[1, 1, d.torsoDepthScale]}
        castShadow
      >
        <capsuleGeometry args={[d.torsoRadius, d.torsoCapsuleLength, 8, 16]} />
        <meshStandardMaterial color={teamColor} />
      </mesh>

      {/* Neck pivot at the top of the torso; neck bridges torso and head. */}
      <Joint position={[0, d.torsoTopY, 0]} rotation={p.head}>
        <mesh position={[0, d.neckLength / 2, 0]} castShadow>
          <cylinderGeometry args={[neckRadius, neckRadius, neckCylinderLength, 12]} />
          <meshStandardMaterial color={skinColor} />
        </mesh>
        <mesh position={[0, d.neckLength + d.headRadius, 0]} castShadow>
          <sphereGeometry args={[d.headRadius, 20, 16]} />
          <meshStandardMaterial color={skinColor} />
        </mesh>
      </Joint>

      {/* Left arm (+X) */}
      <Joint position={[d.shoulderHalfSpan, d.shoulderY, 0]} rotation={p.leftShoulder}>
        <LimbSegment length={d.upperArmLength} radius={d.armRadius} color={skinColor} />
        <Joint position={[0, -d.upperArmLength, 0]} rotation={p.leftElbow}>
          <LimbSegment length={d.lowerArmLength} radius={d.armRadius} color={skinColor} />
        </Joint>
      </Joint>

      {/* Right arm (-X) */}
      <Joint position={[-d.shoulderHalfSpan, d.shoulderY, 0]} rotation={p.rightShoulder}>
        <LimbSegment length={d.upperArmLength} radius={d.armRadius} color={skinColor} />
        <Joint position={[0, -d.upperArmLength, 0]} rotation={p.rightElbow}>
          <LimbSegment length={d.lowerArmLength} radius={d.armRadius} color={skinColor} />
        </Joint>
      </Joint>

      {/* Left leg (+X) */}
      <Joint position={[d.hipHalfSpan, d.hipY, 0]} rotation={p.leftHip}>
        <LimbSegment length={d.upperLegLength} radius={d.legRadius} color={teamColor} />
        <Joint position={[0, -d.upperLegLength, 0]} rotation={p.leftKnee}>
          <LimbSegment length={d.lowerLegLength} radius={d.legRadius} color={teamColor} />
        </Joint>
      </Joint>

      {/* Right leg (-X) */}
      <Joint position={[-d.hipHalfSpan, d.hipY, 0]} rotation={p.rightHip}>
        <LimbSegment length={d.upperLegLength} radius={d.legRadius} color={teamColor} />
        <Joint position={[0, -d.upperLegLength, 0]} rotation={p.rightKnee}>
          <LimbSegment length={d.lowerLegLength} radius={d.legRadius} color={teamColor} />
        </Joint>
      </Joint>
    </group>
  );
}
