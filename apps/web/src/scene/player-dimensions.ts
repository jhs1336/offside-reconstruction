/**
 * Placeholder player body dimensions, in metres, derived from a total
 * height. Kept separate from the React component so the geometry can be
 * unit-tested without rendering.
 *
 * Player-local frame (before the player's own `rotation` is applied):
 *   +Y  up, feet at Y = 0
 *   +Z  forward (the direction the player faces)
 *   +X  the player's left side, -X the player's right side
 */
export interface PlayerDimensions {
  readonly height: number;
  readonly headRadius: number;
  readonly neckLength: number;
  readonly torsoLength: number;
  readonly torsoRadius: number;
  /** Z-scale applied to the torso so the chest is shallower than it is wide. */
  readonly torsoDepthScale: number;
  readonly shoulderHalfSpan: number;
  readonly hipHalfSpan: number;
  readonly armRadius: number;
  readonly upperArmLength: number;
  readonly lowerArmLength: number;
  readonly legRadius: number;
  readonly upperLegLength: number;
  readonly lowerLegLength: number;
  /** Height of the hip joints (top of the legs, bottom of the torso). */
  readonly hipY: number;
  /** Height of the top of the torso capsule. */
  readonly torsoTopY: number;
  /**
   * Height of the bottom of the torso capsule. It dips slightly below the
   * hip joints so the tops of the legs are hidden inside the torso.
   */
  readonly torsoBottomY: number;
  /**
   * Length of the capsule's straight middle section. THREE.CapsuleGeometry
   * adds a hemisphere of `torsoRadius` at each end on top of this length.
   */
  readonly torsoCapsuleLength: number;
  /** Height of the shoulder joints. */
  readonly shoulderY: number;
  /** Height of the head sphere's centre. */
  readonly headCentreY: number;
}

/**
 * Fractions of total height. The vertical chain
 * lowerLeg + upperLeg + torso + neck + 2 * headRadius sums to 1.0,
 * so the top of the head is exactly at `height`.
 */
const PROPORTIONS = {
  headRadius: 0.065,
  neckLength: 0.04,
  torsoLength: 0.32,
  torsoRadius: 0.075,
  hipHalfSpan: 0.05,
  armRadius: 0.024,
  upperArmLength: 0.18,
  lowerArmLength: 0.2,
  legRadius: 0.035,
  upperLegLength: 0.26,
  lowerLegLength: 0.25,
  /** Clear gap between the torso surface and the inside of each arm. */
  shoulderGap: 0.005,
} as const;

const TORSO_DEPTH_SCALE = 0.7;

export function computePlayerDimensions(height: number): PlayerDimensions {
  const f = PROPORTIONS;
  const headRadius = height * f.headRadius;
  const neckLength = height * f.neckLength;
  const torsoLength = height * f.torsoLength;
  const torsoRadius = height * f.torsoRadius;
  const armRadius = height * f.armRadius;
  const upperLegLength = height * f.upperLegLength;
  const lowerLegLength = height * f.lowerLegLength;

  const hipY = lowerLegLength + upperLegLength;
  const torsoTopY = hipY + torsoLength;
  const torsoBottomY = hipY - torsoRadius * 0.5;

  return {
    height,
    headRadius,
    neckLength,
    torsoLength,
    torsoRadius,
    torsoDepthScale: TORSO_DEPTH_SCALE,
    // Shoulders sit outside the torso by the arm radius plus a gap, so an
    // arm hanging straight down (or swinging forward/back) never intersects.
    shoulderHalfSpan: torsoRadius + armRadius + height * f.shoulderGap,
    hipHalfSpan: height * f.hipHalfSpan,
    armRadius,
    upperArmLength: height * f.upperArmLength,
    lowerArmLength: height * f.lowerArmLength,
    legRadius: height * f.legRadius,
    upperLegLength,
    lowerLegLength,
    hipY,
    torsoTopY,
    torsoBottomY,
    torsoCapsuleLength: torsoTopY - torsoBottomY - 2 * torsoRadius,
    shoulderY: torsoTopY - torsoRadius * 0.5,
    headCentreY: torsoTopY + neckLength + headRadius,
  };
}
