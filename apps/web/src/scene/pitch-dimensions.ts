/**
 * Pitch, goal and marking dimensions in metres.
 *
 * World coordinate convention
 *   - X: along the pitch length
 *   - Y: height above the pitch (up)
 *   - Z: across the pitch width
 *   - Pitch ground plane at Y = 0
 *   - Default origin: one corner on a goal line
 *   - Pitch extent: X in [0, length], Z in [0, width]
 *   - Goal centres: (0, 0, width/2) and (length, 0, width/2)
 *
 * These are the IFAB-standard defaults used by the placeholder viewer.
 * They will later come from the versioned scene schema so each analysis
 * can store the configured pitch dimensions with the project.
 */
export interface PitchDimensions {
  /** Pitch length along X, metres. */
  readonly length: number;
  /** Pitch width along Z, metres. */
  readonly width: number;
  /** Goal mouth width along Z, metres. */
  readonly goalWidth: number;
  /** Goal crossbar height above the ground, metres. */
  readonly goalHeight: number;
  /** Depth of the net volume behind the goal line, metres. */
  readonly goalNetDepth: number;
  /** Goalpost / crossbar radius, metres. */
  readonly postRadius: number;
  /** Penalty area depth from goal line, metres. */
  readonly penaltyAreaDepth: number;
  /** Penalty area width along Z, metres. */
  readonly penaltyAreaWidth: number;
  /** Goal area depth from goal line, metres. */
  readonly goalAreaDepth: number;
  /** Goal area width along Z, metres. */
  readonly goalAreaWidth: number;
  /** Distance from goal line to the penalty spot, metres. */
  readonly penaltySpotDistance: number;
  /** Radius of the centre circle (and penalty arc), metres. */
  readonly centreCircleRadius: number;
  /** Corner arc radius, metres. */
  readonly cornerArcRadius: number;
  /** Visual thickness used for spot markers, metres. */
  readonly spotRadius: number;
}

export const DEFAULT_PITCH: PitchDimensions = {
  length: 105,
  width: 68,
  goalWidth: 7.32,
  goalHeight: 2.44,
  goalNetDepth: 1.5,
  postRadius: 0.06,
  penaltyAreaDepth: 16.5,
  penaltyAreaWidth: 40.32,
  goalAreaDepth: 5.5,
  goalAreaWidth: 18.32,
  penaltySpotDistance: 11,
  centreCircleRadius: 9.15,
  cornerArcRadius: 1,
  spotRadius: 0.12,
};
