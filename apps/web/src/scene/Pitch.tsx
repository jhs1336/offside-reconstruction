import { useMemo } from 'react';
import { Line } from '@react-three/drei';
import type { PitchDimensions } from './pitch-dimensions';

/**
 * Procedural soccer pitch: ground plane plus white markings.
 *
 * Geometry follows the project's world convention (Y-up, metres, origin
 * at a goal-line corner). Markings are drawn with drei `Line` so they
 * stay visually crisp regardless of camera distance.
 */
export interface PitchProps {
  readonly dimensions: PitchDimensions;
  readonly lineColor?: string;
  readonly groundColor?: string;
  readonly lineWidth?: number;
  /** Show the line markings and spots. The grass plane is always drawn. */
  readonly showMarkings?: boolean;
}

type Point3 = [number, number, number];

/**
 * Markings sit a hair above the ground to avoid z-fighting with the grass
 * plane. 1 cm is enough at these scales and is still physically plausible.
 */
const MARKING_Y = 0.01;

/** Build a ring of points on the XZ plane centred on (cx, cz). */
function arcPoints(
  cx: number,
  cz: number,
  radius: number,
  startAngle: number,
  endAngle: number,
  segments: number,
): Point3[] {
  const points: Point3[] = [];
  for (let i = 0; i <= segments; i += 1) {
    const t = i / segments;
    const theta = startAngle + (endAngle - startAngle) * t;
    points.push([cx + radius * Math.cos(theta), MARKING_Y, cz + radius * Math.sin(theta)]);
  }
  return points;
}

function Spot({
  position,
  radius,
  color,
}: {
  readonly position: Point3;
  readonly radius: number;
  readonly color: string;
}) {
  return (
    <mesh position={position} rotation={[-Math.PI / 2, 0, 0]}>
      <circleGeometry args={[radius, 24]} />
      <meshBasicMaterial color={color} />
    </mesh>
  );
}

interface PitchSegments {
  perimeter: Point3[];
  halfway: Point3[];
  penaltyAreaLeft: Point3[];
  penaltyAreaRight: Point3[];
  goalAreaLeft: Point3[];
  goalAreaRight: Point3[];
  centreCircle: Point3[];
  penaltyArcLeft: Point3[];
  penaltyArcRight: Point3[];
  cornerArcs: Point3[][];
}

function buildSegments(d: PitchDimensions): PitchSegments {
  const {
    length: L,
    width: W,
    penaltyAreaDepth,
    penaltyAreaWidth,
    goalAreaDepth,
    goalAreaWidth,
    penaltySpotDistance,
    centreCircleRadius,
    cornerArcRadius,
  } = d;
  const centreZ = W / 2;

  const perimeter: Point3[] = [
    [0, MARKING_Y, 0],
    [L, MARKING_Y, 0],
    [L, MARKING_Y, W],
    [0, MARKING_Y, W],
    [0, MARKING_Y, 0],
  ];

  const halfway: Point3[] = [
    [L / 2, MARKING_Y, 0],
    [L / 2, MARKING_Y, W],
  ];

  const penaltyAreaLeft: Point3[] = [
    [0, MARKING_Y, centreZ - penaltyAreaWidth / 2],
    [penaltyAreaDepth, MARKING_Y, centreZ - penaltyAreaWidth / 2],
    [penaltyAreaDepth, MARKING_Y, centreZ + penaltyAreaWidth / 2],
    [0, MARKING_Y, centreZ + penaltyAreaWidth / 2],
  ];
  const penaltyAreaRight: Point3[] = [
    [L, MARKING_Y, centreZ - penaltyAreaWidth / 2],
    [L - penaltyAreaDepth, MARKING_Y, centreZ - penaltyAreaWidth / 2],
    [L - penaltyAreaDepth, MARKING_Y, centreZ + penaltyAreaWidth / 2],
    [L, MARKING_Y, centreZ + penaltyAreaWidth / 2],
  ];

  const goalAreaLeft: Point3[] = [
    [0, MARKING_Y, centreZ - goalAreaWidth / 2],
    [goalAreaDepth, MARKING_Y, centreZ - goalAreaWidth / 2],
    [goalAreaDepth, MARKING_Y, centreZ + goalAreaWidth / 2],
    [0, MARKING_Y, centreZ + goalAreaWidth / 2],
  ];
  const goalAreaRight: Point3[] = [
    [L, MARKING_Y, centreZ - goalAreaWidth / 2],
    [L - goalAreaDepth, MARKING_Y, centreZ - goalAreaWidth / 2],
    [L - goalAreaDepth, MARKING_Y, centreZ + goalAreaWidth / 2],
    [L, MARKING_Y, centreZ + goalAreaWidth / 2],
  ];

  const centreCircle = arcPoints(L / 2, centreZ, centreCircleRadius, 0, Math.PI * 2, 96);

  // Portion of a circle around each penalty spot that falls outside the
  // penalty area; cos(halfAngle) = (areaDepth - spotDistance) / radius.
  const penaltyArcHalfAngle = Math.acos(
    (penaltyAreaDepth - penaltySpotDistance) / centreCircleRadius,
  );
  const penaltyArcLeft = arcPoints(
    penaltySpotDistance,
    centreZ,
    centreCircleRadius,
    -penaltyArcHalfAngle,
    penaltyArcHalfAngle,
    48,
  );
  const penaltyArcRight = arcPoints(
    L - penaltySpotDistance,
    centreZ,
    centreCircleRadius,
    Math.PI - penaltyArcHalfAngle,
    Math.PI + penaltyArcHalfAngle,
    48,
  );

  const cornerArcs: Point3[][] = [
    arcPoints(0, 0, cornerArcRadius, 0, Math.PI / 2, 16),
    arcPoints(L, 0, cornerArcRadius, Math.PI / 2, Math.PI, 16),
    arcPoints(L, W, cornerArcRadius, Math.PI, 1.5 * Math.PI, 16),
    arcPoints(0, W, cornerArcRadius, 1.5 * Math.PI, 2 * Math.PI, 16),
  ];

  return {
    perimeter,
    halfway,
    penaltyAreaLeft,
    penaltyAreaRight,
    goalAreaLeft,
    goalAreaRight,
    centreCircle,
    penaltyArcLeft,
    penaltyArcRight,
    cornerArcs,
  };
}

export function Pitch({
  dimensions,
  lineColor = '#f4f4f5',
  groundColor = '#2f6b2a',
  lineWidth = 2,
  showMarkings = true,
}: PitchProps) {
  const { length: L, width: W, penaltySpotDistance, spotRadius } = dimensions;
  const centreZ = W / 2;
  const segments = useMemo(() => buildSegments(dimensions), [dimensions]);

  return (
    <group>
      {/* Ground plane sits just below Y=0 so markings read on top. */}
      <mesh
        position={[L / 2, -0.01, W / 2]}
        receiveShadow
        rotation={[-Math.PI / 2, 0, 0]}
      >
        <planeGeometry args={[L + 10, W + 10]} />
        <meshStandardMaterial color={groundColor} />
      </mesh>

      <group visible={showMarkings}>
      <Line points={segments.perimeter} color={lineColor} lineWidth={lineWidth} />
      <Line points={segments.halfway} color={lineColor} lineWidth={lineWidth} />
      <Line points={segments.penaltyAreaLeft} color={lineColor} lineWidth={lineWidth} />
      <Line points={segments.penaltyAreaRight} color={lineColor} lineWidth={lineWidth} />
      <Line points={segments.goalAreaLeft} color={lineColor} lineWidth={lineWidth} />
      <Line points={segments.goalAreaRight} color={lineColor} lineWidth={lineWidth} />
      <Line points={segments.centreCircle} color={lineColor} lineWidth={lineWidth} />
      <Line points={segments.penaltyArcLeft} color={lineColor} lineWidth={lineWidth} />
      <Line points={segments.penaltyArcRight} color={lineColor} lineWidth={lineWidth} />
      {segments.cornerArcs.map((arc, i) => (
        <Line key={`corner-${i}`} points={arc} color={lineColor} lineWidth={lineWidth} />
      ))}

      <Spot position={[L / 2, MARKING_Y, centreZ]} radius={spotRadius} color={lineColor} />
      <Spot
        position={[penaltySpotDistance, MARKING_Y, centreZ]}
        radius={spotRadius}
        color={lineColor}
      />
      <Spot
        position={[L - penaltySpotDistance, MARKING_Y, centreZ]}
        radius={spotRadius}
        color={lineColor}
      />
      </group>
    </group>
  );
}
