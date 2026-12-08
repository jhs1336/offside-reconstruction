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
  /**
   * The pitch length is not known (it was assumed) and the frame shows this
   * end: markings more than `SURE_M` from its goal line are drawn dashed and
   * faint, as assumed. `unknown`: the end is not known either, so only the
   * halfway line and centre circle are. Null or missing: the length is known.
   */
  readonly assumedFrom?: 'left' | 'right' | 'unknown' | null;
}

/**
 * Markings this far from the goal line the frame shows stay sure when the
 * length is not known: the halfway line of an 11-a-side pitch is at least
 * 45 m from either goal line.
 */
const SURE_M = 45;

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

/** Markings split into sure and assumed ones (see `PitchProps.assumedFrom`). */
function splitMarkings(
  s: PitchSegments,
  d: PitchDimensions,
  from: 'left' | 'right' | 'unknown' | null,
): { sure: Point3[][]; assumed: Point3[][]; sureSpots: Point3[]; assumedSpots: Point3[] } {
  const { length: L, width: W, penaltySpotDistance } = d;
  const y = MARKING_Y;
  const leftSpot: Point3 = [penaltySpotDistance, y, W / 2];
  const rightSpot: Point3 = [L - penaltySpotDistance, y, W / 2];
  const centreSpot: Point3 = [L / 2, y, W / 2];
  const centre = [s.halfway, s.centreCircle];
  const left = [s.penaltyAreaLeft, s.goalAreaLeft, s.penaltyArcLeft, s.cornerArcs[0], s.cornerArcs[3]];
  const right = [s.penaltyAreaRight, s.goalAreaRight, s.penaltyArcRight, s.cornerArcs[1], s.cornerArcs[2]];
  const goalLineLeft: Point3[] = [[0, y, 0], [0, y, W]];
  const goalLineRight: Point3[] = [[L, y, 0], [L, y, W]];
  if (from === null || from === 'unknown') {
    return {
      sure: [s.perimeter, ...left, ...right, ...(from === null ? centre : [])],
      assumed: from === null ? [] : centre,
      sureSpots: from === null ? [leftSpot, rightSpot, centreSpot] : [leftSpot, rightSpot],
      assumedSpots: from === null ? [] : [centreSpot],
    };
  }
  // Sure up to SURE_M from the goal line the frame shows.
  const cut = from === 'left' ? Math.min(SURE_M, L) : Math.max(L - SURE_M, 0);
  const near = from === 'left' ? 0 : L;
  const far = from === 'left' ? L : 0;
  const touchlines = (a: number, b: number): Point3[][] => [
    [[a, y, 0], [b, y, 0]],
    [[a, y, W], [b, y, W]],
  ];
  return {
    sure: [...(from === 'left' ? left : right), from === 'left' ? goalLineLeft : goalLineRight,
      ...touchlines(near, cut)],
    assumed: [...centre, ...(from === 'left' ? right : left), from === 'left' ? goalLineRight : goalLineLeft,
      ...touchlines(cut, far)],
    sureSpots: [from === 'left' ? leftSpot : rightSpot],
    assumedSpots: [centreSpot, from === 'left' ? rightSpot : leftSpot],
  };
}

export function Pitch({
  dimensions,
  lineColor = '#f4f4f5',
  groundColor = '#2f6b2a',
  lineWidth = 2,
  showMarkings = true,
  assumedFrom = null,
}: PitchProps) {
  const { length: L, width: W, spotRadius } = dimensions;
  const segments = useMemo(() => buildSegments(dimensions), [dimensions]);
  const split = useMemo(() => splitMarkings(segments, dimensions, assumedFrom), [segments, dimensions, assumedFrom]);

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
        {split.sure.map((points, i) => (
          <Line key={`sure-${i}`} points={points} color={lineColor} lineWidth={lineWidth} />
        ))}
        {split.assumed.map((points, i) => (
          <Line
            key={`assumed-${i}`}
            name="assumed-marking"
            points={points}
            color={lineColor}
            lineWidth={lineWidth}
            dashed
            dashSize={1}
            gapSize={0.8}
            transparent
            opacity={0.45}
          />
        ))}
        {split.sureSpots.map((p, i) => (
          <Spot key={`spot-${i}`} position={p} radius={spotRadius} color={lineColor} />
        ))}
        {split.assumedSpots.map((p, i) => (
          <Spot key={`assumed-spot-${i}`} position={p} radius={spotRadius} color="#9ca3af" />
        ))}
      </group>
    </group>
  );
}
