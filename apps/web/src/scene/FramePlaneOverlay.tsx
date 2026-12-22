import { useMemo } from 'react';
import type { WorldCamera } from '../world/world-api';
import { planeInFrame } from './final-scene';
import { PLANE_COLOUR } from './offside-scene';

/** Height of the offside plane drawn (m): above any header. */
const PLANE_HEIGHT_M = 4.88;

/** A vertical plane across the pitch, drawn into the video frame through the recording camera. */
export function FramePlaneOverlay({
  camera,
  x,
  pitchWidth,
  width,
  height,
  colour = PLANE_COLOUR,
}: {
  readonly camera: WorldCamera;
  readonly x: number;
  readonly pitchWidth: number;
  /** The frame's size, in pixels. */
  readonly width: number;
  readonly height: number;
  readonly colour?: string;
}) {
  const drawn = useMemo(() => planeInFrame(camera, x, pitchWidth, PLANE_HEIGHT_M), [camera, x, pitchWidth]);
  if (drawn === null) return null;
  const path = (points: readonly (readonly [number, number])[]) => points.map((p) => p.join(',')).join(' ');
  return (
    <svg className="selection-overlay" viewBox={`0 0 ${width} ${height}`} aria-label="Offside plane in the frame">
      <polygon points={path(drawn.outline)} fill={colour} fillOpacity={0.16} stroke="none" />
      <polyline points={path(drawn.ground)} fill="none" stroke={colour} strokeWidth={(2 * Math.max(width, height)) / 1280} />
    </svg>
  );
}
