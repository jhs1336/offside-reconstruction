/**
 * Placeholder ball: a sphere at the given world position.
 *
 * Standard IFAB size 5 ball is 0.22 m in diameter; the default radius
 * reflects that so it reads at the correct scale next to players.
 */
export interface BallProps {
  readonly position: [number, number, number];
  readonly radius?: number;
  readonly color?: string;
}

export function Ball({
  position,
  radius = 0.11,
  color = '#fafafa',
}: BallProps) {
  return (
    <mesh position={position} castShadow>
      <sphereGeometry args={[radius, 24, 18]} />
      <meshStandardMaterial color={color} />
    </mesh>
  );
}
