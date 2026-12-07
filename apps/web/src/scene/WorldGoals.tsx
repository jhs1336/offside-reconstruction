import { useEffect, useMemo } from 'react';
import { BufferGeometry, Float32BufferAttribute, Quaternion, Vector3 as V3 } from 'three';
import type { Vector3 } from '../selection/selection-api';
import type { GoalMember, WorldGoal } from '../world/world-api';

/**
 * The goals as the world scene builds them (`world/goals.py`): posts and
 * crossbar where the Laws and the calibration put them, the assumed box
 * net (translucent panels and their strings) and its supports in grey.
 */
const POST_COLOUR = '#ffffff';
const SUPPORT_COLOUR = '#9ca3af';
const NET_COLOUR = '#e5e7eb';
const DOUBLE_SIDE = 2;
const UP = new V3(0, 1, 0);

/** Where a cylinder (along +y, height 1) goes to run from a to b. */
function memberTransform(member: GoalMember): { position: Vector3; quaternion: Quaternion; length: number } {
  const a = new V3(...member.a_m);
  const b = new V3(...member.b_m);
  const along = b.clone().sub(a);
  const length = along.length();
  const quaternion = new Quaternion().setFromUnitVectors(UP, along.normalize());
  const mid = a.add(b).multiplyScalar(0.5);
  return { position: [mid.x, mid.y, mid.z], quaternion, length };
}

function Member({ member }: { readonly member: GoalMember }) {
  const { position, quaternion, length } = useMemo(() => memberTransform(member), [member]);
  const r = member.diameter_m / 2;
  return (
    <mesh position={position} quaternion={quaternion} castShadow>
      <cylinderGeometry args={[r, r, length, member.standard ? 16 : 8]} />
      <meshStandardMaterial color={member.standard ? POST_COLOUR : SUPPORT_COLOUR} />
    </mesh>
  );
}

function NetGeometry({ goal }: { readonly goal: WorldGoal }) {
  const { panels, strings } = useMemo(() => {
    const panelPositions: number[] = [];
    for (const panel of goal.net.panels) {
      const [p0, p1, p2, p3] = panel.corners_m;
      panelPositions.push(...p0, ...p1, ...p2, ...p0, ...p2, ...p3);
    }
    const panels = new BufferGeometry();
    panels.setAttribute('position', new Float32BufferAttribute(panelPositions, 3));
    const strings = new BufferGeometry();
    strings.setAttribute('position', new Float32BufferAttribute(goal.net.lines.flatMap(([a, b]) => [...a, ...b]), 3));
    return { panels, strings };
  }, [goal]);
  useEffect(
    () => () => {
      panels.dispose();
      strings.dispose();
    },
    [panels, strings],
  );
  return (
    <>
      <mesh geometry={panels}>
        <meshBasicMaterial color={NET_COLOUR} transparent opacity={0.08} side={DOUBLE_SIDE} depthWrite={false} />
      </mesh>
      <lineSegments geometry={strings}>
        <lineBasicMaterial color={NET_COLOUR} transparent opacity={0.35} depthWrite={false} />
      </lineSegments>
    </>
  );
}

export function WorldGoals({ goals }: { readonly goals: readonly WorldGoal[] }) {
  return (
    <>
      {goals.map((goal) => (
        <group key={goal.side}>
          {goal.members.map((m) => (
            <Member key={m.name} member={m} />
          ))}
          <NetGeometry goal={goal} />
        </group>
      ))}
    </>
  );
}
