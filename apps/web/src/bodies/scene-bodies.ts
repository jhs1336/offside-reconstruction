import type { SceneBody } from '../scene/incident-scene';
import type { BodyRecord } from './bodies-api';
import type { BodyGeometry } from './glb';

/** The record's meshes as scene bodies (mesh and feet), by person key. */
export function sceneBodies(record: BodyRecord | null, meshes: ReadonlyMap<string, BodyGeometry> | null): Map<string, SceneBody> | null {
  if (record === null || meshes === null) return null;
  const out = new Map<string, SceneBody>();
  for (const p of record.result.people) {
    const geometry = meshes.get(p.mesh);
    if (geometry) out.set(p.key, { geometry, support: p.placement.support_pitch_m });
  }
  return out;
}
