import type { SceneBody } from '../scene/incident-scene';
import { bodyPeople, type BodyRecord } from './bodies-api';
import type { BodyGeometry } from './glb';

/** The record's meshes as scene bodies (mesh, feet, quality), by person key: any approach. */
export function sceneBodies(record: BodyRecord | null, meshes: ReadonlyMap<string, BodyGeometry> | null): Map<string, SceneBody> | null {
  if (record === null || meshes === null) return null;
  const out = new Map<string, SceneBody>();
  for (const p of bodyPeople(record.result)) {
    const geometry = meshes.get(p.mesh);
    if (geometry) out.set(p.key, { geometry, support: p.placement.support_pitch_m, quality: p.summary?.quality.score ?? null });
  }
  return out;
}
