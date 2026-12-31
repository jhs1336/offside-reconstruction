import { useCallback, useEffect, useState } from 'react';
import { apiFetch } from '../api-url';
import { ApiError } from '../video/api';
import {
  bodyMeshUrl,
  getBodies,
  reconstructBodies,
  type BodyApproach,
  type BodyStatus,
  type ReconstructOptions,
} from './bodies-api';
import { parseGlb, type BodyGeometry } from './glb';

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

export interface BodiesState {
  readonly status: BodyStatus | null;
  /** The record's meshes by person key, once loaded. */
  readonly meshes: ReadonlyMap<string, BodyGeometry> | null;
  readonly busy: boolean;
  readonly error: string | null;
  readonly reconstruct: (options: ReconstructOptions) => Promise<void>;
  readonly reload: () => Promise<void>;
}

async function fetchMeshes(incidentId: string, status: BodyStatus, signal?: AbortSignal) {
  if (status.record === null) return null;
  const response = await apiFetch(bodyMeshUrl(incidentId, status.approach, status.record.created_at), { signal });
  if (!response.ok) throw new ApiError(`Could not load the body meshes (${response.status}).`, response.status);
  return parseGlb(await response.arrayBuffer());
}

/** One incident's 3D bodies of one approach: the saved record and its meshes. */
export function useBodies(incidentId: string, approach: BodyApproach = 'appearance'): BodiesState {
  const [status, setStatus] = useState<BodyStatus | null>(null);
  const [meshes, setMeshes] = useState<ReadonlyMap<string, BodyGeometry> | null>(null);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(
    async (signal?: AbortSignal) => {
      const next = await getBodies(incidentId, approach, signal);
      const geometry = await fetchMeshes(incidentId, next, signal);
      return { next, geometry };
    },
    [incidentId, approach],
  );

  useEffect(() => {
    const controller = new AbortController();
    load(controller.signal).then(
      ({ next, geometry }) => {
        setStatus(next);
        setMeshes(geometry);
        setBusy(false);
      },
      (err: unknown) => {
        if (controller.signal.aborted) return;
        setError(message(err));
        setBusy(false);
      },
    );
    return () => controller.abort();
  }, [load]);

  const run = useCallback(
    async (work: () => Promise<void>) => {
      setBusy(true);
      setError(null);
      try {
        await work();
      } catch (err) {
        setError(message(err));
      } finally {
        setBusy(false);
      }
    },
    [],
  );

  const reload = useCallback(
    () =>
      run(async () => {
        const { next, geometry } = await load();
        setStatus(next);
        setMeshes(geometry);
      }),
    [load, run],
  );
  const reconstruct = useCallback(
    (options: ReconstructOptions) =>
      run(async () => {
        await reconstructBodies(incidentId, approach, options);
        const { next, geometry } = await load();
        setStatus(next);
        setMeshes(geometry);
      }),
    [incidentId, approach, load, run],
  );

  return { status, meshes, busy, error, reconstruct, reload };
}
