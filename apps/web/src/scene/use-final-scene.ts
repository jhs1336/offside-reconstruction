import { useCallback, useEffect, useState } from 'react';
import { apiUrl } from '../api-url';
import { parseGlb, type BodyGeometry } from '../bodies/glb';
import { ApiError } from '../video/api';
import {
  getFinalScene,
  getStoredScene,
  storeFinalScene,
  type FinalScene,
  type FinalSceneRecord,
  type FinalSceneStatus,
  type SceneApproach,
} from '../world/scene-api';

const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

/** `live`: as the saved inputs give it now; `stored`: as it was stored. */
export type SceneSource = 'live' | 'stored';

export interface FinalSceneState {
  readonly status: FinalSceneStatus | null;
  readonly stored: FinalSceneRecord | null;
  /** The scene shown: the live one, or the stored one. */
  readonly scene: FinalScene | null;
  /** Its bodies' meshes by name, once loaded (null: none, or loading). */
  readonly meshes: ReadonlyMap<string, BodyGeometry> | null;
  readonly busy: boolean;
  readonly error: string | null;
  readonly reload: () => void;
  readonly store: () => Promise<void>;
}

async function fetchMeshes(url: string, signal: AbortSignal): Promise<Map<string, BodyGeometry>> {
  const response = await fetch(apiUrl(url), { signal });
  if (!response.ok) throw new ApiError(`Could not load the body meshes (${response.status}).`, response.status);
  return parseGlb(await response.arrayBuffer());
}

interface Loaded {
  /** What was asked for: incident, bodies, source and reload count. */
  readonly key: string;
  readonly status: FinalSceneStatus | null;
  readonly stored: FinalSceneRecord | null;
  readonly error: string | null;
}

/**
 * One incident's final scene (live or stored), with its bodies' meshes.
 * The last answer is kept while the next one loads (`busy`).
 */
export function useFinalScene(incidentId: string, approach: SceneApproach, source: SceneSource): FinalSceneState {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [meshes, setMeshes] = useState<{ url: string; meshes: ReadonlyMap<string, BodyGeometry> } | null>(null);
  const [meshError, setMeshError] = useState<{ url: string; error: string } | null>(null);
  const [storing, setStoring] = useState<{ busy: boolean; error: string | null }>({ busy: false, error: null });
  const [version, setVersion] = useState(0);
  /** Goes up when meshes that could not be loaded are asked for again. */
  const [meshTry, setMeshTry] = useState(0);
  const key = `${incidentId}|${approach}|${source}|${version}`;

  useEffect(() => {
    const controller = new AbortController();
    const live = getFinalScene(incidentId, approach, controller.signal);
    const kept = source === 'stored' ? getStoredScene(incidentId, controller.signal) : Promise.resolve(null);
    Promise.all([live, kept]).then(
      ([status, stored]) => setLoaded({ key, status, stored, error: null }),
      (err: unknown) => {
        if (!controller.signal.aborted) {
          setLoaded((prev) => ({ key, status: prev?.status ?? null, stored: null, error: message(err) }));
        }
      },
    );
    return () => controller.abort();
  }, [incidentId, approach, source, key]);

  const status = loaded?.status ?? null;
  const stored = loaded?.stored ?? null;
  const scene = source === 'stored' ? (stored?.scene ?? null) : (status?.scene ?? null);
  const url = scene?.bodies?.mesh_url ?? null;
  useEffect(() => {
    if (url === null) return;
    const controller = new AbortController();
    fetchMeshes(url, controller.signal).then(
      (geometry) => setMeshes({ url, meshes: geometry }),
      (err: unknown) => {
        if (!controller.signal.aborted) setMeshError({ url, error: message(err) });
      },
    );
    return () => controller.abort();
  }, [url, meshTry]);

  const meshesFailed = meshError !== null;
  const reload = useCallback(() => {
    setVersion((v) => v + 1);
    if (!meshesFailed) return;
    setMeshError(null);
    setMeshTry((n) => n + 1);
  }, [meshesFailed]);
  const store = useCallback(async () => {
    setStoring({ busy: true, error: null });
    try {
      await storeFinalScene(incidentId, approach);
      setStoring({ busy: false, error: null });
      setVersion((v) => v + 1);
    } catch (err) {
      setStoring({ busy: false, error: message(err) });
    }
  }, [incidentId, approach]);

  const loadError = loaded?.key === key ? loaded.error : null;
  return {
    status,
    stored,
    scene,
    meshes: url !== null && meshes?.url === url ? meshes.meshes : null,
    busy: storing.busy || loaded?.key !== key,
    error: storing.error ?? loadError ?? (url !== null && meshError?.url === url ? meshError.error : null),
    reload,
    store,
  };
}
