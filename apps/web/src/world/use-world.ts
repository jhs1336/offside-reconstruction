import { useEffect, useState } from 'react';
import { getWorld, type SceneReprojection, type WorldOptions, type WorldScene } from './world-api';

export interface WorldState {
  /** The latest scene (kept while the next one loads). */
  readonly scene: WorldScene | null;
  /** The scene drawn back into the frame and compared with it. */
  readonly reprojection: SceneReprojection | null;
  readonly error: string | null;
}

/**
 * The incident's world scene, fetched again whenever `version` changes
 * (pass what the scene is built from: the selection and the body record).
 */
export function useWorldScene(incidentId: string, options: WorldOptions, version: unknown): WorldState {
  const [state, setState] = useState<WorldState>({ scene: null, reprojection: null, error: null });
  const { approach, align = 'image' } = options;
  useEffect(() => {
    const controller = new AbortController();
    getWorld(incidentId, { approach, align }, controller.signal).then(
      (status) =>
        setState({
          scene: status.scene,
          reprojection: status.reprojection ?? null,
          error: status.state === 'ready' ? null : status.reason,
        }),
      (err: unknown) => {
        if (!controller.signal.aborted) setState((s) => ({ ...s, error: err instanceof Error ? err.message : String(err) }));
      },
    );
    return () => controller.abort();
  }, [incidentId, approach, align, version]);
  return state;
}
