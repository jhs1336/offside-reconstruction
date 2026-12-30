/** What this copy of the app offers (`backend/api/features.py`): the website and the desktop app leave parts of it out. */
import { createContext, use, useEffect, useState } from 'react';
import { requestJson } from '../video/api';

export interface Features {
  /** Videos can be opened from the folders of the computer the backend is on. */
  readonly open_local_files: boolean;
  /** What is made is there the next time. */
  readonly keeps_projects: boolean;
  /** How long a stretch can be searched for passes, in seconds (null: a whole match). */
  readonly longest_search_s: number | null;
  readonly developer_tools: boolean;
}

const EVERYTHING: Features = { open_local_files: true, keeps_projects: true, longest_search_s: null, developer_tools: true };

export const FeaturesContext = createContext<Features | null>(null);
/** Null until the backend has said. */
export const useFeatures = (): Features | null => use(FeaturesContext);

/** Asks once. Without an answer nothing is left out: the backend refuses what it does not offer in any case. */
export function useLoadedFeatures(): Features | null {
  const [features, setFeatures] = useState<Features | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    requestJson<Features>('/api/features', { signal: controller.signal }).then(setFeatures, () => {
      if (!controller.signal.aborted) setFeatures(EVERYTHING);
    });
    return () => controller.abort();
  }, []);
  return features;
}
