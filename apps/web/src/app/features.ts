/** What this copy of the app offers (`backend/api/features.py`): the website and the desktop app leave parts of it out. */
import { createContext, use, useEffect, useState } from 'react';
import offers from '../site/offers.json';
import { WEBSITE } from '../site/on';
import { requestJson } from '../video/api';

export interface Features {
  /** Videos can be opened from the folders of the computer the backend is on. */
  readonly open_local_files: boolean;
  /** One can be chosen anywhere on it, in Windows' own dialog. */
  readonly choose_files: boolean;
  /** What is made is there the next time. */
  readonly keeps_projects: boolean;
  /** How long a stretch can be searched for passes, in seconds (null: a whole match). */
  readonly longest_search_s: number | null;
  /** The largest video that is taken, in millions of bytes, and the longest in seconds (null: any). */
  readonly largest_video_mb: number | null;
  readonly longest_video_s: number | null;
  readonly developer_tools: boolean;
  /** The desktop app: it knows where it keeps things, and ends with its last page (`this-app.ts`). */
  readonly looks_after_itself: boolean;
}

const EVERYTHING: Features = { open_local_files: true, choose_files: false, keeps_projects: true, longest_search_s: null, largest_video_mb: null, longest_video_s: null, developer_tools: true, looks_after_itself: false };

export const FeaturesContext = createContext<Features | null>(null);
/** Null until the backend has said. */
export const useFeatures = (): Features | null => use(FeaturesContext);

/** Asks once. Without an answer nothing is left out: the backend refuses what it does not offer in any case. The website knows without asking: there is no backend yet. */
export function useLoadedFeatures(): Features | null {
  const [features, setFeatures] = useState<Features | null>(WEBSITE ? offers : null);
  useEffect(() => {
    if (WEBSITE) return;
    const controller = new AbortController();
    requestJson<Features>('/api/features', { signal: controller.signal }).then(setFeatures, () => {
      if (!controller.signal.aborted) setFeatures(EVERYTHING);
    });
    return () => controller.abort();
  }, []);
  return features;
}
