import { useCallback, useEffect, useRef, useState } from 'react';
import { getVideo, listFrames, registerLocalVideo, type VideoSummary } from './api';
import { buildTimeline, type Timeline } from './timeline';

const POLL_MS = 500;
const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

export interface VideoLoaderState {
  readonly video: VideoSummary | null;
  readonly timeline: Timeline | null;
  readonly loading: boolean;
  readonly error: string | null;
  readonly load: (path: string) => Promise<void>;
}

/** A video the backend has already, by its ID: one that was sent to it. */
const IS_ID = /^vid_[0-9a-f]+$/;

/**
 * Register a video by local path (or take one by its ID), wait for the backend to finish probing
 * it, then fetch the PTS of every frame. Starting a new load abandons any
 * load still in progress.
 */
export function useVideoLoader(): VideoLoaderState {
  const [video, setVideo] = useState<VideoSummary | null>(null);
  const [timeline, setTimeline] = useState<Timeline | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const generation = useRef(0);

  useEffect(() => {
    const ref = generation;
    return () => {
      ref.current += 1; // stop polling after unmount
    };
  }, []);

  const load = useCallback(async (path: string) => {
    generation.current += 1;
    const mine = generation.current;
    const current = () => mine === generation.current;

    setLoading(true);
    setError(null);
    setVideo(null);
    setTimeline(null);
    try {
      let summary = await (IS_ID.test(path) ? getVideo(path) : registerLocalVideo(path));
      while (current()) {
        setVideo(summary);
        if (summary.status !== 'probing') break;
        await sleep(POLL_MS);
        if (!current()) return;
        summary = await getVideo(summary.id);
      }
      if (!current()) return;
      if (summary.status === 'failed') {
        throw new Error(summary.error ?? 'The video could not be probed.');
      }
      const frames = await listFrames(summary.id);
      if (current()) setTimeline(buildTimeline(frames));
    } catch (err) {
      if (current()) setError(err instanceof Error ? err.message : String(err));
    } finally {
      if (current()) setLoading(false);
    }
  }, []);

  return { video, timeline, loading, error, load };
}
