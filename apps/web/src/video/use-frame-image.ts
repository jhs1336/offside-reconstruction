import { useEffect, useRef, useState } from 'react';

export interface FrameRequest {
  /** Unique per video, frame and image size. */
  readonly key: string;
  readonly url: string;
  readonly pts: number;
  readonly videoId: string;
}

export interface FrameImageState {
  /** The frame currently fully loaded and safe to display. */
  readonly shown: FrameRequest | null;
  readonly error: string | null;
}

/**
 * Load frame images one at a time and expose the most recent one that has
 * finished loading.
 *
 * While a frame is loading, newer requests replace the queued one instead of
 * cancelling the load in progress. During playback this drops frames rather
 * than stalling, and the UI always reports the frame that is actually shown.
 */
export function useFrameImage(request: FrameRequest | null): FrameImageState {
  const [state, setState] = useState<FrameImageState>({ shown: null, error: null });
  const wanted = useRef<FrameRequest | null>(null);
  const inFlight = useRef(false);
  const shownKey = useRef<string | null>(null);
  const mounted = useRef(false);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  useEffect(() => {
    wanted.current = request;
    if (request === null || inFlight.current || shownKey.current === request.key) return;

    const start = (next: FrameRequest) => {
      inFlight.current = true;
      const image = new Image();
      const finish = (ok: boolean) => {
        inFlight.current = false;
        if (!mounted.current) return;
        if (ok) {
          shownKey.current = next.key;
          setState({ shown: next, error: null });
        } else {
          setState((prev) => ({ ...prev, error: `Could not load the frame with PTS ${next.pts}.` }));
        }
        const queued = wanted.current;
        if (queued !== null && queued.key !== next.key && queued.key !== shownKey.current) {
          start(queued);
        }
      };
      image.onload = () => finish(true);
      image.onerror = () => finish(false);
      image.src = next.url;
    };

    start(request);
  }, [request]);

  return state;
}
