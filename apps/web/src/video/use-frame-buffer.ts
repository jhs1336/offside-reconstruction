import { useEffect, useRef, useState } from 'react';
import { pictureFailed } from '../api-url';
import { frameImageUrl } from './api';
import { countBufferedAhead, pickPlaybackPosition, prefetchPositions } from './frame-buffer';
import { clampPosition, type Timeline } from './timeline';

/** Frames kept loading ahead of the playback clock. */
export const LOOKAHEAD = 12;
/** Image requests running at once. Browsers allow about 6 per host. */
export const MAX_IN_FLIGHT = 4;
/** Loaded frames just behind the clock are kept in case nothing newer is ready. */
const KEEP_BEHIND = 4;

type Mode = 'paused' | 'playback';

export interface BufferedFrame {
  readonly key: string;
  readonly url: string;
  readonly videoId: string;
  readonly pts: number;
  readonly position: number;
  /** 'paused' frames are full quality; 'playback' frames are lighter. */
  readonly mode: Mode;
}

interface ReadyFrame extends BufferedFrame {
  /** Held so the browser keeps the decoded image in memory. */
  readonly image: HTMLImageElement;
}

export interface FrameBufferOptions {
  readonly videoId: string | null;
  readonly timeline: Timeline | null;
  readonly position: number;
  readonly playing: boolean;
  /** Width for playback frames; undefined sends them full size. */
  readonly playbackMaxWidth?: number;
}

export interface FrameBufferState {
  /** The frame to display. It has already loaded and decoded. */
  readonly shown: BufferedFrame | null;
  readonly error: string | null;
  /** Loaded playback frames in an unbroken run from the current position. */
  readonly bufferedAhead: number;
}

interface Keep {
  readonly videoId: string | null;
  readonly position: number;
  readonly playing: boolean;
  readonly pausedKey: string | null;
}

interface Loader {
  wanted: BufferedFrame[];
  keep: Keep;
  readyKeys: Set<string>;
  readonly inFlight: Map<string, HTMLImageElement>;
  readonly failed: Set<string>;
  mounted: boolean;
  readonly onReady: (frame: ReadyFrame) => void;
  readonly onError: (key: string) => void;
}

function describeFrame(
  videoId: string,
  timeline: Timeline,
  position: number,
  mode: Mode,
  maxWidth?: number,
): BufferedFrame {
  const pts = timeline.pts[position];
  const url =
    mode === 'paused'
      ? frameImageUrl(videoId, pts, { quality: 92 })
      : frameImageUrl(videoId, pts, { maxWidth, quality: 75 });
  return { key: `${mode}:${url}`, url, videoId, pts, position, mode };
}

function shouldKeep(frame: BufferedFrame, keep: Keep): boolean {
  if (frame.videoId !== keep.videoId) return false;
  if (frame.mode === 'paused') return frame.key === keep.pausedKey;
  return (
    keep.playing &&
    frame.position >= keep.position - KEEP_BEHIND &&
    frame.position <= keep.position + LOOKAHEAD
  );
}

function cancel(image: HTMLImageElement): void {
  image.src = '';
}

/** Cancel requests no longer wanted, then start wanted ones up to the limit. */
function schedule(loader: Loader): void {
  const wantedKeys = new Set(loader.wanted.map((frame) => frame.key));
  for (const [key, image] of loader.inFlight) {
    if (!wantedKeys.has(key)) {
      loader.inFlight.delete(key);
      cancel(image);
    }
  }
  // Forget failures once a frame is no longer wanted, so returning to it retries.
  for (const key of loader.failed) if (!wantedKeys.has(key)) loader.failed.delete(key);

  for (const frame of loader.wanted) {
    if (loader.inFlight.size >= MAX_IN_FLIGHT) break;
    const key = frame.key;
    if (loader.inFlight.has(key) || loader.readyKeys.has(key) || loader.failed.has(key)) continue;
    start(loader, frame);
  }
}

function start(loader: Loader, frame: BufferedFrame): void {
  const image = new Image();
  loader.inFlight.set(frame.key, image);
  image.src = frame.url;
  const settle = (ok: boolean) => {
    if (loader.inFlight.get(frame.key) !== image) return; // cancelled
    loader.inFlight.delete(frame.key);
    if (!loader.mounted) return;
    if (ok) {
      loader.readyKeys.add(frame.key);
      loader.onReady({ ...frame, image });
    } else {
      loader.failed.add(frame.key);
      loader.onError(frame.key);
      pictureFailed(frame.url);
    }
    schedule(loader);
  };
  // decode() settles once the image is downloaded and decoded, so showing
  // it later cannot stall on decoding.
  image.decode().then(
    () => settle(true),
    () => settle(false),
  );
}

function emptyKeep(): Keep {
  return { videoId: null, position: 0, playing: false, pausedKey: null };
}

function createLoader(
  setReady: (update: (prev: ReadonlyMap<string, ReadyFrame>) => ReadonlyMap<string, ReadyFrame>) => void,
  setErrorKey: (update: (prev: string | null) => string | null) => void,
): Loader {
  const loader: Loader = {
    wanted: [],
    keep: emptyKeep(),
    readyKeys: new Set(),
    inFlight: new Map(),
    failed: new Set(),
    mounted: false,
    onReady: (frame) => {
      setReady((prev) => {
        const next = new Map<string, ReadyFrame>();
        for (const f of prev.values()) if (shouldKeep(f, loader.keep)) next.set(f.key, f);
        if (shouldKeep(frame, loader.keep)) next.set(frame.key, frame);
        loader.readyKeys = new Set(next.keys());
        return next;
      });
      setErrorKey((key) => (key === frame.key ? null : key));
    },
    onError: (key) => setErrorKey(() => key),
  };
  return loader;
}

/**
 * Load the frames the frame selection tool needs.
 *
 * Paused: only the current frame, at full quality. Playing: the current
 * frame and up to LOOKAHEAD frames after it, so one slow frame does not
 * freeze the picture. During playback the newest loaded frame at or before
 * the clock is shown, and the picture never steps backwards.
 */
export function useFrameBuffer({
  videoId,
  timeline,
  position,
  playing,
  playbackMaxWidth,
}: FrameBufferOptions): FrameBufferState {
  const [ready, setReady] = useState<ReadonlyMap<string, ReadyFrame>>(() => new Map());
  const [errorKey, setErrorKey] = useState<string | null>(null);
  const [displayed, setDisplayed] = useState<BufferedFrame | null>(null);
  // Mutable scheduling state lives in a ref and is only touched in effects
  // and image callbacks, never during render.
  const loaderRef = useRef<Loader | null>(null);

  // Declared first so `mounted` is set before the first schedule runs.
  useEffect(() => {
    const loader = (loaderRef.current ??= createLoader(setReady, setErrorKey));
    loader.mounted = true;
    return () => {
      loader.mounted = false;
      for (const image of loader.inFlight.values()) cancel(image);
      loader.inFlight.clear();
    };
  }, []);

  useEffect(() => {
    const loader = (loaderRef.current ??= createLoader(setReady, setErrorKey));
    if (videoId === null || timeline === null || timeline.pts.length === 0) {
      loader.wanted = [];
      loader.keep = emptyKeep();
    } else {
      const count = timeline.pts.length;
      const p = clampPosition(position, count);
      const paused = describeFrame(videoId, timeline, p, 'paused');
      loader.wanted = playing
        ? prefetchPositions(p, count, LOOKAHEAD).map((q) =>
            describeFrame(videoId, timeline, q, 'playback', playbackMaxWidth),
          )
        : [paused];
      loader.keep = { videoId, position: p, playing, pausedKey: paused.key };
    }
    schedule(loader);
  }, [videoId, timeline, position, playing, playbackMaxWidth]);

  let candidate: BufferedFrame | null = null;
  let bufferedAhead = 0;
  let pausedFrame: BufferedFrame | null = null;
  if (videoId !== null && timeline !== null && timeline.pts.length > 0) {
    const count = timeline.pts.length;
    const p = clampPosition(position, count);
    if (playing) {
      const byPosition = new Map<number, ReadyFrame>();
      const from = Math.max(p - KEEP_BEHIND, 0);
      for (const q of prefetchPositions(from, count, p - from + LOOKAHEAD)) {
        const key = describeFrame(videoId, timeline, q, 'playback', playbackMaxWidth).key;
        const frame = ready.get(key);
        if (frame !== undefined) byPosition.set(q, frame);
      }
      // Never step back past the frame on screen. Ignore that floor when the
      // frame on screen is ahead of the clock (play pressed after seeking back).
      const floor =
        displayed !== null &&
        displayed.videoId === videoId &&
        displayed.mode === 'playback' &&
        displayed.position <= p
          ? displayed.position
          : null;
      const best = pickPlaybackPosition(p, byPosition.keys(), floor);
      candidate = best === null ? null : (byPosition.get(best) ?? null);
      bufferedAhead = countBufferedAhead(p, count, (q) => byPosition.has(q));
    } else {
      pausedFrame = describeFrame(videoId, timeline, p, 'paused');
      candidate = ready.get(pausedFrame.key) ?? null;
    }
  }

  // Remember what is on screen. This settles: a playback candidate never
  // moves below the frame already displayed.
  if (candidate !== null && candidate.key !== displayed?.key) setDisplayed(candidate);

  const shown = candidate ?? (displayed !== null && displayed.videoId === videoId ? displayed : null);
  const error =
    pausedFrame !== null && errorKey === pausedFrame.key
      ? `Could not load the frame with PTS ${pausedFrame.pts}.`
      : null;

  return { shown, error, bufferedAhead };
}
