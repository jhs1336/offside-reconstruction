/**
 * Pure rules for loading frames ahead during playback. Kept separate from
 * the React hook so they can be tested directly.
 */

/** Videos wider than this are scaled down to it for playback. */
export const PLAYBACK_RESIZE_ABOVE = 1280;

/**
 * Width to request for playback frames, or undefined for full size.
 *
 * Resizing costs more than it saves for 720p and smaller video (measured
 * ~13 ms to resize vs ~2 ms saved in encoding), so those are sent full size.
 */
export function playbackMaxWidth(videoWidth: number): number | undefined {
  return videoWidth > PLAYBACK_RESIZE_ABOVE ? PLAYBACK_RESIZE_ABOVE : undefined;
}

/** Positions to have loaded during playback: the current frame and `lookahead` after it. */
export function prefetchPositions(position: number, count: number, lookahead: number): number[] {
  const start = Math.max(position, 0);
  const end = Math.min(position + lookahead, count - 1);
  const positions: number[] = [];
  for (let p = start; p <= end; p += 1) positions.push(p);
  return positions;
}

/**
 * Which loaded frame to show during playback: the newest one at or before
 * the clock position, and never one older than `floor` (the frame already
 * on screen). Returns null when no loaded frame qualifies.
 */
export function pickPlaybackPosition(
  position: number,
  ready: Iterable<number>,
  floor: number | null,
): number | null {
  let best: number | null = null;
  for (const p of ready) {
    if (p > position) continue;
    if (floor !== null && p < floor) continue;
    if (best === null || p > best) best = p;
  }
  return best;
}

/** Loaded frames in an unbroken run starting at `position`. */
export function countBufferedAhead(
  position: number,
  count: number,
  isReady: (position: number) => boolean,
): number {
  let n = 0;
  for (let p = Math.max(position, 0); p < count && isReady(p); p += 1) n += 1;
  return n;
}
