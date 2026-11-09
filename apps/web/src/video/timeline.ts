import type { FramePtsList, Rational, VideoSummary } from './api';

/**
 * Every decoded frame of a video in presentation order.
 *
 * A position is an index into `pts`. Frame times always come from the
 * frame's PTS (pts * time base), never from position / frame rate.
 */
export interface Timeline {
  readonly pts: readonly number[];
  /** Seconds for each frame. Used for display and playback pacing only. */
  readonly times: readonly number[];
  readonly timeBase: Rational;
  readonly positionOf: ReadonlyMap<number, number>;
}

/** A frame the user picked, identified exactly by its PTS. */
export interface FrameChoice {
  readonly videoId: string;
  readonly fileName: string;
  readonly pts: number;
  readonly position: number;
  readonly timeS: number;
  readonly timeBase: Rational;
}

export const PLAYBACK_SPEEDS = [0.1, 0.25, 0.5, 1] as const;

export function buildTimeline(list: FramePtsList): Timeline {
  if (list.pts.length === 0) throw new Error('The video has no decoded frames.');
  const { numerator, denominator } = list.time_base;
  return {
    pts: list.pts,
    times: list.pts.map((p) => (p * numerator) / denominator),
    timeBase: list.time_base,
    positionOf: new Map(list.pts.map((p, i) => [p, i])),
  };
}

export function clampPosition(position: number, count: number): number {
  if (count <= 0) return 0;
  return Math.min(Math.max(Math.round(position), 0), count - 1);
}

/** Position of the frame on screen at `seconds`: the last frame at or before it. */
export function positionAtTime(times: readonly number[], seconds: number): number {
  if (times.length === 0 || seconds < times[0]) return 0;
  let lo = 0;
  let hi = times.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (times[mid] <= seconds) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/** Positions from `centre - radius` to `centre + radius`, clipped to the video. */
export function contactWindow(centre: number, radius: number, count: number): number[] {
  const start = clampPosition(centre - radius, count);
  const end = clampPosition(centre + radius, count);
  const positions: number[] = [];
  for (let p = start; p <= end; p += 1) positions.push(p);
  return positions;
}

export function frameChoice(
  timeline: Timeline,
  video: Pick<VideoSummary, 'id' | 'file_name'>,
  position: number,
): FrameChoice {
  const p = clampPosition(position, timeline.pts.length);
  return {
    videoId: video.id,
    fileName: video.file_name,
    pts: timeline.pts[p],
    position: p,
    timeS: timeline.times[p],
    timeBase: timeline.timeBase,
  };
}

/** e.g. "1:02:03.456" or "02:03.456". Rounded to the millisecond for display. */
export function formatClock(seconds: number): string {
  const sign = seconds < 0 ? '-' : '';
  const totalMs = Math.round(Math.abs(seconds) * 1000);
  const ms = totalMs % 1000;
  const totalS = Math.floor(totalMs / 1000);
  const s = totalS % 60;
  const m = Math.floor(totalS / 60) % 60;
  const h = Math.floor(totalS / 3600);
  const mmss = `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${String(ms).padStart(3, '0')}`;
  return sign + (h > 0 ? `${h}:${mmss}` : mmss);
}

export function describeChoice(choice: FrameChoice): string {
  return `Frame ${choice.position + 1} · ${formatClock(choice.timeS)} · PTS ${choice.pts}`;
}

export function sameFrame(a: FrameChoice | null, b: FrameChoice | null): boolean {
  return a !== null && b !== null && a.videoId === b.videoId && a.pts === b.pts;
}
