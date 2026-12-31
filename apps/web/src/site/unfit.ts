/** Whether a file can be used, as far as the browser can tell: before a server is started for it, and before it is sent. */
import type { Features } from '../app/features';
import { clock, fileSize } from '../app/format';

export const KINDS = ['.mp4', '.mov', '.m4v', '.mkv', '.webm', '.avi', '.ts', '.mts'];
/** Clips are often some frames longer than they were cut to (as `LENGTH_SLACK_S` in the backend). */
const SLACK_S = 1;

/** How long a video is, if this browser can read it. */
async function secondsOf(file: Blob): Promise<number | null> {
  const url = URL.createObjectURL(file);
  const video = document.createElement('video');
  try {
    return await new Promise((done) => {
      setTimeout(() => done(null), 4000);
      video.preload = 'metadata';
      video.onloadedmetadata = () => done(Number.isFinite(video.duration) ? video.duration : null);
      video.onerror = () => done(null);
      video.src = url;
    });
  } finally {
    video.removeAttribute('src');
    URL.revokeObjectURL(url);
  }
}
/** Why a file cannot be used (null: it can be, as far as can be told here). The backend looks at it again. */
export async function whyUnfit(file: File, { largest_video_mb: most, longest_video_s: longest }: Pick<Features, 'largest_video_mb' | 'longest_video_s'>, length = secondsOf): Promise<string | null> {
  if (!KINDS.some((k) => file.name.toLowerCase().endsWith(k))) return `${file.name} is not a video that can be read here (${KINDS.map((k) => k.slice(1)).join(', ')}).`;
  if (most !== null && file.size > most * 1e6) return `This video is ${fileSize(file.size)}. It can be at most ${most} MB: cut it to the seconds around the pass.`;
  const seconds = longest === null ? null : await length(file);
  if (longest !== null && seconds !== null && seconds > longest + SLACK_S) return `This video is ${clock(seconds, 0)} long. It can be at most ${longest} seconds: cut it to the seconds around the pass.`;
  return null;
}
