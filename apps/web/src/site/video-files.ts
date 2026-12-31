/** The videos the visitor chose: held while the page is open, and saved in the browser unless they turned that off. */
import { keep, readKept } from '../app/keep';
import type { VideoSummary } from '../video/api';
import { askJson, withJson } from './ask';
import { getVideoFile, putVideo } from './shelf';
import { sendFile, type OnShare } from './upload';

const held = new Map<string, { readonly name: string; readonly file: Blob }>();

const KEEP_VIDEOS = 'site.keepVideos';
export const keepsVideos = (): boolean => readKept(KEEP_VIDEOS, true);
export const setKeepsVideos = (on: boolean): void => keep(KEEP_VIDEOS, on);

export const videoFileOf = async (id: string) => held.get(id) ?? (await getVideoFile(id).catch(() => null));

/** To the backend, which knows it again by what is in it. */
export async function sendVideo(file: Blob, name: string, onShare?: OnShare, signal?: AbortSignal): Promise<VideoSummary> {
  const upload = await sendFile(file, onShare, signal);
  const video = await askJson<VideoSummary>(`/api/uploads/${upload}/video`, { ...withJson('POST', { file_name: name }), signal });
  held.set(video.id, { name, file });
  return video;
}

/** Save one that an incident is from. It is of use without: what goes wrong is for whoever asks. */
export async function saveVideo(id: string): Promise<void> {
  const video = held.get(id);
  if (video === undefined || !keepsVideos() || (await getVideoFile(id)) !== null) return;
  await putVideo(id, video.name, video.file);
}
