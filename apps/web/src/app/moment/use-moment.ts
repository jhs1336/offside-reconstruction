/** Going through a video to the frame where the ball is played: playing, stepping, and the passes found in it. */
import { useCallback, useEffect, useMemo, useState } from 'react';
import { recommendedFrame, touchWindow, type PassRecord, type TouchRecord } from '../../passes/pass-scan-api';
import { usePassScans } from '../../passes/use-pass-scans';
import type { VideoSummary } from '../../video/api';
import { playbackMaxWidth } from '../../video/frame-buffer';
import { isTyping } from '../../video/keys';
import { clampPosition, type Timeline } from '../../video/timeline';
import { useFrameBuffer } from '../../video/use-frame-buffer';
import { usePlaybackClock } from '../../video/use-playback-clock';
import type { P2 } from '../pitch';

/** Frames shown at once under the picture. */
export const STRIP = 15;
/** Frames loaded ahead before playing starts (~240 ms at 25 fps). */
const START_BUFFER = 6;

export interface Suggested {
  readonly scanId: string;
  readonly touch: TouchRecord;
}

export function useMoment({ video, timeline, start, active, ballAt }: {
  readonly video: VideoSummary | null;
  readonly timeline: Timeline | null;
  /** The frame to open at. */
  readonly start: number;
  readonly active: boolean;
  /** Where the ball is in a frame, when it was followed. */
  readonly ballAt?: (frame: number) => P2 | null;
}) {
  const videoId = video?.id ?? null;
  const details = video?.details ?? null;
  const count = timeline?.pts.length ?? 0;
  const [position, setPosition] = useState(start);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [chosen, setChosen] = useState<Suggested | null>(null);
  // A video that has just opened starts at its frame.
  const [openedFor, setOpenedFor] = useState<string | null>(null);
  const key = videoId !== null && timeline !== null ? `${videoId}:${start}` : null;
  if (key !== openedFor) {
    setOpenedFor(key);
    setPosition(clampPosition(start, count));
    setPlaying(false);
    setChosen(null);
  }
  if (!active && playing) setPlaying(false);
  const scans = usePassScans(details !== null ? videoId : null, active);

  const { shown, error, bufferedAhead } = useFrameBuffer({
    videoId, timeline, position, playing, playbackMaxWidth: details !== null ? playbackMaxWidth(details.width) : undefined,
  });
  const here = shown !== null && shown.videoId === videoId ? shown : null;
  // While playing, frames can be left out: this is the one really shown.
  const frame = playing && here !== null ? here.position : position;
  const [primed, setPrimed] = useState(false);
  if (!playing && primed) setPrimed(false);
  if (playing && !primed && bufferedAhead >= Math.min(START_BUFFER, Math.max(count - position, 1))) setPrimed(true);
  const onEnd = useCallback(() => setPlaying(false), []);
  usePlaybackClock(playing && primed, speed, timeline?.times ?? null, position, setPosition, onEnd);

  const goTo = useCallback((p: number) => {
    setPlaying(false);
    setPosition(clampPosition(p, count));
  }, [count]);
  const step = useCallback((by: number) => goTo(frame + by), [goTo, frame]);
  const toggle = useCallback(() => {
    if (count === 0) return;
    if (playing) goTo(frame);
    else {
      if (position >= count - 1) setPosition(0);
      setPlaying(true);
    }
  }, [count, playing, frame, position, goTo]);
  useEffect(() => {
    if (!active || count === 0) return;
    const onKey = (e: KeyboardEvent) => {
      if (isTyping(e.target) || e.altKey || e.ctrlKey || e.metaKey) return;
      if (e.key === ' ' && !(e.target instanceof HTMLButtonElement)) {
        e.preventDefault();
        toggle();
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        if ((e.target as Element).closest?.('[role="separator"]')) return;
        e.preventDefault();
        step((e.key === 'ArrowLeft' ? -1 : 1) * (e.shiftKey ? 10 : 1));
      }
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [active, count, toggle, step]);

  const choose = (touch: TouchRecord) => {
    if (scans.selectedId === null) return;
    setChosen({ scanId: scans.selectedId, touch });
    goTo(recommendedFrame(touch));
  };
  // The suggestion counts only for the frames round it; anywhere else the frame is the user's own choice.
  const window = chosen === null ? null : touchWindow(chosen.touch);
  const suggested = window !== null && frame >= window.first && frame <= window.last ? chosen : null;
  const passes = scans.status?.passes ?? null;
  /** The pass that starts with each touch. */
  const passOf = useMemo(() => new Map<string, PassRecord>((passes ?? []).map((p) => [p.touch_id, p])), [passes]);
  const likely = useMemo(() => new Map((chosen?.touch.refinement?.frames ?? []).map((f) => [f.frame_index, f.probability])), [chosen]);
  const ball = useCallback(
    (f: number): P2 | null => chosen?.touch.refinement?.frames.find((r) => r.frame_index === f)?.ball
      ?? (chosen === null ? undefined : passOf.get(chosen.touch.id)?.ball.find((b) => b.frame_index === f)?.point) ?? ballAt?.(f) ?? null,
    [chosen, passOf, ballAt],
  );

  // The strip turns over by whole pages, so that stepping does not move it under the pointer.
  const middle = chosen !== null ? recommendedFrame(chosen.touch) : start;
  const [stillFrame, setStillFrame] = useState(position);
  if (!playing && stillFrame !== position) setStillFrame(position);
  const page = Math.floor((stillFrame - (middle - (STRIP - 1) / 2)) / STRIP);
  const from = Math.max(0, Math.min(Math.max(0, count - STRIP), middle - (STRIP - 1) / 2 + page * STRIP));
  const strip = Array.from({ length: Math.min(STRIP, count) }, (_, i) => from + i);

  return {
    video, videoId, timeline, details, count,
    width: details?.width ?? 1280, height: details?.height ?? 720,
    frame, playing, speed, setSpeed, toggle, step, goTo,
    src: here?.url ?? null,
    /** The full-quality image of exactly this frame is on screen. */
    settled: !playing && here?.mode === 'paused' && here.position === position,
    error,
    time: (f: number) => timeline?.times[f] ?? 0,
    frameSeconds: details?.measured_frame_rate ? 1 / details.measured_frame_rate : 0.04,
    strip, scans, passes, passOf, pass: chosen === null ? null : (passOf.get(chosen.touch.id) ?? null), chosen, suggested, likely, choose, ball,
  };
}
export type Moment = ReturnType<typeof useMoment>;
