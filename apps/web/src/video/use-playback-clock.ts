import { useEffect, useRef } from 'react';
import { positionAtTime } from './timeline';

/**
 * While `playing`, move the position forward in real time using each
 * frame's PTS time, scaled by `speed`. Variable-frame-rate video therefore
 * plays with its real timing. Calls `onEnd` at the last frame.
 */
export function usePlaybackClock(
  playing: boolean,
  speed: number,
  times: readonly number[] | null,
  position: number,
  setPosition: (position: number) => void,
  onEnd: () => void,
): void {
  const positionRef = useRef(position);
  const callbacks = useRef({ setPosition, onEnd });

  // Declared before the clock effect so it runs first in the same commit.
  useEffect(() => {
    positionRef.current = position;
  }, [position]);

  useEffect(() => {
    callbacks.current = { setPosition, onEnd };
  });

  useEffect(() => {
    if (!playing || times === null || times.length === 0) return;
    const startTime = times[positionRef.current];
    const startWall = performance.now();
    let handle = 0;

    const tick = (now: number) => {
      // The first animation-frame timestamp can be slightly earlier than
      // startWall; never let that step back a frame.
      const elapsed = Math.max(0, now - startWall) / 1000;
      const next = positionAtTime(times, startTime + elapsed * speed);
      if (next !== positionRef.current) {
        positionRef.current = next;
        callbacks.current.setPosition(next);
      }
      if (next >= times.length - 1) {
        callbacks.current.onEnd();
        return;
      }
      handle = requestAnimationFrame(tick);
    };

    handle = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(handle);
  }, [playing, speed, times]);
}
