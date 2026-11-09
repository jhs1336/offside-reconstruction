import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { buildTimeline } from './timeline';
import { LOOKAHEAD, MAX_IN_FLIGHT, useFrameBuffer, type FrameBufferOptions } from './use-frame-buffer';

/** Stands in for the browser's Image so loads finish only when a test says so. */
class FakeImage {
  static all: FakeImage[] = [];
  src = '';
  private resolve: (() => void) | null = null;
  private reject: ((reason: unknown) => void) | null = null;

  constructor() {
    FakeImage.all.push(this);
  }

  decode(): Promise<void> {
    return new Promise((resolve, reject) => {
      this.resolve = resolve;
      this.reject = reject;
    });
  }

  load(): void {
    this.resolve?.();
  }

  fail(): void {
    this.reject?.(new Error('failed'));
  }
}

const MS = { numerator: 1, denominator: 1000 };
// 30 frames, 40 ms apart.
const TIMELINE = buildTimeline({ time_base: MS, pts: Array.from({ length: 30 }, (_, i) => i * 40) });

const base: FrameBufferOptions = {
  videoId: 'v1',
  timeline: TIMELINE,
  position: 0,
  playing: false,
};

const active = () => FakeImage.all.filter((image) => image.src !== '');
const ptsOf = (image: FakeImage) => Number(/\/frames\/(\d+)\/image/.exec(image.src)?.[1]);
const imageFor = (pts: number) => FakeImage.all.find((image) => image.src !== '' && ptsOf(image) === pts);

async function finish(pts: number, ok = true) {
  const image = imageFor(pts);
  if (image === undefined) throw new Error(`no request for PTS ${pts}`);
  await act(async () => {
    if (ok) image.load();
    else image.fail();
  });
}

beforeEach(() => {
  FakeImage.all = [];
  vi.stubGlobal('Image', FakeImage);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('useFrameBuffer while paused', () => {
  it('loads only the current frame, at full quality', async () => {
    const { result } = renderHook((props) => useFrameBuffer(props), {
      initialProps: { ...base, position: 3 },
    });
    expect(active().map(ptsOf)).toEqual([120]);
    expect(active()[0].src).toContain('quality=92');
    expect(result.current.shown).toBeNull();

    await finish(120);
    expect(result.current.shown?.pts).toBe(120);
  });

  it('reports a failed frame and retries it after moving away and back', async () => {
    const { result, rerender } = renderHook((props) => useFrameBuffer(props), {
      initialProps: { ...base, position: 1 },
    });
    await finish(40, false);
    expect(result.current.error).toContain('PTS 40');

    rerender({ ...base, position: 2 });
    expect(result.current.error).toBeNull();
    rerender({ ...base, position: 1 });
    // The failed request plus a fresh retry.
    expect(FakeImage.all.filter((image) => ptsOf(image) === 40)).toHaveLength(2);
  });
});

describe('useFrameBuffer while playing', () => {
  it(`keeps at most ${MAX_IN_FLIGHT} requests running, in frame order`, () => {
    renderHook((props) => useFrameBuffer(props), { initialProps: { ...base, playing: true } });
    expect(active().map(ptsOf)).toEqual([0, 40, 80, 120]);
    expect(active()[0].src).toContain('quality=75');
  });

  it(`refills as frames load, up to ${LOOKAHEAD} frames ahead`, async () => {
    const { result } = renderHook((props) => useFrameBuffer(props), {
      initialProps: { ...base, playing: true },
    });
    for (let i = 0; i <= LOOKAHEAD + 2; i += 1) {
      const next = imageFor(i * 40);
      if (next === undefined) break;
      await finish(i * 40);
    }
    // Frames 0..LOOKAHEAD are loaded and nothing further is requested.
    expect(result.current.bufferedAhead).toBe(LOOKAHEAD + 1);
    expect(FakeImage.all).toHaveLength(LOOKAHEAD + 1);
  });

  it('shows the newest loaded frame at or before the clock', async () => {
    const { result, rerender } = renderHook((props) => useFrameBuffer(props), {
      initialProps: { ...base, playing: true },
    });
    await finish(80);
    expect(result.current.shown).toBeNull(); // frame 2 is ahead of the clock

    await finish(0);
    expect(result.current.shown?.position).toBe(0);

    rerender({ ...base, playing: true, position: 3 });
    expect(result.current.shown?.position).toBe(2); // frame 3 not loaded yet

    await finish(120);
    expect(result.current.shown?.position).toBe(3);
  });

  it('does not count a full-quality paused frame as playback-ready', async () => {
    const { result, rerender } = renderHook((props) => useFrameBuffer(props), {
      initialProps: { ...base, position: 2 },
    });
    await finish(80);
    expect(result.current.shown?.mode).toBe('paused');

    rerender({ ...base, position: 2, playing: true });
    expect(result.current.bufferedAhead).toBe(0);
  });

  it('cancels requests the clock has passed', async () => {
    const { rerender } = renderHook((props) => useFrameBuffer(props), {
      initialProps: { ...base, playing: true },
    });
    rerender({ ...base, playing: true, position: 2 });
    expect(active().map(ptsOf)).toEqual([80, 120, 160, 200]);
  });

  it('cancels prefetching when paused and loads the full-quality frame', () => {
    const { rerender } = renderHook((props) => useFrameBuffer(props), {
      initialProps: { ...base, playing: true },
    });
    rerender({ ...base, playing: false });
    expect(active()).toHaveLength(1);
    expect(active()[0].src).toContain('quality=92');
  });

  it('asks for scaled-down frames only when a playback width is given', () => {
    const { rerender } = renderHook((props) => useFrameBuffer(props), {
      initialProps: { ...base, playing: true },
    });
    expect(active()[0].src).not.toContain('max_width');

    rerender({ ...base, playing: true, playbackMaxWidth: 1280 });
    expect(active()[0].src).toContain('max_width=1280');
  });
});
