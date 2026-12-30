import { renderHook, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { usePassScans } from './use-pass-scans';

afterEach(() => vi.unstubAllGlobals());

it('knows how long a frame took in the last searches of the video', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => new Response('{"scans": [], "seconds_per_frame": 0.31}', { headers: { 'Content-Type': 'application/json' } })));
  const { result } = renderHook(() => usePassScans('vid_1', true));
  expect(result.current.pace).toBeNull();
  await waitFor(() => expect(result.current.pace).toBe(0.31));
});
