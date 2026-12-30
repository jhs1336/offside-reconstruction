import { afterEach, describe, expect, it, vi } from 'vitest';

const FRAME = '/api/incidents/inc_1/frame';

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  vi.resetModules();
});

describe('the address of the backend', () => {
  it('is that of the page, unless the build says otherwise', async () => {
    const { apiUrl } = await import('./api-url');
    expect(apiUrl(FRAME)).toBe(FRAME);
  });
  it('can be another, for requests, pictures and links alike', async () => {
    vi.stubEnv('VITE_API_URL', 'https://backend.example/');
    const fetched = vi.fn(async (_url: string) => ({ ok: true, json: async () => [] }));
    vi.stubGlobal('fetch', fetched);
    const { apiUrl } = await import('./api-url');
    expect(apiUrl(FRAME)).toBe(`https://backend.example${FRAME}`);
    expect(apiUrl(apiUrl(FRAME))).toBe(`https://backend.example${FRAME}`);

    const [incidents, video, projects, scenes, bodies] = await Promise.all([
      import('./video/incidents-api'), import('./video/api'), import('./projects/projects-api'), import('./world/scene-api'), import('./bodies/bodies-api'),
    ]);
    await incidents.listIncidents();
    await scenes.getFinalScene('inc_1', 'auto');
    expect(fetched.mock.calls.map(([url]) => url)).toEqual(['https://backend.example/api/incidents', 'https://backend.example/api/incidents/inc_1/scene?approach=auto']);
    for (const url of [incidents.incidentFrameUrl('inc_1'), video.frameImageUrl('vid_1', 4), video.frameThumbnailUrl('vid_1', 4), projects.exportUrl('prj_1', true), scenes.finalSceneUrl('inc_1'), bodies.bodyMeshUrl('inc_1', 'hybrid', 'v')]) {
      expect(url).toMatch(/^https:\/\/backend\.example\/api\/[^:]+$/);
    }
  });
});
