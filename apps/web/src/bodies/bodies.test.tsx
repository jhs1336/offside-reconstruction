import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import { parseGlb } from './glb';
import { BodyPanel } from './BodyPanel';
import { sceneBodies } from './scene-bodies';
import type { BodyRecord, PersonBody } from './bodies-api';
import type { BodiesState } from './use-bodies';

/** A glTF binary as the backend writes it: shared indices, one mesh per person. */
function glb(meshes: Record<string, number[]>, indices: number[]): ArrayBuffer {
  const parts: Uint8Array[] = [];
  const views: object[] = [];
  const accessors: object[] = [];
  let offset = 0;
  const add = (bytes: Uint8Array, accessor: object) => {
    views.push({ buffer: 0, byteOffset: offset, byteLength: bytes.byteLength });
    parts.push(bytes);
    offset += bytes.byteLength;
    accessors.push({ bufferView: views.length - 1, ...accessor });
    return accessors.length - 1;
  };
  const idx = add(new Uint8Array(new Uint32Array(indices).buffer), { componentType: 5125, count: indices.length, type: 'SCALAR' });
  const gl: object[] = [];
  for (const [name, positions] of Object.entries(meshes)) {
    const pos = add(new Uint8Array(new Float32Array(positions).buffer), { componentType: 5126, count: positions.length / 3, type: 'VEC3' });
    gl.push({ name, primitives: [{ attributes: { POSITION: pos }, indices: idx, mode: 4 }] });
  }
  let json = JSON.stringify({ asset: { version: '2.0' }, accessors, bufferViews: views, meshes: gl, buffers: [{ byteLength: offset }] });
  while (json.length % 4) json += ' ';
  const jsonBytes = new TextEncoder().encode(json);
  const total = 12 + 8 + jsonBytes.byteLength + 8 + offset;
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, total, true);
  view.setUint32(12, jsonBytes.byteLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  out.set(jsonBytes, 20);
  const bin = 20 + jsonBytes.byteLength;
  view.setUint32(bin, offset, true);
  view.setUint32(bin + 4, 0x004e4942, true);
  let at = bin + 8;
  for (const p of parts) {
    out.set(p, at);
    at += p.byteLength;
  }
  return out.buffer;
}

const PERSON: PersonBody = {
  key: 'det_001',
  class_name: 'player',
  mesh: 'det_001',
  box: [10, 10, 40, 110],
  clicks: ['right_ankle', 'left_knee'],
  prompt_note: null,
  masked: true,
  placement: {
    mode: 'contact',
    scale: 1.2,
    contact_scale: 1.2,
    stature_m: 1.83,
    model_stature_m: 1.71,
    support_pitch_m: [50, 30],
    ground_pitch_m: [50.2, 30.1],
    ground_method: 'feet',
    ground_offset_m: 0.22,
    lowest_m: 0,
    lean_deg: 8,
  },
  reprojection: { count: 18, median_px: 2.4, median_fraction: 0.024, unclicked_count: 16, unclicked_median_px: 2.9, errors: [] },
  silhouette_iou: 0.71,
  keypoints_world: [],
  keypoints_image: [],
  notes: ['A note about this body.'],
};

const RECORD = {
  incident_id: 'inc_x',
  created_at: '2026-12-04T10:00:00Z',
  people: 'all',
  landmarks_created_at: null,
  ground_positions_created_at: null,
  result: {
    approach: 'appearance',
    created_at: '2026-12-04T10:00:00Z',
    width: 1280,
    height: 720,
    model: { name: 'sam-3d-body-dinov3', weights: 'w', licence: 'SAM License', body_model: 'MHR', device: 'xpu', vertices: 3, faces: 1, uses_mask: true, max_clicks: 6 },
    prompts: { mode: 'worst', max_clicks: 6, min_confidence: 0.5, stop_fraction: 0.03, landmark_model: 'rtmpose-l-halpe26' },
    placement: 'contact',
    people: [PERSON],
    skipped: [{ key: 'det_009', reason: 'shorter than 20 px in the frame' }],
    landmarks: [],
    elapsed_s: 4.2,
  },
} as BodyRecord;

afterEach(() => vi.unstubAllGlobals());

describe('glb', () => {
  it('reads each mesh and the shared triangles', () => {
    const meshes = parseGlb(glb({ det_000: [0, 0, 0, 1, 0, 0, 0, 1, 0], det_001: [5, 0, 5, 6, 0, 5, 5, 1, 5] }, [0, 1, 2]));
    expect([...meshes.keys()]).toEqual(['det_000', 'det_001']);
    expect([...meshes.get('det_001')!.positions]).toEqual([5, 0, 5, 6, 0, 5, 5, 1, 5]);
    expect([...meshes.get('det_000')!.indices]).toEqual([0, 1, 2]);
    expect(meshes.get('det_000')!.normals).toBeNull();
  });

  it('refuses other files', () => {
    expect(() => parseGlb(new ArrayBuffer(32))).toThrow(/glTF/);
  });
});

describe('scene bodies', () => {
  it('pairs each body with its mesh and feet', () => {
    const meshes = parseGlb(glb({ det_001: [0, 0, 0, 1, 0, 0, 0, 1, 0] }, [0, 1, 2]));
    const bodies = sceneBodies(RECORD, meshes)!;
    expect(bodies.get('det_001')!.support).toEqual([50, 30]);
    expect(sceneBodies(RECORD, null)).toBeNull();
  });
});

describe('BodyPanel', () => {
  it('summarises the reconstruction and explains the selected body', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        new Response(JSON.stringify([{ name: 'sam-3d-body-dinov3', weights: 'facebook/sam-3d-body-dinov3', licence: 'SAM License', approach: 'appearance', default: true, installed: false, available: true, reason: null }])),
      ),
    );
    const reconstruct = vi.fn(async () => undefined);
    const state: BodiesState = {
      status: { state: 'current', approach: 'appearance', record: RECORD, reason: null },
      meshes: null,
      busy: false,
      error: null,
      reconstruct,
      reload: async () => undefined,
    };
    render(
      <BodyPanel state={state} selectedKey="det_001" showBodies onShowBodies={() => undefined} showOverlay={false} onShowOverlay={() => undefined} />,
    );
    await waitFor(() => expect(screen.getByText(/downloaded on the first run/)).toBeInTheDocument());
    expect(screen.getByText(/1 body by sam-3d-body-dinov3 on xpu/)).toBeInTheDocument();
    expect(screen.getByText(/Skipped: det_009/)).toBeInTheDocument();
    expect(screen.getByText('1.83 m (model’s own 1.71 m)')).toBeInTheDocument();
    expect(screen.getByText('IoU 0.71')).toBeInTheDocument();
    expect(screen.getByText('A note about this body.')).toBeInTheDocument();
    screen.getByRole('button', { name: 'Reconstruct again' }).click();
    expect(reconstruct).toHaveBeenCalledWith(expect.objectContaining({ prompts: 'worst', placement: 'contact', people: 'all', mask: true }));
  });
});
