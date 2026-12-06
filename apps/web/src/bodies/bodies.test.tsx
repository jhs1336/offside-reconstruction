import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import { geometryKey, parseGlb } from './glb';
import { BodyOverlay, BodyPanel } from './BodyPanel';
import { sequenceSummary } from './HybridPanel';
import { sceneBodies } from './scene-bodies';
import type { BodyRecord, FrameHybrid, PersonBody, PersonHybrid, PersonSkeleton } from './bodies-api';
import type { BodiesState } from './use-bodies';

/** A glTF binary as the backend writes it: shared indices, one mesh per person. */
function glb(meshes: Record<string, number[]>, indices: number[], confidence: Record<string, number[]> = {}): ArrayBuffer {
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
    const attributes: Record<string, number> = { POSITION: pos };
    if (confidence[name]) {
      attributes._CONFIDENCE = add(new Uint8Array(new Float32Array(confidence[name]).buffer), { componentType: 5126, count: confidence[name].length, type: 'SCALAR' });
    }
    gl.push({ name, primitives: [{ attributes, indices: idx, mode: 4 }] });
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
    expect(meshes.get('det_000')!.confidence).toBeNull();
  });

  it('reads the vertices’ confidence when written', () => {
    const meshes = parseGlb(glb({ det_000: [0, 0, 0, 1, 0, 0, 0, 1, 0] }, [0, 1, 2], { det_000: [1, 0.5, Number.NaN] }));
    const c = meshes.get('det_000')!.confidence!;
    expect([c[0], c[1]]).toEqual([1, 0.5]);
    expect(Number.isNaN(c[2])).toBe(true);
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
    expect(bodies.get('det_001')!.quality).toBeNull(); // a record made before the summaries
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

const SKELETON: PersonSkeleton = {
  key: 'det_002',
  class_name: 'player',
  mesh: 'det_002',
  box: [10, 10, 40, 110],
  frames: [36, 37, 38, 39, 40],
  incident: 2,
  placement: {
    stature_m: 1.79,
    stature_sigma_m: 0.03,
    support_pitch_m: [40, 20],
    ground_pitch_m: [40.1, 20.2],
    ground_method: 'feet',
    ground_offset_m: 0.22,
    lowest_m: 0,
    lean_deg: 6,
    depth_sigma_m: 0.08,
    sigma_m: 0.1,
  },
  bone_lengths_m: { thigh: 0.44 },
  energies: { reprojection: 20.5, bone: 4, ground: 1, pose: 9, temporal: 3 },
  energy: 37.5,
  label_swap: '2D legs swapped',
  swap_margins: { '2D left and right swapped': 8 },
  reprojection: { count: 20, median_px: 1.2, median_fraction: 0.012, unclicked_count: 20, unclicked_median_px: 1.2, errors: [] },
  joints: [
    { name: 'left_wrist', world_m: [40, 1, 20], image: [20, 50], evidence: 'seen', sigma_m: 0.1, depth_sigma_m: 0.1, pose_sigma_m: 0.05, ambiguity_m: 0.3, error_px: 1 },
    { name: 'head_top', world_m: [40, 1.8, 20], image: [20, 12], evidence: 'prior', sigma_m: 0.2, depth_sigma_m: 0.2, pose_sigma_m: 0.1, ambiguity_m: 0, error_px: null },
    { name: 'left_knee', world_m: [40, 0.5, 20], image: [20, 80], evidence: 'seen', sigma_m: 0.05, depth_sigma_m: 0.05, pose_sigma_m: 0.03, ambiguity_m: 0, error_px: 1 },
  ],
  keypoints_world: [],
  keypoints_image: [],
  window_keypoints: [],
  alternatives: [{ label: 'left wrist flipped in depth', energy_delta: 2.5, moved_joint: 'left_wrist', moved_m: 0.3, keypoints_world: [] }],
  elapsed_s: 1.5,
  notes: ['Fitted with the legs swapped.'],
};

const SKELETONS = {
  incident_id: 'inc_x',
  created_at: '2026-12-04T10:00:00Z',
  people: 'all',
  landmarks_created_at: null,
  ground_positions_created_at: null,
  result: {
    approach: 'geometric',
    created_at: '2026-12-04T10:00:00Z',
    width: 1280,
    height: 720,
    settings: { weights: { reprojection: 1, bone: 1, ground: 1, pose: 1, temporal: 1 }, window: 3, min_confidence: 0.3, pixel_sigma: 0.02, hypotheses: true, plausible_delta: 6, values: {} },
    landmark_model: 'rtmpose-l-halpe26',
    window: { used: true, reason: null, landmark_model: 'ViTPose-B (SynthPose)', window: 3 },
    people: [SKELETON],
    skipped: [],
    landmarks: [],
    elapsed_s: 9.5,
  },
} as BodyRecord;

describe('approach B', () => {
  it('pairs each skeleton with its mannequin', () => {
    const meshes = parseGlb(glb({ det_002: [0, 0, 0, 1, 0, 0, 0, 1, 0] }, [0, 1, 2]));
    expect(sceneBodies(SKELETONS, meshes)!.get('det_002')!.support).toEqual([40, 20]);
  });

  it('summarises the fit, explains the selected skeleton and sends its options', () => {
    const reconstruct = vi.fn(async () => undefined);
    const onApproach = vi.fn();
    const state: BodiesState = {
      status: { state: 'current', approach: 'geometric', record: SKELETONS, reason: null },
      meshes: null,
      busy: false,
      error: null,
      reconstruct,
      reload: async () => undefined,
    };
    render(
      <BodyPanel
        state={state}
        selectedKey="det_002"
        showBodies
        onShowBodies={() => undefined}
        showOverlay={false}
        onShowOverlay={() => undefined}
        approach="geometric"
        onApproach={onApproach}
      />,
    );
    expect(screen.getByText(/1 skeleton fitted over up to 3 frames each side/)).toBeInTheDocument();
    expect(screen.getByText(/1 with another plausible solution; 1 fitted with 2D left\/right labels swapped/)).toBeInTheDocument();
    expect(screen.getByText(/Bone proportions from the template\./)).toBeInTheDocument();
    expect(screen.getByText('1.79 m ± 0.03 m')).toBeInTheDocument();
    expect(screen.getByText('left wrist, head top')).toBeInTheDocument();
    expect(screen.getByText(/left wrist flipped in depth: energy \+2.5/)).toBeInTheDocument();
    expect(screen.getByText('Fitted with the legs swapped.')).toBeInTheDocument();
    screen.getByRole('button', { name: 'Fit again' }).click();
    expect(reconstruct).toHaveBeenCalledWith(
      expect.objectContaining({ window: 3, hypotheses: true, proportions: 'measured', w_reprojection: 1, w_temporal: 1, people: 'all' }),
    );
  });
});

const HYBRID: PersonHybrid = {
  key: 'det_003',
  class_name: 'player',
  mesh: 'det_003',
  box: [10, 10, 40, 110],
  clicks: ['left_ankle'],
  prompt_note: null,
  masked: true,
  placement: {
    stature_m: 1.79,
    stature_sigma_m: 0.04,
    depth_sigma_m: 0.14,
    position_sigma_m: 0.13,
    model_stature_m: 1.7,
    support_pitch_m: [30, 10],
    ground_pitch_m: [30.1, 10.1],
    ground_method: 'feet',
    ground_offset_m: 0.12,
    lowest_m: -0.01,
    lean_deg: 7,
    trunk_lean_deg: 8,
  },
  start: {
    mode: 'contact',
    stature_m: 1.71,
    ground_offset_m: 0.4,
    lean_deg: 15,
    trunk_lean_deg: 16,
    lowest_m: 0,
    reprojection_median_px: 2.9,
    silhouette_iou: 0.79,
    energies: { reprojection: 30, ground: 20, stature: 2, upright: 9, pose: 0 },
    energy: 61,
  },
  correction: {
    moved_m: 0.3,
    along_ray_m: 0.29,
    scale: 1.047,
    rotation_deg: 13.6,
    facing_deg: 7.9,
    tilt_deg: 11.3,
    pose_median_m: 0.085,
    pose_max_m: 0.157,
    pose_max_landmark: 'left_heel',
    pose_rms_deg: 3.5,
    pose_max_deg: 11,
  },
  energies: { reprojection: 17, ground: 10, stature: 2.5, upright: 0.7, pose: 6.6 },
  energy: 36.8,
  reprojection: { count: 20, median_px: 1.5, median_fraction: 0.015, unclicked_count: 19, unclicked_median_px: 1.5, errors: [] },
  silhouette_iou: 0.78,
  keypoints_world: [],
  keypoints_image: [],
  notes: ['The fit turned the whole body.'],
};

const HYBRIDS = {
  incident_id: 'inc_x',
  created_at: '2026-12-05T10:00:00Z',
  people: 'all',
  landmarks_created_at: null,
  ground_positions_created_at: null,
  result: {
    approach: 'hybrid',
    created_at: '2026-12-05T10:00:00Z',
    width: 1280,
    height: 720,
    model: { name: 'sam-3d-body-dinov3', weights: 'w', licence: 'SAM License', body_model: 'MHR', device: 'xpu', vertices: 3, faces: 1, uses_mask: true, max_clicks: 2 },
    prompts: { mode: 'worst', max_clicks: 2, min_confidence: 0.5, stop_fraction: 0.03, landmark_model: 'rtmpose-l-halpe26' },
    settings: { weights: { reprojection: 1, ground: 1, stature: 1, upright: 1, pose: 1 }, min_confidence: 0.3, pixel_sigma: 0.02, values: {}, free_pose_parameters: 70 },
    people: [HYBRID],
    skipped: [],
    landmarks: [],
    elapsed_s: 30.2,
    fit_elapsed_s: 16.1,
    evaluations: 185,
  },
} as BodyRecord;

describe('approach C', () => {
  it('pairs each fitted body with its mesh', () => {
    const meshes = parseGlb(glb({ det_003: [0, 0, 0, 1, 0, 0, 0, 1, 0] }, [0, 1, 2]));
    expect(sceneBodies(HYBRIDS, meshes)!.get('det_003')!.support).toEqual([30, 10]);
  });

  it('shows the start beside the fit, what changed, and sends its options', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        new Response(JSON.stringify([{ name: 'sam-3d-body-dinov3', weights: 'facebook/sam-3d-body-dinov3', licence: 'SAM License', approach: 'appearance', default: true, installed: true, available: true, reason: null }])),
      ),
    );
    const reconstruct = vi.fn(async () => undefined);
    const state: BodiesState = {
      status: { state: 'current', approach: 'hybrid', record: HYBRIDS, reason: null },
      meshes: null,
      busy: false,
      error: null,
      reconstruct,
      reload: async () => undefined,
    };
    render(
      <BodyPanel
        state={state}
        selectedKey="det_003"
        showBodies
        onShowBodies={() => undefined}
        showOverlay={false}
        onShowOverlay={() => undefined}
        approach="hybrid"
        onApproach={() => undefined}
      />,
    );
    expect(screen.getByText(/1 body by sam-3d-body-dinov3, fitted in 16.1 s \(30.2 s in all\) to rtmpose-l-halpe26/)).toBeInTheDocument();
    expect(screen.getByText(/2.9 → 1.5 px off the 2D landmarks; feet 0.40 → 0.12 m from the ground position/)).toBeInTheDocument();
    expect(screen.getByText(/2D landmarks as given\./)).toBeInTheDocument();
    expect(screen.getByText('1.79 m ± 0.04 m')).toBeInTheDocument();
    expect(screen.getByText(/0.30 m \(\+0.29 m along the camera ray\); size ×1.047/)).toBeInTheDocument();
    expect(screen.getByText(/14° \(facing \+8°, lean 11°\)/)).toBeInTheDocument();
    expect(screen.getByText(/most left heel 0.16 m/)).toBeInTheDocument();
    expect(screen.getByText('The fit turned the whole body.')).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole('option', { name: 'sam-3d-body-dinov3' })).toBeInTheDocument());
    screen.getByRole('button', { name: 'Fit again' }).click();
    expect(reconstruct).toHaveBeenCalledWith(
      expect.objectContaining({ model: 'sam-3d-body-dinov3', prompts: 'worst', mask: true, offsets: 'measured', w_stature: 1, w_upright: 1, w_ground: 1, people: 'all', frames: 0 }),
    );
  });

  it('says what the fit over neighbouring frames did, or why there was none', () => {
    const over: FrameHybrid = {
      ...(HYBRIDS.result as FrameHybrid),
      sequence: { used: true, reason: null, frames: 4, landmark_model: 'rtmpose-l-halpe26', accel_sigma: 100, frames_read: 8, bodies: 7 },
      people: [
        {
          ...HYBRID,
          sequence: {
            frames: [34, 35, 36, 37, 38, 39, 40, 41, 42],
            stature_m: 1.78,
            per_frame_stature_m: 1.74,
            per_frame_stature_sd_m: 0.05,
            pose_accel_start: 21,
            pose_accel: 9,
            root_accel_start: 48,
            root_accel: 12,
          },
        },
      ],
    };
    expect(sequenceSummary(over)).toMatch(/Fitted over ±4 frames \(8 read, 7 more bodies, 2D by rtmpose-l-halpe26\)/);
    expect(sequenceSummary(over)).toMatch(/pose jitter 21 → 9 m\/s², body 48 → 12 m\/s²/);
    const alone: FrameHybrid = { ...over, sequence: { ...over.sequence!, used: false, reason: 'No player tracks.' } };
    expect(sequenceSummary(alone)).toBe(' Incident frame alone: No player tracks.');
    expect(sequenceSummary(HYBRIDS.result as FrameHybrid)).toBe('');
  });
});

describe('body part confidence', () => {
  const summary = {
    method: { approach: 'hybrid', label: 'C: hybrid', body_model: 'sam-3d-body-dinov3', landmark_model: 'rtmpose-l-halpe26', details: [] },
    ground: { support_pitch_m: [30, 10], ground_pitch_m: [30, 10.1], method: 'feet', offset_m: 0.1, lowest_m: 0, sigma_m: 0.05 },
    scale: { stature_m: 1.79, stature_sigma_m: 0.04, model_stature_m: 1.71, scale: 1.05 },
    orientation: { facing_deg: 10, trunk_lean_deg: 4, lean_deg: 5, confidence: 0.9 },
    landmarks: [
      { name: 'left_ankle', confidence: 0.92, level: 'high', visibility: 'visible', occluder: null, detector: 0.9, error_fraction: 0.01, evidence: null, spread_m: null, reason: null },
      { name: 'right_ankle', confidence: 0.15, level: 'low', visibility: 'occluded', occluder: 'det_004', detector: 0.76, error_fraction: 0.03, evidence: null, spread_m: null, reason: 'hidden behind det_004' },
    ],
    offside_confidence: 0.6,
    quality: { score: 0.81, grade: 'good', components: { landmarks: 0.54, fit: 0.97 }, weakest: 'landmarks' },
  } as const;
  const names = ['left_ankle', 'right_ankle'];
  const record = {
    ...HYBRIDS,
    result: {
      ...HYBRIDS.result,
      landmarks: names,
      people: [{ ...HYBRID, keypoints_image: [[20, 100], [30, 100]], summary }],
    },
  } as BodyRecord;

  it('carries the quality score into the scene', () => {
    const meshes = parseGlb(glb({ det_003: [0, 0, 0, 1, 0, 0, 0, 1, 0] }, [0, 1, 2]));
    expect(sceneBodies(record, meshes)!.get('det_003')!.quality).toBe(0.81);
  });

  it('shows the summary of the selected person and toggles the highlight', () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('[]')));
    const onHighlight = vi.fn();
    const state: BodiesState = {
      status: { state: 'current', approach: 'hybrid', record, reason: null },
      meshes: null,
      busy: false,
      error: null,
      reconstruct: async () => undefined,
      reload: async () => undefined,
    };
    const { rerender } = render(
      <BodyPanel state={state} selectedKey="det_003" showBodies onShowBodies={() => undefined} showOverlay onShowOverlay={() => undefined}
        approach="hybrid" highlight={false} onHighlight={onHighlight} />,
    );
    expect(screen.getByText('Quality 0.81 (good)')).toBeInTheDocument();
    expect(screen.getByText('hidden behind det_004')).toBeInTheDocument();
    screen.getByRole('checkbox', { name: 'Highlight uncertain body parts' }).click();
    expect(onHighlight).toHaveBeenCalledWith(true);
    expect(screen.queryByRole('list', { name: 'Confidence colours' })).toBeNull();
    rerender(
      <BodyPanel state={state} selectedKey="det_003" showBodies onShowBodies={() => undefined} showOverlay onShowOverlay={() => undefined}
        approach="hybrid" highlight onHighlight={onHighlight} />,
    );
    expect(screen.getByRole('list', { name: 'Confidence colours' })).toHaveTextContent('Low');
  });

  it('marks the projected parts by level on the frame', () => {
    const { container, rerender } = render(<BodyOverlay record={record} width={1280} height={720} selectedKey={null} highlight />);
    expect(container.querySelectorAll('[data-testid="part-high"]')).toHaveLength(1);
    const low = container.querySelectorAll('[data-testid="part-low"] circle');
    expect(low).toHaveLength(1);
    expect(low[0].getAttribute('fill')).toBe('none'); // a ring: not seen
    rerender(<BodyOverlay record={record} width={1280} height={720} selectedKey={null} />);
    expect(container.querySelectorAll('[data-testid^="part-"]')).toHaveLength(0);
  });
});

describe('body geometry keys', () => {
  it('gives each geometry its own key, the same each time', () => {
    const make = () => ({ positions: new Float32Array(3), normals: null, indices: new Uint32Array(3), confidence: null });
    const a = make();
    const b = make();
    // A new body (new arrays) gets a new three.js geometry, so its bounds are its own.
    expect(geometryKey(a)).not.toBe(geometryKey(b));
    expect(geometryKey(a)).toBe(geometryKey(a));
  });
});
