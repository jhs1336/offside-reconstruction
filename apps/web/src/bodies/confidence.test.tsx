import { describe, expect, it } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import type { LandmarkConfidence, PersonSummary } from './bodies-api';
import { confidenceColour, facingWords, levelOf, srgbToLinear, vertexColours } from './confidence';
import { SummaryDetails } from './SummaryPanel';

const part = (name: string, confidence: number, extra: Partial<LandmarkConfidence> = {}): LandmarkConfidence => ({
  name,
  confidence,
  level: levelOf(confidence),
  visibility: 'visible',
  occluder: null,
  detector: 0.9,
  error_fraction: 0.02,
  evidence: null,
  spread_m: null,
  reason: confidence >= 0.6 ? null : '2D model unsure (0.20)',
  ...extra,
});

/** The case asked for: the left ankle confidently seen, the right foot behind another player. */
const SUMMARY: PersonSummary = {
  method: { approach: 'hybrid', label: 'C: hybrid (SAM 3D Body fitted to the geometry)', body_model: 'sam-3d-body-dinov3', landmark_model: 'rtmpose-l-halpe26', details: ['clicks worst', 'mask given'] },
  ground: { support_pitch_m: [50.12, 30.5], ground_pitch_m: [50, 30.4], method: 'feet', offset_m: 0.16, lowest_m: 0, sigma_m: 0.08 },
  scale: { stature_m: 1.82, stature_sigma_m: 0.03, model_stature_m: 1.75, scale: 1.04 },
  orientation: { facing_deg: 92, trunk_lean_deg: 7, lean_deg: 9, confidence: 0.85 },
  landmarks: [
    part('left_ankle', 0.91),
    part('right_ankle', 0.17, { visibility: 'occluded', occluder: 'det_004', reason: 'hidden behind det_004', detector: 0.76 }),
    part('right_heel', 0.12, { visibility: 'occluded', occluder: 'det_004', reason: 'hidden behind det_004' }),
    part('left_wrist', 0.45, { visibility: 'self_occluded', occluder: 'torso', reason: 'behind the own torso' }),
  ],
  offside_confidence: 0.72,
  quality: { score: 0.78, grade: 'good', components: { landmarks: 0.55, fit: 0.95, silhouette: 0.8 }, weakest: 'landmarks' },
};

describe('confidence colours', () => {
  it('maps the levels at the thresholds, and blends across them', () => {
    expect(levelOf(0.9)).toBe('high');
    expect(levelOf(0.4)).toBe('medium');
    expect(levelOf(0.1)).toBe('low');
    const grey = confidenceColour(0.95);
    const amber = confidenceColour(0.4);
    const red = confidenceColour(0.05);
    expect(grey[0]).toBeCloseTo(srgbToLinear(0xcb / 255), 5);
    expect(amber[0]).toBeCloseTo(srgbToLinear(0xfb / 255), 5);
    expect(red[0]).toBeCloseTo(srgbToLinear(0xdc / 255), 5);
    // At a threshold: halfway between its two colours.
    expect(confidenceColour(0.6)[2]).toBeCloseTo((grey[2] + amber[2]) / 2, 5);
    expect(confidenceColour(Number.NaN)).not.toEqual(grey);
  });

  it('colours every vertex', () => {
    const colours = vertexColours(new Float32Array([1, 0.4, 0]));
    expect(colours).toHaveLength(9);
    expect(colours[0]).toBeCloseTo(srgbToLinear(0xcb / 255), 5);
    expect(colours[6]).toBeCloseTo(srgbToLinear(0xdc / 255), 5);
  });

  it('names the facing on the pitch', () => {
    expect(facingWords(92)).toBe('92°, towards the near touchline (+z)');
    expect(facingWords(359)).toBe('359°, towards the right goal (+x)');
    expect(facingWords(null)).toBe('unknown');
  });
});

describe('SummaryDetails', () => {
  it('lists the least sure parts first, with why, and folds away the sure ones', () => {
    render(<SummaryDetails summary={SUMMARY} />);
    expect(screen.getByText('Quality 0.78 (good)')).toBeInTheDocument();
    expect(screen.getByText('Body parts (weakest)')).toBeInTheDocument();
    const items = screen.getAllByRole('listitem').filter((li) => li.dataset.level);
    expect(items.map((li) => li.dataset.level)).toEqual(['low', 'low', 'medium']);
    expect(items[0]).toHaveTextContent('right heel');
    expect(items[1]).toHaveTextContent('right ankle');
    expect(items[1]).toHaveTextContent('hidden behind det_004');
    expect(items[2]).toHaveTextContent('behind the own torso');
    expect(screen.queryByText('left ankle')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Show the 1 high-confidence parts' }));
    expect(screen.getByText('left ankle')).toBeInTheDocument();
    expect(screen.getByText(/1\.82 m tall ± 0\.03; ×1\.04/)).toBeInTheDocument();
    expect(screen.getByText(/facing 92°, towards the near touchline/)).toBeInTheDocument();
  });

  it('asks for a new reconstruction when the record has no summaries', () => {
    render(<SummaryDetails summary={undefined} />);
    expect(screen.getByText(/reconstruct again to see it/)).toBeInTheDocument();
  });
});

