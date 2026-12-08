import { describe, expect, it } from 'vitest';
import { fireEvent, render } from '@testing-library/react';
import type { Landmark, Marking, PitchDimensions, PitchLine } from './calibration-api';
import {
  DIAGRAM,
  applyHomography,
  groupLines,
  hasUnsavedChanges,
  nextLine,
  removeLine,
  sameLines,
  upsertLine,
  groupLandmarks,
  imageToPitch,
  residualTone,
  undistortPoint,
  landmarkAfterPlacing,
  nextLandmark,
  pathData,
  pitchToDiagram,
  removePoint,
  samePoints,
  upsertPoint,
} from './calibration';
import { PitchDiagram } from './PitchDiagram';

const DIMS = { length: 105, width: 68 } as PitchDimensions;

const lm = (
  id: string,
  group: string,
  x = 0,
  z = 0,
  lines: string[] = [],
  approximate = false,
): Landmark => ({
  id,
  name: id,
  group,
  x,
  z,
  lines,
  approximate,
});

const BOX = [
  lm('a', 'Left penalty area'),
  lm('b', 'Left penalty area'),
  lm('c', 'Left penalty area'),
  lm('d', 'Centre circle'),
];

describe('pitchToDiagram', () => {
  it('maps the pitch corners onto the painted outline of pitch.png', () => {
    expect(pitchToDiagram(0, 0, DIMS)).toEqual([DIAGRAM.left, DIAGRAM.top]);
    expect(pitchToDiagram(105, 68, DIMS)).toEqual([DIAGRAM.right, DIAGRAM.bottom]);
  });

  it('puts the penalty area corner where the asset draws it', () => {
    // Measured from the asset: penalty area line at x ≈ 228.5, top at
    // y ≈ 176.5. The drawing is to scale within about a pixel.
    const [x, y] = pitchToDiagram(16.5, 34 - 20.16, DIMS);
    expect(Math.abs(x - 228.5)).toBeLessThan(1);
    expect(Math.abs(y - 176.5)).toBeLessThan(1);
  });
});

describe('applyHomography', () => {
  it('applies a row-major matrix to a point', () => {
    const h = [
      [2, 0, 10],
      [0, 3, 5],
      [0, 0, 1],
    ];
    expect(applyHomography(h, 1, 2)).toEqual([12, 11]);
  });

  it('divides by the projective depth', () => {
    const h = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0.5, 1],
    ];
    expect(applyHomography(h, 4, 2)).toEqual([2, 1]);
  });

  it('returns null at or beyond the horizon', () => {
    const h = [
      [1, 0, 0],
      [0, 1, 0],
      [0, -1, 1],
    ];
    expect(applyHomography(h, 0, 1)).toBeNull();
    expect(applyHomography(h, 0, 2)).toBeNull();
  });
});

describe('point editing', () => {
  const p = (landmark_id: string, u = 1, v = 2) => ({ landmark_id, u, v });

  it('adds a new landmark and moves an existing one in place', () => {
    const one = upsertPoint([], p('a'));
    expect(one).toEqual([p('a')]);
    const two = upsertPoint(one, p('b'));
    expect(upsertPoint(two, p('a', 9, 9))).toEqual([p('a', 9, 9), p('b')]);
  });

  it('removes a point by landmark', () => {
    expect(removePoint([p('a'), p('b')], 'a')).toEqual([p('b')]);
  });

  it('compares point lists by value and order', () => {
    expect(samePoints([p('a')], [p('a')])).toBe(true);
    expect(samePoints([p('a')], [p('a', 1, 3)])).toBe(false);
    expect(samePoints([p('a'), p('b')], [p('b'), p('a')])).toBe(false);
  });
});

describe('nextLandmark', () => {
  it('moves to the next unplaced landmark in the same group, wrapping round', () => {
    expect(nextLandmark(BOX, new Set(['a']), 'a')).toBe('b');
    expect(nextLandmark(BOX, new Set(['a', 'c']), 'c')).toBe('b');
  });

  it('returns null when the group is complete', () => {
    expect(nextLandmark(BOX, new Set(['a', 'b', 'c']), 'c')).toBeNull();
    expect(nextLandmark(BOX, new Set(['d']), 'd')).toBeNull();
  });
});

describe('landmarkAfterPlacing', () => {
  const p = (landmark_id: string, u = 1, v = 2) => ({ landmark_id, u, v });

  it('moves on to the next unplaced landmark after placing a new point', () => {
    expect(landmarkAfterPlacing(BOX, [], [p('a')], 'a')).toBe('b');
  });

  it('keeps an already placed landmark selected when its point is moved', () => {
    const before = [p('a'), p('b')];
    const after = upsertPoint(before, p('a', 9, 9));
    expect(landmarkAfterPlacing(BOX, before, after, 'a')).toBe('a');
  });

  it('stays on the landmark when its group is complete', () => {
    expect(landmarkAfterPlacing(BOX, [], [p('d')], 'd')).toBe('d');
  });
});

describe('groupLandmarks', () => {
  it('keeps template order within and across groups', () => {
    expect(groupLandmarks(BOX).map(([g, items]) => [g, items.map((l) => l.id)])).toEqual([
      ['Left penalty area', ['a', 'b', 'c']],
      ['Centre circle', ['d']],
    ]);
  });
});

describe('pathData', () => {
  it('builds an SVG polyline', () => {
    expect(pathData([[0, 0], [1.5, 2]])).toBe('M0.00 0.00 L1.50 2.00');
  });
});

describe('PitchDiagram', () => {
  const markings: Marking[] = [
    { id: 'goal_line_left', name: 'Left goal line', points: [[0, 0], [0, 68]] },
    { id: 'halfway_line', name: 'Halfway line', points: [[52.5, 0], [52.5, 68]] },
  ];
  const landmarks = [
    lm('corner_top_left', 'Corners', 0, 0, ['goal_line_left']),
    lm('halfway_top', 'Corners', 52.5, 0, ['halfway_line']),
    lm('centre_circle_left', 'Edges', 43.35, 34, [], true),
  ];

  const renderDiagram = (activeId: string | null, onSelect = (_id: string) => {}) =>
    render(
      <PitchDiagram
        dimensions={DIMS}
        landmarks={landmarks}
        markings={markings}
        activeId={activeId}
        placed={new Map([['halfway_top', 1]])}
        rejected={new Set()}
        onSelect={onSelect}
      />,
    );

  it('highlights only the lines through the active landmark', () => {
    const { container } = renderDiagram('corner_top_left');
    const lines = [...container.querySelectorAll('[data-marking]')].map((el) =>
      el.getAttribute('data-marking'),
    );
    expect(lines).toEqual(['goal_line_left']);
  });

  it('marks placed landmarks with their number and selects on click', () => {
    const picked: string[] = [];
    const { container } = renderDiagram(null, (id) => picked.push(id));
    const halfway = container.querySelector('[data-landmark="halfway_top"]')!;
    expect(halfway).toHaveClass('pitch-diagram__landmark--placed');
    expect(halfway.textContent).toContain('1');
    fireEvent.click(container.querySelector('[data-landmark="corner_top_left"]')!);
    expect(picked).toEqual(['corner_top_left']);
  });

  it('marks approximate landmarks so they look different', () => {
    const { container } = renderDiagram(null);
    expect(container.querySelector('[data-landmark="centre_circle_left"]')).toHaveClass(
      'pitch-diagram__landmark--approximate',
    );
    expect(container.querySelector('[data-landmark="corner_top_left"]')).not.toHaveClass(
      'pitch-diagram__landmark--approximate',
    );
  });
});

describe('imageToPitch', () => {
  // Pitch (x, z) to image (10x + 100, 10z + 50).
  const H = [
    [10, 0, 100],
    [0, 10, 50],
    [0, 0, 1],
  ];
  const INV = [
    [0.1, 0, -10],
    [0, 0.1, -5],
    [0, 0, 1],
  ];

  it('inverts the homography without a lens', () => {
    const [x, z] = imageToPitch(H, INV, 0, 1280, 720, 210, 390)!;
    expect(x).toBeCloseTo(11);
    expect(z).toBeCloseTo(34);
  });

  it('removes the lens first, leaving the centre where it is', () => {
    expect(undistortPoint(640, 360, 0.1, 1280, 720)).toEqual([640, 360]);
    const [u] = undistortPoint(1280, 360, 0.1, 1280, 720);
    const s = Math.hypot(640, 360);
    const r = 640 / s;
    expect(u).toBeCloseTo(640 + (s * r) / (1 + 0.1 * r * r));
  });

  it('returns null above the horizon', () => {
    // Depth 1 - 0.02 z: the horizon is the pitch row z = 50.
    const tilted = [
      [1, 0, 0],
      [0, 1, 0],
      [0, -0.02, 1],
    ];
    const inverse = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0.02, 1],
    ];
    expect(imageToPitch(tilted, inverse, 0, 1280, 720, 10, 20)).not.toBeNull();
    expect(imageToPitch(tilted, inverse, 0, 1280, 720, 10, -60)).toBeNull();
  });
});

describe('residualTone', () => {
  it('grades residuals by their length at 960 px wide', () => {
    expect(residualTone(3, 1920)).toBe('ok');
    expect(residualTone(8, 1920)).toBe('warn');
    expect(residualTone(6, 960)).toBe('bad');
  });
});

describe('drawn lines', () => {
  const line = (id: string, group = 'Touchlines'): PitchLine => ({
    id,
    name: id,
    group,
    a: [0, 0],
    b: [1, 0],
    marking_id: id,
  });
  const LINES = [line('top'), line('bottom'), line('front', 'Left penalty area')];
  const drawn = (id: string, u1 = 0) => ({ line_id: id, u1, v1: 0, u2: 100, v2: 0 });

  it('adds, replaces and removes a line by its id', () => {
    const one = upsertLine([], drawn('top'));
    expect(upsertLine(one, drawn('top', 5))).toEqual([drawn('top', 5)]);
    expect(upsertLine(one, drawn('front'))).toEqual([drawn('top'), drawn('front')]);
    expect(removeLine([drawn('top'), drawn('front')], 'top')).toEqual([drawn('front')]);
    expect(sameLines([drawn('top')], [drawn('top')])).toBe(true);
    expect(sameLines([drawn('top')], [drawn('top', 1)])).toBe(false);
  });

  it('moves on to the next line not drawn, wrapping round', () => {
    expect(nextLine(LINES, new Set(['top']), 'top')).toBe('bottom');
    expect(nextLine(LINES, new Set(['front', 'top']), 'front')).toBe('bottom');
    expect(nextLine(LINES, new Set(['top', 'bottom', 'front']), 'front')).toBeNull();
    expect(groupLines(LINES).map(([g, items]) => [g, items.length])).toEqual([
      ['Touchlines', 2],
      ['Left penalty area', 1],
    ]);
  });

  it('counts drawn lines as unsaved changes in a manual calibration', () => {
    const saved = { mode: 'manual' as const, points: [], lines: [drawn('top')] };
    expect(hasUnsavedChanges('manual', [], saved, false, [drawn('top')])).toBe(false);
    expect(hasUnsavedChanges('manual', [], saved, false, [drawn('top', 3)])).toBe(true);
    expect(hasUnsavedChanges('manual', [], null, false, [drawn('top')])).toBe(true);
  });
});
