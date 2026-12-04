import { render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { countByStatus, sideColour, type AssociationStatus, type PersonLandmarks } from './pose-api';
import { PoseOverlay } from './PoseOverlay';

const LANDMARKS = ['nose', 'neck', 'left_shoulder', 'right_shoulder', 'left_heel'];

function person(id: string, status: AssociationStatus, confidences: number[]): PersonLandmarks {
  return {
    id,
    points: confidences.map((c, i) => (c < 0 ? null : ([100 + i, 50 + 10 * i, c] as const))),
    seen: confidences.filter((c) => c >= 0.6).length,
    association: { status, on_person: 1, on_others: 0, overlap: 0, span: 0.9, reference: 'mask' },
  };
}

describe('body landmarks', () => {
  it('counts people by how their landmarks were checked', () => {
    const counts = countByStatus([person('a', 'clear', []), person('b', 'clear', []), person('c', 'doubtful', [])]);
    expect(counts).toEqual({ clear: 2, crowded: 0, sparse: 0, doubtful: 1 });
  });

  it('colours the left side orange and the right side blue', () => {
    expect(sideColour('left_knee')).not.toBe(sideColour('right_knee'));
    expect(sideColour('neck')).toBe('#ffffff');
  });

  it('draws seen landmarks, hides unsure and missing ones unless asked', () => {
    const people = [person('det_000', 'clear', [0.9, 0.9, 0.9, 0.3, -1]), person('det_001', 'doubtful', [0.9, 0.9, 0.9, 0.9, 0.9])];
    const { rerender } = render(
      <PoseOverlay width={1280} height={720} landmarks={LANDMARKS} people={people} threshold={0.6} />,
    );
    const drawn = screen.getAllByTestId('pose-person');
    expect(drawn).toHaveLength(2);
    expect(within(drawn[0]).getAllByTestId('pose-landmark')).toHaveLength(3);
    expect(within(drawn[0]).queryAllByTestId('pose-landmark-unseen')).toHaveLength(0);
    expect(drawn[1]).toHaveAttribute('data-status', 'doubtful');
    expect(within(drawn[1]).getAllByTestId('pose-landmark')[0]).toHaveAttribute('fill', '#ff5c5c');
    rerender(<PoseOverlay width={1280} height={720} landmarks={LANDMARKS} people={people} threshold={0.6} showUnseen />);
    // The unsure shoulder is drawn hollow; the missing heel is never drawn.
    expect(within(screen.getAllByTestId('pose-person')[0]).getAllByTestId('pose-landmark-unseen')).toHaveLength(1);
  });
});
