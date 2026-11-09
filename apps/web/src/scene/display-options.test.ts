import { describe, expect, it } from 'vitest';
import {
  formatCoordinates,
  groupVisibility,
  setGroupVisible,
  swapTeamColors,
  togglePlayer,
} from './display-options';

const IDS = ['home-01', 'home-02', 'home-03'];

describe('groupVisibility', () => {
  it('is "all" when no player in the group is hidden', () => {
    expect(groupVisibility(IDS, new Set(['away-01']))).toBe('all');
  });

  it('is "none" when every player in the group is hidden', () => {
    expect(groupVisibility(IDS, new Set(IDS))).toBe('none');
  });

  it('is "some" when only part of the group is hidden', () => {
    expect(groupVisibility(IDS, new Set(['home-02']))).toBe('some');
  });

  it('is "none" for an empty group', () => {
    expect(groupVisibility([], new Set())).toBe('none');
  });
});

describe('setGroupVisible', () => {
  it('hides only the given players and keeps other hidden players hidden', () => {
    const next = setGroupVisible(IDS, new Set(['away-05']), false);
    expect([...next].sort()).toEqual(['away-05', ...IDS].sort());
  });

  it('shows the given players without un-hiding players outside the group', () => {
    const next = setGroupVisible(IDS, new Set([...IDS, 'away-05']), true);
    expect([...next]).toEqual(['away-05']);
  });

  it('does not mutate the input set', () => {
    const hidden = new Set<string>();
    setGroupVisible(IDS, hidden, false);
    expect(hidden.size).toBe(0);
  });
});

describe('togglePlayer', () => {
  it('hides a visible player and shows a hidden one', () => {
    const hidden = togglePlayer('home-01', new Set());
    expect(hidden.has('home-01')).toBe(true);
    expect(togglePlayer('home-01', hidden).has('home-01')).toBe(false);
  });
});

describe('swapTeamColors', () => {
  it('exchanges the home and away colours', () => {
    expect(swapTeamColors({ home: '#111111', away: '#222222' })).toEqual({
      home: '#222222',
      away: '#111111',
    });
  });
});

describe('formatCoordinates', () => {
  it('prints metres to the centimetre', () => {
    expect(formatCoordinates([18, 0, 14.006])).toBe('x 18.00 · y 0.00 · z 14.01 m');
  });

  it('never prints a negative zero', () => {
    expect(formatCoordinates([-0.001, -0, 0])).toBe('x 0.00 · y 0.00 · z 0.00 m');
  });
});
