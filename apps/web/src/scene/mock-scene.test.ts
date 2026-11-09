import { describe, expect, it } from 'vitest';
import { buildMockPlayers, mockBallPosition } from './mock-scene';
import { DEFAULT_PITCH } from './pitch-dimensions';

const players = buildMockPlayers(DEFAULT_PITCH);

describe('buildMockPlayers', () => {
  it('creates 11 players per team', () => {
    expect(players.filter((p) => p.team === 'home')).toHaveLength(11);
    expect(players.filter((p) => p.team === 'away')).toHaveLength(11);
  });

  it('gives each team exactly one goalkeeper', () => {
    for (const team of ['home', 'away'] as const) {
      const keepers = players.filter((p) => p.team === team && p.role === 'GK');
      expect(keepers).toHaveLength(1);
    }
  });

  it('uses unique IDs and labels', () => {
    expect(new Set(players.map((p) => p.id)).size).toBe(players.length);
    expect(new Set(players.map((p) => p.label)).size).toBe(players.length);
  });

  it('places every player on the ground inside the pitch', () => {
    for (const { position: [x, y, z] } of players) {
      expect(y).toBe(0);
      expect(x).toBeGreaterThanOrEqual(0);
      expect(x).toBeLessThanOrEqual(DEFAULT_PITCH.length);
      expect(z).toBeGreaterThanOrEqual(0);
      expect(z).toBeLessThanOrEqual(DEFAULT_PITCH.width);
    }
  });

  it('keeps each team in its own half', () => {
    const half = DEFAULT_PITCH.length / 2;
    for (const p of players) {
      if (p.team === 'home') expect(p.position[0]).toBeLessThan(half);
      else expect(p.position[0]).toBeGreaterThan(half);
    }
  });
});

describe('mockBallPosition', () => {
  it('rests the ball on the centre spot', () => {
    expect(mockBallPosition(DEFAULT_PITCH)).toEqual([
      DEFAULT_PITCH.length / 2,
      0.11,
      DEFAULT_PITCH.width / 2,
    ]);
  });
});
