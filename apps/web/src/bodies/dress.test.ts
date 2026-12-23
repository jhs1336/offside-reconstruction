/// <reference types="node" />
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { canDress, dress, parseLook, type BodyLook } from './dress';
import type { BodyGeometry } from './glb';
import { kitOf } from './kit-material';

/** An octahedron, 1 m to each corner: its corners' normals point straight out. */
const CORNERS = [1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1];
const FACES = [0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5];
const NEIGHBOURS = [2, 3, 1, 0, 2, 3];
const geometryOf = (positions: number[]): BodyGeometry => ({
  positions: Float32Array.from(positions), normals: Float32Array.from(positions), indices: Uint32Array.from(FACES), confidence: null,
});
const lookOf = (move: readonly [number, number, number]): BodyLook => ({
  vertices: 6, rest: Float32Array.from(CORNERS), move: Float32Array.from(NEIGHBOURS.flatMap(() => move)), neighbour: Uint16Array.from(NEIGHBOURS),
});

describe('a dressed body', () => {
  it('is leaner, and leaves the reconstructed one as it was', () => {
    const geometry = geometryOf(CORNERS);
    const { positions } = dress(geometry, lookOf([0, 0, -0.02]));
    CORNERS.forEach((v, i) => expect(positions[i]).toBeCloseTo(v * 0.98, 6));
    expect([...geometry.positions]).toEqual(CORNERS);
    expect([...geometry.normals!]).toEqual(CORNERS);
  });

  it('moves with the body: turned, it is dressed the same way', () => {
    const look = lookOf([0.01, 0.02, -0.03]);
    // x <- z, y <- x, z <- y: a turn about the diagonal.
    const cycle = (p: ArrayLike<number>) => Array.from({ length: p.length }, (_, i) => p[i - (i % 3) + (((i % 3) + 2) % 3)]);
    const straight = dress(geometryOf(CORNERS), look).positions;
    const turned = dress(geometryOf(cycle(CORNERS)), look).positions;
    cycle(straight).forEach((v, i) => expect(turned[i]).toBeCloseTo(v, 6));
  });

  it('is only made from the body model’s own meshes', () => {
    const look = lookOf([0, 0, 0]);
    expect(canDress(geometryOf(CORNERS), look)).toBe(true);
    expect(canDress({ ...geometryOf(CORNERS), normals: null }, look)).toBe(false);
    expect(canDress(geometryOf(CORNERS.slice(3)), look)).toBe(false);
  });
});

describe('the look file', () => {
  const file = readFileSync('public/body-look.bin');
  const look = parseLook(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength) as ArrayBuffer);

  it('is a standing body, and hardly moves its head, hands and feet', () => {
    expect(look.vertices).toBe(18439);
    let furthest = 0;
    for (let i = 0; i < look.rest.length; i += 3) {
      const [x, y] = [Math.abs(look.rest[i]), look.rest[i + 1]];
      const moved = Math.hypot(look.move[i], look.move[i + 1], look.move[i + 2]);
      furthest = Math.max(furthest, moved);
      if (y > 1.6 || y < 0.12 || x > 0.56) expect(moved).toBeLessThan(0.003);
    }
    expect(furthest).toBeGreaterThan(0.01);
    expect(furthest).toBeLessThan(0.04);
  });

  it('is refused when cut short', () => {
    expect(() => parseLook(new ArrayBuffer(15))).toThrow();
  });
});

it('a kit keeps the shirt’s colour, with darker shorts', () => {
  const kit = kitOf('#f1f2f4');
  expect(kit.shirt).toBe('#f1f2f4');
  expect(kit.shorts).toMatch(/^#[0-9a-f]{6}$/);
  expect(Number.parseInt(kit.shorts.slice(1, 3), 16)).toBeLessThan(0xc0);
});
