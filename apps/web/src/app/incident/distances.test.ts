import { describe, expect, it } from 'vitest';
import { attackerMargin } from '../../test/offside';
import { laidOut, othersOf, tagBox, type Box, type Label } from './distances';

const over = (a: Box, b: Box) => a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;

describe('whose distances are drawn', () => {
  const all = [['far', -14], ['beyond', 1.49], ['level', 0.09], ['main', -0.5], ['behind', -3.99]].map(([key, m]) => attackerMargin(key as string, m as number));
  const main = all[3];
  it('are those of everyone beyond the line or not far behind it, the nearest to it first', () => {
    expect(othersOf(all, main, null).map((a) => a.key)).toEqual(['level', 'beyond', 'behind']);
  });
  it('are that of whoever is pointed at too, however far away', () => {
    expect(othersOf(all, main, 'far').map((a) => a.key)).toEqual(['far', 'level', 'beyond', 'behind']);
    expect(othersOf(all, main, 'main')).toHaveLength(3);
  });
});

describe('where they are written', () => {
  const label = (key: string, x: number, y: number, isMain = false): Label => ({ key, text: '149 cm', main: isMain, pointed: false, x, y });
  it('is never over one another or over a player’s number', () => {
    const tags = [tagBox(300, 220)];
    const written = laidOut([label('main', 200, 200, true), label('a', 215, 205), label('b', 300, 192), label('c', 500, 200)], tags);
    const boxes = [...tags, ...written.values()];
    expect(written.size).toBe(4);
    boxes.forEach((a, i) => boxes.slice(i + 1).forEach((b) => expect(over(a, b)).toBe(false)));
    // With room, right under the middle of its line.
    expect(written.get('c')!.y).toBe(206);
    expect(written.get('c')!.x + written.get('c')!.width / 2).toBe(500);
  });
  it('is nowhere without room, except for the one looked at', () => {
    const crowd = Array.from({ length: 8 }, (_, i) => label(`p${i}`, 200 + i, 200));
    const written = laidOut([label('main', 200, 200, true), ...crowd], [tagBox(200, 225)]);
    expect(written.has('main')).toBe(true);
    expect(written.size).toBeLessThan(5);
    // Whoever is pointed at gets theirs all the same.
    expect(written.has('p7')).toBe(false);
    expect(laidOut([label('main', 200, 200, true), ...crowd.map((l) => ({ ...l, pointed: l.key === 'p7' }))], []).has('p7')).toBe(true);
  });
});
