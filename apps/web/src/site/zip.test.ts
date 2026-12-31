// @vitest-environment node
import { crc32, deflateRawSync } from 'node:zlib';
import { describe, expect, it } from 'vitest';
import { entriesOf, inHand, joinZips } from './zip';

const text = (n: number, letter: string) => new TextEncoder().encode(letter.repeat(n));
/** As Python writes one into a stream: each entry's sizes come after it, and again in the list at the end. */
function zip(files: Record<string, Uint8Array>): Blob {
  const [parts, lines]: [Uint8Array<ArrayBuffer>[], Uint8Array<ArrayBuffer>[]] = [[], []];
  let at = 0;
  const packed = (size: number, fields: [number, number, number][]) => {
    const view = new DataView(new ArrayBuffer(size));
    for (const [where, value, bytes] of fields) view[bytes === 4 ? 'setUint32' : 'setUint16'](where, value, true);
    return new Uint8Array(view.buffer);
  };
  for (const [name, data] of Object.entries(files)) {
    const [n, body, crc] = [new TextEncoder().encode(name), new Uint8Array(deflateRawSync(data)), crc32(data)];
    const mine = [packed(30, [[0, 0x04034b50, 4], [6, 8, 2], [8, 8, 2], [26, n.length, 2]]), n, body, packed(16, [[0, 0x08074b50, 4], [4, crc, 4], [8, body.length, 4], [12, data.length, 4]])];
    lines.push(packed(46, [[0, 0x02014b50, 4], [8, 8, 2], [10, 8, 2], [16, crc, 4], [20, body.length, 4], [24, data.length, 4], [28, n.length, 2], [42, at, 4]]), n);
    parts.push(...mine);
    at += mine.reduce((sum, p) => sum + p.length, 0);
  }
  const length = lines.reduce((sum, l) => sum + l.length, 0);
  const count = Object.keys(files).length;
  return new Blob([...parts, ...lines, packed(22, [[0, 0x06054b50, 4], [8, count, 2], [10, count, 2], [12, length, 4], [16, at, 4]])]);
}
const names = async (z: Blob) => (await entriesOf(z)).map((e) => e.name);

describe('two zips', () => {
  const older = zip({ 'project.json': text(50, 'o'), 'incident/bodies.glb': text(5000, 'b'), 'incident/gone.json': text(50, 'g') });
  const newer = zip({ 'project.json': text(80, 'n'), 'incident/selection.json': text(90, 's') });
  it('are joined with what is still the same, each entry where the list says it is', async () => {
    const joined = await joinZips(newer, older, ['incident/bodies.glb']);
    expect(await names(joined)).toEqual(['project.json', 'incident/selection.json', 'incident/bodies.glb']);
    const [was, is] = [(await entriesOf(older))[1]!, (await entriesOf(joined))[2]!];
    expect(is.crc).toBe(was.crc);
    expect(await joined.slice(is.from, is.to).arrayBuffer()).toEqual(await older.slice(was.from, was.to).arrayBuffer());
    // And can be joined again, as the next save does.
    expect(await names(await joinZips(newer, joined, ['incident/bodies.glb']))).toEqual(await names(joined));
  });
  it('are not joined when nothing of the older one is wanted, or it does not have that', async () => {
    expect(await joinZips(newer, older, [])).toBe(newer);
    await expect(joinZips(newer, older, ['incident/frame.png'])).rejects.toThrow(/missing/);
    await expect(entriesOf(new Blob(['not a zip, and long enough to be one']))).rejects.toThrow();
  });
  it('are told apart by checksum, for what is worth it', async () => {
    const noise = crypto.getRandomValues(new Uint8Array(60_000));
    const large = zip({ 'project.json': text(9, 'p'), 'incident/a.glb': new Uint8Array([...noise, ...noise.toReversed()]), 'incident/b.json': text(9, 'b') });
    expect(await inHand(large)).toEqual([expect.stringMatching(/^incident\/a\.glb~[0-9a-f]{1,8}$/)]);
  });
});
