/** Makes zips for tests. They need Node's own Blob: `// @vitest-environment node`. */
import { crc32, deflateRawSync } from 'node:zlib';

export const text = (n: number, letter: string) => new TextEncoder().encode(letter.repeat(n));
/** As Python writes one into a stream: each entry's sizes come after it, and again in the list at the end. */
export function zip(files: Record<string, Uint8Array>): Blob {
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
