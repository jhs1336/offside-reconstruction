// @vitest-environment node
import { describe, expect, it } from 'vitest';
import { text, zip } from '../test/zip';
import { contentOf, entriesOf, joinZips, largeOf } from './zip';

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
    expect(await (await contentOf(joined, is)).text()).toBe('b'.repeat(5000));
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
    expect(await largeOf(large, 'incident/', true)).toEqual([expect.stringMatching(/^incident\/a\.glb~[0-9a-f]{1,8}$/)]);
  });
});
