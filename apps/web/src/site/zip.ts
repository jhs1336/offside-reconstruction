/**
 * Joins two zips without unpacking them: a project's export is mostly 3D
 * bodies, which seldom change, and fetching those again with every save would
 * take most of a minute. The backend leaves out what is still the same
 * (`have` of `/export`), and that is taken from the save there was. Only what
 * is copied is looked at: entries are copied byte for byte, and what has to
 * be known of them is in the list at the end of each zip. `contentOf` unpacks
 * a single one.
 */
export interface Entry {
  readonly name: string;
  readonly crc: number;
  /** Its bytes in the file: its own header, its data and what comes after it. */
  readonly from: number;
  readonly to: number;
  /** As it is in the file: packed, unless it is `plain`. */
  readonly size: number;
  readonly plain: boolean;
  /** Its line in the list at the end. */
  readonly line: Uint8Array;
}
const [END, LINE] = [0x06054b50, 0x02014b50];
const END_SIZE = 22;
/** Above this, a zip is written in another way, which this does not read. */
const MOST = 0xffffffff;

/** What is in a zip; throws when it cannot be read this way. */
export async function entriesOf(zip: Blob): Promise<Entry[]> {
  // The app writes no comment after the list, so the end is where it always is.
  const end = new DataView(await zip.slice(Math.max(0, zip.size - END_SIZE)).arrayBuffer());
  if (end.byteLength < END_SIZE || end.getUint32(0, true) !== END) throw new Error('This is not a file of this app.');
  const [count, length, start] = [end.getUint16(10, true), end.getUint32(12, true), end.getUint32(16, true)];
  if (start === MOST || count === 0xffff) throw new Error('This file is too large to be joined.');
  const list = await zip.slice(start, start + length).arrayBuffer();
  const view = new DataView(list);
  const found: Omit<Entry, 'to'>[] = [];
  for (let at = 0; found.length < count; ) {
    if (view.getUint32(at, true) !== LINE) throw new Error('This file is damaged.');
    const size = 46 + view.getUint16(at + 28, true) + view.getUint16(at + 30, true) + view.getUint16(at + 32, true);
    found.push({
      name: new TextDecoder().decode(new Uint8Array(list, at + 46, view.getUint16(at + 28, true))),
      crc: view.getUint32(at + 16, true),
      size: view.getUint32(at + 20, true),
      plain: view.getUint16(at + 10, true) === 0,
      from: view.getUint32(at + 42, true),
      line: new Uint8Array(list, at, size),
    });
    at += size;
  }
  // One entry ends where the next one starts.
  const starts = [...found.map((e) => e.from), start].sort((a, b) => a - b);
  return found.map((e) => ({ ...e, to: starts[starts.indexOf(e.from) + 1]! }));
}

/** What is in an entry, unpacked. */
export async function contentOf(zip: Blob, e: Entry): Promise<Blob> {
  const own = new DataView(await zip.slice(e.from, e.from + 30).arrayBuffer());
  const start = e.from + 30 + own.getUint16(26, true) + own.getUint16(28, true);
  const data = zip.slice(start, start + e.size);
  return e.plain ? data : new Response(data.stream().pipeThrough(new DecompressionStream('deflate-raw'))).blob();
}

/** `newer` with these entries of `older` added. */
export async function joinZips(newer: Blob, older: Blob, names: readonly string[]): Promise<Blob> {
  if (names.length === 0) return newer;
  const [fresh, kept] = [await entriesOf(newer), (await entriesOf(older)).filter((e) => names.includes(e.name))];
  if (kept.length !== names.length) throw new Error('Something is missing in what was saved before.');
  const parts: BlobPart[] = [];
  const lines: Uint8Array<ArrayBuffer>[] = [];
  let at = 0;
  for (const [zip, entries] of [[newer, fresh], [older, kept]] as const) {
    for (const e of entries) {
      const line = new Uint8Array(e.line);
      new DataView(line.buffer).setUint32(42, at, true);
      parts.push(zip.slice(e.from, e.to));
      lines.push(line);
      at += e.to - e.from;
    }
  }
  const length = lines.reduce((n, l) => n + l.byteLength, 0);
  const end = new DataView(new ArrayBuffer(END_SIZE));
  end.setUint32(0, END, true);
  end.setUint16(8, lines.length, true);
  end.setUint16(10, lines.length, true);
  end.setUint32(12, length, true);
  end.setUint32(16, at, true);
  return new Blob([...parts, ...lines, end.buffer], { type: 'application/zip' });
}

/** Entries that are worth not fetching again. */
const LARGE = 100_000;
/** What to say one has, for the backend to leave out: the larger entries of a folder, by name, and `sum`: with their checksum. */
export const largeOf = async (zip: Blob, folder: string, sum = false): Promise<string[]> =>
  (await entriesOf(zip)).filter((e) => e.size > LARGE && e.name.startsWith(folder)).map((e) => (sum ? `${e.name}~${e.crc.toString(16)}` : e.name));
