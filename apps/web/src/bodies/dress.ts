/**
 * A reconstructed body drawn as a footballer instead of a bare mannequin.
 *
 * The body model knows nothing of kits: it returns an unclothed body of one
 * colour, heavier than a footballer (it takes a loose shirt for the body, and
 * leans towards the average adult), with a face made up from a head a few
 * pixels tall. So for drawing only:
 *
 * - the body is made leaner, along the body model's own weight axis (joints,
 *   hands and feet stay where they are), and the front of the shirt hangs
 *   smoothly instead of following the bare chest;
 * - it is lit as cloth and soft features would be, not as bare skin;
 * - a kit, hair and eyes are painted on (`kit-material.ts`).
 *
 * The mesh that was reconstructed is not changed, and everything measured
 * (the offside line, distances, how well a body matches the video) is
 * measured on that one. `body-look.bin` is made by the backend's
 * `evaluation body-look`, which says what is in it.
 */
import type { BodyGeometry } from './glb';

/** Rounds of averaging over the neighbours for the light on cloth and on skin. */
const CLOTH_ROUNDS = 14;
const SKIN_ROUNDS = 3;

const PLACE_STEP = 1e-4;
const MOVE_STEP = 1e-5;
const BYTES_PER_VERTEX = 14;

export interface BodyLook {
  readonly vertices: number;
  /** Each vertex's place on the rest body (metres): what the kit is painted by. */
  readonly rest: Float32Array;
  /** Its move from the reconstructed body to the drawn one, in its own axes (metres). */
  readonly move: Float32Array;
  /** The vertex its axes start from. */
  readonly neighbour: Uint16Array;
}

export function parseLook(buffer: ArrayBuffer): BodyLook {
  const vertices = buffer.byteLength / BYTES_PER_VERTEX;
  if (vertices === 0 || !Number.isInteger(vertices)) throw new Error('Not a body look file.');
  return {
    vertices,
    rest: Float32Array.from(new Int16Array(buffer, 0, vertices * 3), (v) => v * PLACE_STEP),
    move: Float32Array.from(new Int16Array(buffer, vertices * 6, vertices * 3), (v) => v * MOVE_STEP),
    neighbour: new Uint16Array(buffer, vertices * 12, vertices),
  };
}

let loading: Promise<BodyLook> | null = null;
/** The look file, fetched once (again after a failure). */
export function loadLook(): Promise<BodyLook> {
  loading ??= fetch(`${import.meta.env.BASE_URL}body-look.bin`)
    .then((r) => {
      if (!r.ok) throw new Error(`body-look.bin: ${r.status}`);
      return r.arrayBuffer();
    })
    .then(parseLook)
    .catch((error: unknown) => {
      loading = null;
      throw error;
    });
  return loading;
}

/** Only the body model's own meshes can be dressed (not approach B's mannequin). */
export function canDress(geometry: BodyGeometry, look: BodyLook): boolean {
  return geometry.positions.length === look.vertices * 3 && geometry.normals !== null;
}

/** Under the shirt or the shorts, on the rest body. */
function clothed(x: number, y: number): boolean {
  return y > 0.6 && y < 1.5 && Math.abs(x) < 0.32;
}

function unit(v: Float32Array): void {
  for (let i = 0; i < v.length; i += 3) {
    const n = Math.hypot(v[i], v[i + 1], v[i + 2]) || 1;
    v[i] /= n;
    v[i + 1] /= n;
    v[i + 2] /= n;
  }
}

/** Area-weighted normals. */
function normalsOf(p: Float32Array, index: Uint32Array): Float32Array {
  const out = new Float32Array(p.length);
  for (let f = 0; f < index.length; f += 3) {
    const [a, b, c] = [index[f] * 3, index[f + 1] * 3, index[f + 2] * 3];
    const [ux, uy, uz] = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]];
    const [vx, vy, vz] = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
    const [nx, ny, nz] = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
    for (const i of [a, b, c]) {
      out[i] += nx;
      out[i + 1] += ny;
      out[i + 2] += nz;
    }
  }
  unit(out);
  return out;
}

/** The triangles with a corner under cloth. */
function clothFaces(index: Uint32Array, rest: Float32Array): Uint32Array {
  const under = (v: number) => clothed(rest[v * 3], rest[v * 3 + 1]);
  const out: number[] = [];
  for (let f = 0; f < index.length; f += 3) {
    if (under(index[f]) || under(index[f + 1]) || under(index[f + 2])) out.push(index[f], index[f + 1], index[f + 2]);
  }
  return Uint32Array.from(out);
}

/** Each normal averaged with its neighbours', more under cloth than on skin. */
function soften(normals: Float32Array, index: Uint32Array, rest: Float32Array): Float32Array {
  let now = normals;
  let faces = index;
  for (let round = 0; round < CLOTH_ROUNDS; round += 1) {
    if (round === SKIN_ROUNDS) faces = clothFaces(index, rest);
    const sum = Float32Array.from(now);
    for (let f = 0; f < faces.length; f += 3) {
      const [a, b, c] = [faces[f] * 3, faces[f + 1] * 3, faces[f + 2] * 3];
      for (let k = 0; k < 3; k += 1) {
        const all = now[a + k] + now[b + k] + now[c + k];
        sum[a + k] += all;
        sum[b + k] += all;
        sum[c + k] += all;
      }
    }
    unit(sum);
    if (round >= SKIN_ROUNDS) {
      for (let i = 0; i < sum.length; i += 3) {
        if (!clothed(rest[i], rest[i + 1])) for (let k = 0; k < 3; k += 1) sum[i + k] = now[i + k];
      }
    }
    now = sum;
  }
  return now;
}

export interface DressedBody {
  readonly positions: Float32Array;
  readonly normals: Float32Array;
}

const DRESSED = new WeakMap<BodyGeometry, DressedBody>();

/** The body as it is drawn. The reconstructed `geometry` is left as it is. */
export function dress(geometry: BodyGeometry, look: BodyLook): DressedBody {
  const before = DRESSED.get(geometry);
  if (before) return before;
  const { positions: p, indices } = geometry;
  const n = geometry.normals!;
  const positions = new Float32Array(p.length);
  for (let i = 0; i < p.length; i += 3) {
    const j = look.neighbour[i / 3] * 3;
    // The vertex's axes on the posed body: `body_look.axes`.
    let [tx, ty, tz] = [p[j] - p[i], p[j + 1] - p[i + 1], p[j + 2] - p[i + 2]];
    const out = tx * n[i] + ty * n[i + 1] + tz * n[i + 2];
    [tx, ty, tz] = [tx - out * n[i], ty - out * n[i + 1], tz - out * n[i + 2]];
    const length = Math.hypot(tx, ty, tz) || 1;
    [tx, ty, tz] = [tx / length, ty / length, tz / length];
    const [bx, by, bz] = [n[i + 1] * tz - n[i + 2] * ty, n[i + 2] * tx - n[i] * tz, n[i] * ty - n[i + 1] * tx];
    const [a, b, c] = [look.move[i], look.move[i + 1], look.move[i + 2]];
    positions[i] = p[i] + tx * a + bx * b + n[i] * c;
    positions[i + 1] = p[i + 1] + ty * a + by * b + n[i + 1] * c;
    positions[i + 2] = p[i + 2] + tz * a + bz * b + n[i + 2] * c;
  }
  const dressed = { positions, normals: soften(normalsOf(positions, indices), indices, look.rest) };
  DRESSED.set(geometry, dressed);
  return dressed;
}
