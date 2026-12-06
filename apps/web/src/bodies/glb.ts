/**
 * A small reader for the body meshes' glTF binary files (written by the
 * backend's `reconstruction/glb.py`): float positions and normals per
 * mesh, its body part confidence per vertex (the custom `_CONFIDENCE`
 * attribute, when written), and the shared unsigned-int triangle list. Not
 * a general glTF loader: no textures, materials, transforms or other
 * component types.
 */

const MAGIC = 0x46546c67;
const JSON_CHUNK = 0x4e4f534a;
const BIN_CHUNK = 0x004e4942;
const FLOAT = 5126;
const UNSIGNED_INT = 5125;

export interface BodyGeometry {
  readonly positions: Float32Array;
  readonly normals: Float32Array | null;
  readonly indices: Uint32Array;
  /** Each vertex's body part confidence, 0-1 (NaN: unknown); null when not written. */
  readonly confidence: Float32Array | null;
}

interface Accessor {
  readonly bufferView: number;
  readonly componentType: number;
  readonly count: number;
  readonly type: string;
}

interface GltfDocument {
  readonly accessors: readonly Accessor[];
  readonly bufferViews: readonly { readonly byteOffset?: number; readonly byteLength: number }[];
  readonly meshes: readonly {
    readonly name: string;
    readonly primitives: readonly { readonly attributes: Record<string, number>; readonly indices: number }[];
  }[];
}

/** Each mesh's geometry, by mesh name. Throws on a file it cannot read. */
export function parseGlb(buffer: ArrayBuffer): Map<string, BodyGeometry> {
  const view = new DataView(buffer);
  if (buffer.byteLength < 20 || view.getUint32(0, true) !== MAGIC || view.getUint32(4, true) !== 2) {
    throw new Error('Not a glTF 2.0 binary file.');
  }
  const jsonLength = view.getUint32(12, true);
  if (view.getUint32(16, true) !== JSON_CHUNK) throw new Error('The glTF file has no JSON chunk.');
  const doc = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, jsonLength))) as GltfDocument;
  const binStart = 20 + jsonLength;
  if (view.getUint32(binStart + 4, true) !== BIN_CHUNK) throw new Error('The glTF file has no binary chunk.');
  const bin = binStart + 8;

  const accessor = (i: number): Float32Array | Uint32Array => {
    const a = doc.accessors[i];
    const bv = doc.bufferViews[a.bufferView];
    const width = a.type === 'VEC3' ? 3 : 1;
    const offset = bin + (bv.byteOffset ?? 0);
    // Copies: the views must be 4-byte aligned, and the geometry owns its arrays.
    if (a.componentType === FLOAT) return new Float32Array(buffer.slice(offset, offset + a.count * width * 4));
    if (a.componentType === UNSIGNED_INT) return new Uint32Array(buffer.slice(offset, offset + a.count * width * 4));
    throw new Error(`Unsupported glTF component type ${a.componentType}.`);
  };

  const out = new Map<string, BodyGeometry>();
  let shared: Uint32Array | null = null;
  let sharedIndex = -1;
  for (const mesh of doc.meshes) {
    const prim = mesh.primitives[0];
    if (prim.indices !== sharedIndex) {
      shared = accessor(prim.indices) as Uint32Array;
      sharedIndex = prim.indices;
    }
    const normal = prim.attributes.NORMAL;
    const confidence = prim.attributes._CONFIDENCE;
    out.set(mesh.name, {
      positions: accessor(prim.attributes.POSITION) as Float32Array,
      normals: normal === undefined ? null : (accessor(normal) as Float32Array),
      indices: shared as Uint32Array,
      confidence: confidence === undefined ? null : (accessor(confidence) as Float32Array),
    });
  }
  return out;
}

/**
 * A key per geometry: three.js keeps a geometry's bounding sphere from its
 * first vertices and culls the mesh by it, so a new body (another
 * reconstruction, another place) needs a new three.js geometry, not new
 * arrays in the old one, or it vanishes whenever the old place is out of view.
 */
const GEOMETRY_IDS = new WeakMap<BodyGeometry, number>();
let nextGeometryId = 0;

export function geometryKey(geometry: BodyGeometry): number {
  let id = GEOMETRY_IDS.get(geometry);
  if (id === undefined) {
    id = nextGeometryId++;
    GEOMETRY_IDS.set(geometry, id);
  }
  return id;
}
