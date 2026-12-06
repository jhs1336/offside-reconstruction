"""Body meshes as one binary glTF 2.0 file (``.glb``).

glTF's axes and units are the scene's: ``y`` up, right-handed, metres. So
the world vertices are written as they are, one node and mesh per person
(named by their key), all sharing one triangle list. The web viewer reads
the file with a small parser (``apps/web/src/bodies/glb.ts``); Blender and
any glTF viewer open it as well.

A mesh can carry extra per-vertex values as custom attributes (glTF's
``_NAME`` convention, float scalars): ``_CONFIDENCE`` is each vertex's
body part confidence (``reconstruction.confidence``), 0-1, NaN unknown.
"""

from __future__ import annotations

import json
import struct

import numpy as np

MAGIC = 0x46546C67  # "glTF"
_JSON, _BIN = 0x4E4F534A, 0x004E4942
_FLOAT, _UINT = 5126, 5125
_ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER = 34962, 34963


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals (unit; zero where a vertex has no face)."""
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, f[:, k], n)
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return np.divide(out, length, out=np.zeros_like(out), where=length > 0)


def _pad(data: bytes, fill: bytes) -> bytes:
    return data + fill * (-len(data) % 4)


def write_glb(meshes: list[tuple[str, np.ndarray]], faces: np.ndarray, normals: bool = True,
              attributes: dict[str, dict[str, np.ndarray]] | None = None) -> bytes:
    """``meshes`` is ``(name, (V, 3) vertices)`` per person; every mesh uses
    ``faces`` ``(F, 3)``. ``attributes`` adds, by mesh name, custom
    per-vertex scalars (``{"_CONFIDENCE": (V,)}``)."""
    attributes = attributes or {}
    faces = np.ascontiguousarray(faces, dtype=np.uint32)
    chunks: list[bytes] = []
    views: list[dict] = []
    accessors: list[dict] = []
    offset = 0

    def add(data: np.ndarray, target: int, accessor: dict) -> int:
        nonlocal offset
        raw = np.ascontiguousarray(data).tobytes()
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": target})
        chunks.append(_pad(raw, b"\0"))
        offset += len(chunks[-1])
        accessors.append({"bufferView": len(views) - 1, **accessor})
        return len(accessors) - 1

    indices = add(faces.ravel(), _ELEMENT_ARRAY_BUFFER,
                  {"componentType": _UINT, "count": int(faces.size), "type": "SCALAR"})
    nodes, gl_meshes = [], []
    for name, vertices in meshes:
        v = np.asarray(vertices, np.float32)
        attrs = {"POSITION": add(v, _ARRAY_BUFFER, {
            "componentType": _FLOAT, "count": len(v), "type": "VEC3",
            "min": [float(x) for x in v.min(axis=0)], "max": [float(x) for x in v.max(axis=0)]})}
        if normals:
            attrs["NORMAL"] = add(vertex_normals(v, faces).astype(np.float32), _ARRAY_BUFFER,
                                  {"componentType": _FLOAT, "count": len(v), "type": "VEC3"})
        for key, values in attributes.get(name, {}).items():
            if not key.startswith("_"):
                raise ValueError(f"Custom glTF attributes start with an underscore: {key!r}.")
            values = np.asarray(values, np.float32).reshape(-1)
            if len(values) != len(v):
                raise ValueError(f"{key} of {name} has {len(values)} values for {len(v)} vertices.")
            attrs[key] = add(values, _ARRAY_BUFFER, {"componentType": _FLOAT, "count": len(v), "type": "SCALAR"})
        gl_meshes.append({"name": name, "primitives": [{"attributes": attrs, "indices": indices, "mode": 4}]})
        nodes.append({"name": name, "mesh": len(gl_meshes) - 1})
    doc = {
        "asset": {"version": "2.0", "generator": "offside-reconstruction"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": gl_meshes,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": offset}],
    }
    body = _pad(json.dumps(doc, separators=(",", ":")).encode("utf-8"), b" ")
    binary = b"".join(chunks)
    total = 12 + 8 + len(body) + 8 + len(binary)
    return (struct.pack("<III", MAGIC, 2, total) + struct.pack("<II", len(body), _JSON) + body
            + struct.pack("<II", len(binary), _BIN) + binary)


def read_glb(data: bytes, attribute: str = "POSITION") -> tuple[dict, dict[str, np.ndarray], np.ndarray]:
    """``(gltf json, {mesh name: (V, 3) positions}, faces (F, 3))`` of a
    file written by :func:`write_glb`; another ``attribute`` (``_CONFIDENCE``)
    in place of the positions, for the meshes that have it."""
    magic, version, total = struct.unpack_from("<III", data, 0)
    if magic != MAGIC or version != 2 or total != len(data):
        raise ValueError("Not a glTF 2.0 binary file.")
    length, kind = struct.unpack_from("<II", data, 12)
    doc = json.loads(data[20:20 + length])
    blength, bkind = struct.unpack_from("<II", data, 20 + length)
    if kind != _JSON or bkind != _BIN:
        raise ValueError("Unexpected glTF chunks.")
    binary = data[28 + length:28 + length + blength]

    def accessor(i: int) -> np.ndarray:
        a = doc["accessors"][i]
        view = doc["bufferViews"][a["bufferView"]]
        dtype = np.float32 if a["componentType"] == _FLOAT else np.uint32
        width = 3 if a["type"] == "VEC3" else 1
        out = np.frombuffer(binary, dtype, a["count"] * width, view["byteOffset"])
        return out.reshape(-1, 3) if width == 3 else out

    meshes = {m["name"]: accessor(m["primitives"][0]["attributes"][attribute]) for m in doc["meshes"]
              if attribute in m["primitives"][0]["attributes"]}
    faces = accessor(doc["meshes"][0]["primitives"][0]["indices"]).reshape(-1, 3) if doc["meshes"] else np.zeros((0, 3), np.uint32)
    return doc, meshes, faces
