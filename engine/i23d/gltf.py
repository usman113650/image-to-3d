"""A small .glb writer: triangle meshes with positions, normals, tangents and UVs, one PBR material with
embedded PNG textures. Written by hand (not through trimesh) so the file carries tangents, which make the
normal map read the same in every viewer, and so every buffer view has its target.

Axes and units are glTF's: Y up, front +Z, metres. UVs come in as (u, v) with v up, as Blender and the
engine keep them, and are written as glTF's (s, t) = (u, 1 - v).
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
FLOAT, UNSIGNED_SHORT, UNSIGNED_INT = 5126, 5123, 5125


@dataclass
class Material:
    basecolor: Path
    orm: Path  # occlusion R, roughness G, metal B
    normal: Path
    name: str = "asset"


@dataclass
class Node:
    name: str
    positions: np.ndarray  # (n, 3)
    indices: np.ndarray  # (m, 3)
    normals: np.ndarray | None = None  # (n, 3)
    tangents: np.ndarray | None = None  # (n, 4), w = bitangent sign
    uv: np.ndarray | None = None  # (n, 2), v up
    material: Material | None = None


class _Buf:
    def __init__(self):
        self.data = bytearray()
        self.views: list[dict] = []

    def add(self, b: bytes, target: int | None = None) -> int:
        self.data += b"\0" * (-len(self.data) % 4)
        v = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(b)}
        if target:
            v["target"] = target
        self.views.append(v)
        self.data += b
        return len(self.views) - 1


def write_glb(path: Path, nodes: list[Node]) -> None:
    buf, acc, meshes, gnodes = _Buf(), [], [], []
    images, textures, materials, mat_index = [], [], [], {}

    def accessor(a: np.ndarray, kind: str, target: int, minmax: bool = False) -> int:
        if kind == "SCALAR":
            ctype = UNSIGNED_SHORT if a.max(initial=0) < 65535 else UNSIGNED_INT
            a = a.astype(np.uint16 if ctype == UNSIGNED_SHORT else np.uint32)
        else:
            ctype, a = FLOAT, a.astype(np.float32)
        d = {"bufferView": buf.add(np.ascontiguousarray(a).tobytes(), target), "componentType": ctype,
             "count": int(len(a)), "type": kind}
        if minmax:
            d["min"], d["max"] = a.min(0).tolist(), a.max(0).tolist()
        acc.append(d)
        return len(acc) - 1

    def texture(p: Path) -> int:
        images.append({"bufferView": buf.add(Path(p).read_bytes()), "mimeType": "image/png"})
        textures.append({"sampler": 0, "source": len(images) - 1})
        return len(textures) - 1

    def material(m: Material) -> int:
        key = (str(m.basecolor), str(m.orm), str(m.normal))
        if key not in mat_index:
            orm = texture(m.orm)
            materials.append({"name": m.name, "pbrMetallicRoughness": {
                "baseColorTexture": {"index": texture(m.basecolor)}, "metallicRoughnessTexture": {"index": orm},
                "metallicFactor": 1.0, "roughnessFactor": 1.0},
                "normalTexture": {"index": texture(m.normal)}, "occlusionTexture": {"index": orm}})
            mat_index[key] = len(materials) - 1
        return mat_index[key]

    for nd in nodes:
        attrs = {"POSITION": accessor(nd.positions, "VEC3", ARRAY_BUFFER, minmax=True)}
        n = None
        if nd.normals is not None:
            n = unit_rows(nd.normals, np.array([0.0, 1.0, 0.0]))
            attrs["NORMAL"] = accessor(n, "VEC3", ARRAY_BUFFER)
        if nd.tangents is not None:
            t = np.array(nd.tangents, np.float64)
            # MikkTSpace gives a zero tangent where a triangle's UVs collapse (decimated meshes): any direction
            # across the normal is as good there, and glTF needs unit length
            t[:, :3] = unit_rows(t[:, :3], None if n is None else n)
            t[:, 3] = np.where(t[:, 3] < 0, -1.0, 1.0)
            attrs["TANGENT"] = accessor(t, "VEC4", ARRAY_BUFFER)
        if nd.uv is not None:
            st = np.stack([nd.uv[:, 0], 1.0 - nd.uv[:, 1]], 1)
            attrs["TEXCOORD_0"] = accessor(st, "VEC2", ARRAY_BUFFER)
        prim = {"attributes": attrs, "indices": accessor(np.asarray(nd.indices).ravel(), "SCALAR",
                                                          ELEMENT_ARRAY_BUFFER), "mode": 4}
        if nd.material is not None:
            prim["material"] = material(nd.material)
        meshes.append({"name": nd.name, "primitives": [prim]})
        gnodes.append({"name": nd.name, "mesh": len(meshes) - 1})

    doc = {"asset": {"version": "2.0", "generator": "i23d"}, "scene": 0,
           "scenes": [{"nodes": list(range(len(gnodes)))}], "nodes": gnodes, "meshes": meshes,
           "accessors": acc, "bufferViews": buf.views, "buffers": [{"byteLength": len(buf.data)}]}
    if materials:
        doc.update({"materials": materials, "textures": textures, "images": images,
                    "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]})
    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    bin_ = bytes(buf.data) + b"\0" * (-len(buf.data) % 4)
    total = 12 + 8 + len(js) + 8 + len(bin_)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(bin_), 0x004E4942) + bin_)


def unit_rows(v, fallback) -> np.ndarray:
    """Rows scaled to unit length. A row too short (or not finite) to scale gets `fallback`: one vector for all,
    or per row a normal to stand across (a unit vector perpendicular to it), or None for +X."""
    v = np.array(v, np.float64)
    ln = np.linalg.norm(v, axis=1)
    bad = ~np.isfinite(ln) | (ln < 1e-9)
    v[~bad] /= ln[~bad, None]
    if bad.any():
        if fallback is None:
            v[bad] = (1.0, 0.0, 0.0)
        elif np.ndim(fallback) == 1:
            v[bad] = fallback
        else:
            nb = np.asarray(fallback, np.float64)[bad]
            axis = np.where(np.abs(nb[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
            c = np.cross(nb, axis)
            v[bad] = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
    return v
