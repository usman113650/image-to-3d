"""Read exported files back as an importer sees them, without Blender: .fbx (our parser, fbx.py), .glb and .obj.

`read(path)` gives what the export check compares with what was written (stages/export.py `compare`):
  dump: {"n": objects, "v<i>": vertices, "s<i>": polygon sizes, "c<i>": corners, "n<i>": corner normals,
         "uv<i>": corner UVs (v up), "t<i>": corner tangents if the file has them}, in glTF axes and metres;
  rec:  {"objects": names, "materials": [{"inputs": {"Base Color" | "Roughness" | "Metallic" | "Normal":
         {"image", "size": [w, h], "colorspace": "sRGB" | "Non-Color" | None}}}]};
  images: {"Base Color" | "Normal" | ...: PNG bytes} of the first material, for the review renders.
A colour space is what the format itself says: glTF by the slot (base colour sRGB, the rest data); FBX by the
slot, as importers treat it; .mtl says nothing (None).
"""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np

from . import fbx


def _size(data: bytes) -> list[int]:
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as im:
            return [int(im.size[0]), int(im.size[1])]
    except Exception:  # noqa: BLE001  an image that doesn't decode reads as 0 x 0
        return [0, 0]


def read(path: Path):
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".fbx":
        return read_fbx(path)
    if ext == ".glb":
        return read_glb(path)
    if ext == ".obj":
        return read_obj(path)
    raise ValueError(f"can't read {path.name}")


def _input(name: str, data: bytes, colorspace):
    return {"image": name, "size": _size(data), "colorspace": colorspace}


# ---------------------------------------------------------------- .fbx

FBX_INPUTS = {"DiffuseColor": ("Base Color", "sRGB"), "ShininessExponent": ("Roughness", "Non-Color"),
              "ReflectionFactor": ("Metallic", "Non-Color"), "NormalMap": ("Normal", "Non-Color")}


def read_fbx(path: Path):
    sc = fbx.meshes(fbx.read(path))
    if sc["axes"].get("UpAxis", 1) != 1 or sc["axes"].get("FrontAxis", 2) != 2:
        raise ValueError(f"axes {sc['axes']} aren't Y up, front Z")
    dump, rec, images = {"n": len(sc["objects"])}, {"objects": [], "materials": []}, {}
    for i, o in enumerate(sc["objects"]):
        dump.update({f"v{i}": o["verts"], f"s{i}": o["sizes"], f"c{i}": o["corners"]})
        if o["normals"] is not None:
            dump[f"n{i}"] = o["normals"]
        if o["uv"] is not None:
            dump[f"uv{i}"] = o["uv"]
        if o["tangents"] is not None:
            t = o["tangents"]
            if o["binormals"] is not None and o["normals"] is not None:  # the sign: binormal = sign * n x t
                w = np.where((np.cross(o["normals"], t) * o["binormals"]).sum(1) < 0, -1.0, 1.0)
                t = np.concatenate([t, w[:, None]], 1)
            dump[f"t{i}"] = t
        rec["objects"].append(o["name"])
    for m in sc["materials"].values():
        ins = {}
        for slot, s in m["slots"].items():
            if slot in FBX_INPUTS:
                k, cs = FBX_INPUTS[slot]
                ins[k] = _input(s["file"], s["bytes"] or _neighbour(path, s["file"]), cs)
                if not images.get(k):
                    images[k] = s["bytes"] or _neighbour(path, s["file"])
        rec["materials"].append({"name": m["name"], "inputs": ins})
    return dump, rec, images


def _neighbour(path: Path, fn: str) -> bytes:
    """A texture that isn't embedded: the file of that name beside the model."""
    f = path.parent / Path(fn.replace("\\", "/")).name
    return f.read_bytes() if f.exists() else b""


# ---------------------------------------------------------------- .glb

_CTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _quat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_glb(path: Path):
    data = Path(path).read_bytes()
    magic, _ver, _total = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        raise ValueError("not a .glb")
    jlen, _ = struct.unpack_from("<II", data, 12)
    doc = json.loads(data[20:20 + jlen])
    pos = 20 + jlen
    blen, _ = struct.unpack_from("<II", data, pos)
    binc = data[pos + 8:pos + 8 + blen]

    def view(i):
        v = doc["bufferViews"][i]
        o = v.get("byteOffset", 0)
        return binc[o:o + v["byteLength"]], v.get("byteStride")

    def accessor(i):
        a = doc["accessors"][i]
        raw, stride = view(a["bufferView"])
        dt = np.dtype(_CTYPE[a["componentType"]])
        w = _WIDTH[a["type"]]
        off = a.get("byteOffset", 0)
        if stride and stride != w * dt.itemsize:
            rows = np.frombuffer(raw, np.uint8)[off:]
            out = np.stack([np.frombuffer(rows[k * stride:k * stride + w * dt.itemsize].tobytes(), dt)
                            for k in range(a["count"])])
        else:
            out = np.frombuffer(raw, dt, count=a["count"] * w, offset=off).reshape(a["count"], w)
        return out.astype(np.float64 if dt == np.float32 else np.int64)

    def image(tex):
        src = doc["textures"][tex["index"]]["source"]
        im = doc["images"][src]
        return im.get("name") or f"image{src}", view(im["bufferView"])[0] if "bufferView" in im else b""

    def matrix(nd):
        if "matrix" in nd:
            return np.asarray(nd["matrix"], np.float64).reshape(4, 4).T
        M = np.eye(4)
        M[:3, :3] = _quat(nd.get("rotation", (0, 0, 0, 1))) @ np.diag(nd.get("scale", (1, 1, 1)))
        M[:3, 3] = nd.get("translation", (0, 0, 0))
        return M

    dump, rec, images = {"n": 0}, {"objects": [], "materials": []}, {}
    stack = [(i, np.eye(4)) for i in doc["scenes"][doc.get("scene", 0)]["nodes"]]
    while stack:
        ni, parent = stack.pop(0)
        nd = doc["nodes"][ni]
        M = parent @ matrix(nd)
        stack += [(c, M) for c in nd.get("children", [])]
        if "mesh" not in nd:
            continue
        mesh = doc["meshes"][nd["mesh"]]
        Nm = np.linalg.inv(M[:3, :3]).T
        for prim in mesh["primitives"]:
            if prim.get("mode", 4) != 4:
                continue
            at = prim["attributes"]
            V = accessor(at["POSITION"]) @ M[:3, :3].T + M[:3, 3]
            idx = accessor(prim["indices"]).ravel() if "indices" in prim else np.arange(len(V))
            i = dump["n"]
            dump.update({f"v{i}": V, f"s{i}": np.full(len(idx) // 3, 3, np.int64), f"c{i}": idx})
            if "NORMAL" in at:
                n = accessor(at["NORMAL"]) @ Nm.T
                dump[f"n{i}"] = (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30))[idx]
            if "TANGENT" in at:
                t = accessor(at["TANGENT"])
                dump[f"t{i}"] = np.concatenate([t[:, :3] @ M[:3, :3].T, t[:, 3:]], 1)[idx]
            if "TEXCOORD_0" in at:
                st = accessor(at["TEXCOORD_0"])
                dump[f"uv{i}"] = np.stack([st[:, 0], 1.0 - st[:, 1]], 1)[idx]
            dump["n"] += 1
            rec["objects"].append(nd.get("name") or mesh.get("name") or f"mesh{i}")
            if "material" in prim:
                m = doc["materials"][prim["material"]]
                pbr = m.get("pbrMetallicRoughness", {})
                ins = {}
                for k, tex, cs in (("Base Color", pbr.get("baseColorTexture"), "sRGB"),
                                   ("Roughness", pbr.get("metallicRoughnessTexture"), "Non-Color"),
                                   ("Metallic", pbr.get("metallicRoughnessTexture"), "Non-Color"),
                                   ("Normal", m.get("normalTexture"), "Non-Color")):
                    if tex is not None:
                        name, raw = image(tex)
                        ins[k] = _input(name, raw, cs)
                        images.setdefault(k, raw)
                rec["materials"].append({"name": m.get("name", ""), "inputs": ins})
    return dump, rec, images


# ---------------------------------------------------------------- .obj

def read_obj(path: Path):
    path = Path(path)
    v, vt, vn = [], [], []
    objs = []  # [name, sizes, corners, uv idx, normal idx]
    mtllib, cur = None, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            k, _, rest = line.partition(" ")
            if k == "v":
                v.append(rest.split()[:3])
            elif k == "vt":
                vt.append(rest.split()[:2])
            elif k == "vn":
                vn.append(rest.split()[:3])
            elif k == "f":
                if cur is None:
                    cur = [path.stem, [], [], [], []]
                    objs.append(cur)
                parts = [p.split("/") for p in rest.split()]
                cur[1].append(len(parts))
                for p in parts:
                    cur[2].append(int(p[0]))
                    cur[3].append(int(p[1]) if len(p) > 1 and p[1] else 0)
                    cur[4].append(int(p[2]) if len(p) > 2 and p[2] else 0)
            elif k == "o" or k == "g":
                cur = [rest.strip(), [], [], [], []]
                objs.append(cur)
            elif k == "mtllib":
                mtllib = rest.strip()
    objs = [o for o in objs if o[1]]
    V = np.asarray(v, np.float64).reshape(-1, 3)
    VT = np.asarray(vt, np.float64).reshape(-1, 2)
    VN = np.asarray(vn, np.float64).reshape(-1, 3)

    def ix(a, n):  # OBJ indices: 1-based, negative from the end
        a = np.asarray(a, np.int64)
        return np.where(a < 0, n + a, a - 1)

    dump, rec, images = {"n": len(objs)}, {"objects": [o[0] for o in objs], "materials": []}, {}
    for i, (_name, sizes, c, t, n) in enumerate(objs):
        dump.update({f"v{i}": V, f"s{i}": np.asarray(sizes, np.int64), f"c{i}": ix(c, len(V))})
        if len(VN) and all(n):
            nn = VN[ix(n, len(VN))]
            dump[f"n{i}"] = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-30)
        if len(VT) and all(t):
            dump[f"uv{i}"] = VT[ix(t, len(VT))]
    if mtllib and (path.parent / mtllib).exists():
        keys = {"map_Kd": "Base Color", "map_Pr": "Roughness", "map_Pm": "Metallic", "map_Bump": "Normal",
                "bump": "Normal", "norm": "Normal"}
        ins = {}
        for line in (path.parent / mtllib).read_text(encoding="utf-8").splitlines():
            k, _, rest = line.strip().partition(" ")
            if k in keys and rest:
                fn = rest.split()[-1]  # options (-bm 1, ...) come first
                f = path.parent / fn
                raw = f.read_bytes() if f.exists() else b""
                ins[keys[k]] = _input(fn, raw, None)
                images.setdefault(keys[k], raw)
        rec["materials"].append({"name": "asset", "inputs": ins})
    return dump, rec, images
