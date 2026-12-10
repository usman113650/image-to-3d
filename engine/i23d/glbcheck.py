"""Structural checks of a .glb file in Python, so the app needs no Node.js for the Khronos glTF Validator.

It checks what makes a file fail to load or load wrong:
* the GLB container: header, chunks, lengths, alignment;
* every index reference;
* buffers, buffer views and accessors: bounds, alignment and strides, formats, min/max;
* mesh attributes: floats finite, normals unit length, tangent w = ±1, equal counts, index range;
* materials: factor ranges, texture coordinate sets;
* images: the bytes match the mime type;
* nodes: TRS or matrix, unit rotations, no loops or second parents;
* required extensions.

Issue codes and severities follow the Khronos validator where it has the same check (0 error, 1 warning,
2 info, 3 hint), so the two reports can be compared. It is a subset of the Khronos validator: it doesn't check
the JSON schema property by property, animations, skins, cameras or extensions' contents.
The report has the shape gltfcheck.validate gives:
{file: {errors, warnings, infos, hints, version, messages: [{code, severity, message, pointer}]}}.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np

VERSION = "i23d-glbcheck 1"
GLB_MAGIC, JSON_CHUNK, BIN_CHUNK = 0x46546C67, 0x4E4F534A, 0x004E4942
CTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
UNIT_TOL = 0.0005  # the Khronos validator's tolerance for unit-length vectors and quaternions
KNOWN_EXT = {"KHR_materials_emissive_strength", "KHR_materials_ior", "KHR_materials_specular",
             "KHR_materials_transmission", "KHR_materials_clearcoat", "KHR_materials_sheen",
             "KHR_materials_volume", "KHR_materials_unlit", "KHR_texture_transform", "KHR_mesh_quantization",
             "KHR_lights_punctual", "KHR_texture_basisu", "KHR_materials_variants", "KHR_materials_iridescence",
             "KHR_materials_anisotropy", "KHR_materials_dispersion", "EXT_texture_webp", "EXT_meshopt_compression",
             "KHR_draco_mesh_compression"}
ATTR_FORMATS = {  # attribute -> allowed (type, componentType, normalized)
    "POSITION": {("VEC3", 5126, False)},
    "NORMAL": {("VEC3", 5126, False)},
    "TANGENT": {("VEC4", 5126, False)},
    "TEXCOORD": {("VEC2", 5126, False), ("VEC2", 5121, True), ("VEC2", 5123, True)},
    "COLOR": {(t, c, n) for t in ("VEC3", "VEC4") for c, n in ((5126, False), (5121, True), (5123, True))},
    "JOINTS": {("VEC4", 5121, False), ("VEC4", 5123, False)},
    "WEIGHTS": {("VEC4", 5126, False), ("VEC4", 5121, True), ("VEC4", 5123, True)},
}


class _Report:
    def __init__(self):
        self.messages: list[dict] = []

    def add(self, sev: int, code: str, message: str, pointer: str = "") -> None:
        self.messages.append({"code": code, "severity": sev, "message": message, "pointer": pointer})

    def err(self, code, message, pointer=""):
        self.add(0, code, message, pointer)

    def warn(self, code, message, pointer=""):
        self.add(1, code, message, pointer)

    def info(self, code, message, pointer=""):
        self.add(2, code, message, pointer)

    def result(self, max_messages: int = 50) -> dict:
        n = [sum(m["severity"] == s for m in self.messages) for s in range(4)]
        ordered = sorted(self.messages, key=lambda m: m["severity"])
        return {"errors": n[0], "warnings": n[1], "infos": n[2], "hints": n[3], "version": VERSION,
                "messages": ordered[:max_messages]}


def _container(data: bytes, r: _Report) -> tuple[dict | None, bytes | None]:
    """The JSON document and the BIN chunk of a .glb (None where they can't be read)."""
    if len(data) < 12:
        r.err("GLB_UNEXPECTED_END_OF_HEADER", f"the file is {len(data)} bytes, shorter than a GLB header")
        return None, None
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        r.err("GLB_INVALID_MAGIC", f"magic is 0x{magic:08x}, not 'glTF'")
        return None, None
    if version != 2:
        r.err("GLB_INVALID_VERSION", f"GLB version {version}, not 2")
        return None, None
    doc = bin_ = None
    pos, k = 12, 0
    while pos < len(data):
        if pos + 8 > len(data):
            r.err("GLB_UNEXPECTED_END_OF_CHUNK_HEADER", f"chunk {k} header runs past the end of the file")
            break
        clen, ctype = struct.unpack_from("<II", data, pos)
        if clen % 4:
            r.err("GLB_CHUNK_LENGTH_UNALIGNED", f"chunk {k} length {clen} isn't a multiple of 4")
        if pos + 8 + clen > len(data):
            r.err("GLB_UNEXPECTED_END_OF_CHUNK_DATA", f"chunk {k} ({clen} bytes) runs past the end of the file")
            return None, None
        body = data[pos + 8:pos + 8 + clen]
        if k == 0:
            if ctype != JSON_CHUNK:
                r.err("GLB_UNEXPECTED_FIRST_CHUNK", f"the first chunk is 0x{ctype:08x}, not JSON")
                return None, None
            try:
                doc = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as e:
                r.err("INVALID_JSON", f"the JSON chunk doesn't parse: {e}")
                return None, None
            if not isinstance(doc, dict):
                r.err("TYPE_MISMATCH", "the JSON chunk isn't an object")
                return None, None
        elif ctype == BIN_CHUNK:
            if bin_ is not None or k != 1:
                r.err("GLB_UNEXPECTED_BIN_CHUNK", f"chunk {k} is a second or late BIN chunk")
            else:
                bin_ = body
        else:
            r.add(3, "GLB_UNKNOWN_CHUNK_TYPE", f"chunk {k} has an unknown type 0x{ctype:08x}")
        pos += 8 + clen
        k += 1
    if length != len(data):
        r.err("GLB_LENGTH_MISMATCH", f"the header says {length} bytes, the file has {len(data)}")
    if doc is None:
        r.err("GLB_EMPTY_CHUNK" if k == 0 else "INVALID_JSON", "there is no JSON chunk")
    return doc, bin_


class _Doc:
    """The JSON with reference checks: get(kind, i) returns the object or None and records an error."""

    def __init__(self, doc: dict, r: _Report):
        self.d, self.r = doc, r

    def arr(self, kind: str) -> list:
        a = self.d.get(kind, [])
        if not isinstance(a, list):
            self.r.err("TYPE_MISMATCH", f"{kind} isn't an array", f"/{kind}")
            return []
        return a

    def get(self, kind: str, i, ptr: str):
        a = self.arr(kind)
        if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(a):
            self.r.err("UNRESOLVED_REFERENCE", f"{kind}[{i}] doesn't exist ({len(a)} defined)", ptr)
            return None
        return a[i]


def _num(r, v, ptr, lo=-math.inf, hi=math.inf, required=False, integer=False):
    if v is None:
        if required:
            r.err("UNDEFINED_PROPERTY", "a required property is missing", ptr)
        return None
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and (not integer or isinstance(v, int)
                                                                       or float(v).is_integer())
    if not ok:
        r.err("TYPE_MISMATCH", f"{v!r} isn't a{'n integer' if integer else ' number'}", ptr)
        return None
    if not lo <= v <= hi:
        r.err("VALUE_NOT_IN_RANGE", f"{v} is outside [{lo}, {hi}]", ptr)
        return None
    return v


class _Checker:
    def __init__(self, doc: dict, bin_: bytes | None, r: _Report):
        self.D, self.r, self.bin = _Doc(doc, r), r, bin_
        self.views: dict[int, tuple[int, int, int | None]] = {}  # view -> (start in bin, length, stride)
        self.acc_ok: dict[int, bool] = {}
        self.used: dict[str, set] = {k: set() for k in ("accessors", "bufferViews", "materials", "meshes",
                                                         "nodes", "textures", "images", "samplers")}

    # ---- top level
    def asset(self):
        a = self.D.d.get("asset")
        if not isinstance(a, dict):
            self.r.err("UNDEFINED_PROPERTY", "asset is missing", "/asset")
            return
        v = a.get("version")
        if not isinstance(v, str):
            self.r.err("UNDEFINED_PROPERTY", "asset.version is missing", "/asset/version")
        elif not v.startswith("2."):
            self.r.err("UNKNOWN_ASSET_MAJOR_VERSION", f"asset version {v} isn't 2.x", "/asset/version")

    def extensions(self):
        used = self.D.d.get("extensionsUsed", [])
        req = self.D.d.get("extensionsRequired", [])
        if req and "extensionsUsed" not in self.D.d:
            self.r.err("UNSATISFIED_DEPENDENCY", "extensionsRequired needs extensionsUsed", "/extensionsRequired")
        for i, e in enumerate(req):
            if e not in used:
                self.r.err("UNUSED_EXTENSION_REQUIRED", f"{e} is required but not in extensionsUsed",
                           f"/extensionsRequired/{i}")
        for i, e in enumerate(used):
            if e not in KNOWN_EXT:
                self.r.info("UNSUPPORTED_EXTENSION", f"{e} isn't checked", f"/extensionsUsed/{i}")

    # ---- buffers and views
    def buffers(self):
        bufs = self.D.arr("buffers")
        for i, b in enumerate(bufs):
            ptr = f"/buffers/{i}"
            n = _num(self.r, b.get("byteLength"), ptr + "/byteLength", 1, required=True, integer=True)
            if i == 0 and "uri" not in b:
                if self.bin is None:
                    self.r.err("BUFFER_MISSING_GLB_DATA", "buffer 0 has no uri and there is no BIN chunk", ptr)
                elif n is not None and n > len(self.bin):
                    self.r.err("BUFFER_GLB_CHUNK_TOO_SMALL", f"byteLength {n} > BIN chunk {len(self.bin)}", ptr)
                elif n is not None and len(self.bin) - n > 3:
                    self.r.warn("BUFFER_GLB_CHUNK_TOO_BIG", f"the BIN chunk is {len(self.bin) - n} bytes longer "
                                "than buffer 0", ptr)
            elif "uri" not in b:
                self.r.err("BUFFER_MISSING_GLB_DATA", "only buffer 0 can use the BIN chunk", ptr)
            else:
                self.r.info("EXTERNAL_RESOURCE", "buffer data outside the .glb isn't checked", ptr + "/uri")
        for i, v in enumerate(self.D.arr("bufferViews")):
            ptr = f"/bufferViews/{i}"
            b = self.D.get("buffers", v.get("buffer"), ptr + "/buffer")
            off = _num(self.r, v.get("byteOffset", 0), ptr + "/byteOffset", 0, integer=True)
            ln = _num(self.r, v.get("byteLength"), ptr + "/byteLength", 1, required=True, integer=True)
            st = v.get("byteStride")
            if st is not None:
                st = _num(self.r, st, ptr + "/byteStride", 4, 252, integer=True)
                if st is not None and st % 4:
                    self.r.err("VALUE_MULTIPLE_OF", f"byteStride {st} isn't a multiple of 4", ptr + "/byteStride")
                    st = None
            tg = v.get("target")
            if tg is not None and tg not in (ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER):
                self.r.err("VALUE_NOT_IN_LIST", f"target {tg} isn't 34962 or 34963", ptr + "/target")
            if b is None or off is None or ln is None:
                continue
            blen = b.get("byteLength", 0)
            if off + ln > blen:
                self.r.err("BUFFER_VIEW_TOO_LONG", f"view ends at {off + ln}, buffer is {blen} bytes", ptr)
                continue
            if v.get("buffer") == 0 and "uri" not in b and self.bin is not None and off + ln <= len(self.bin):
                self.views[i] = (off, ln, st)

    # ---- accessors
    def accessor_meta(self, i: int, ptr: str) -> dict | None:
        a = self.D.get("accessors", i, ptr)
        if a is not None:
            self.used["accessors"].add(i)
        return a

    def accessors(self):
        for i, a in enumerate(self.D.arr("accessors")):
            self.acc_ok[i] = self._accessor(i, a)

    def _accessor(self, i: int, a: dict) -> bool:
        ptr = f"/accessors/{i}"
        ct, ty = a.get("componentType"), a.get("type")
        if ct not in CTYPES:
            self.r.err("VALUE_NOT_IN_LIST", f"componentType {ct} isn't valid", ptr + "/componentType")
            return False
        if ty not in NCOMP:
            self.r.err("VALUE_NOT_IN_LIST", f"type {ty!r} isn't valid", ptr + "/type")
            return False
        count = _num(self.r, a.get("count"), ptr + "/count", 1, required=True, integer=True)
        if count is None:
            return False
        if a.get("normalized") and ct in (5125, 5126):
            self.r.err("ACCESSOR_NORMALIZED_INVALID", "only 8 and 16 bit integers can be normalized", ptr)
        for key in ("min", "max"):
            m = a.get(key)
            if m is not None and (not isinstance(m, list) or len(m) != NCOMP[ty]):
                self.r.err("ACCESSOR_MIN_MAX_LENGTH" if isinstance(m, list) else "TYPE_MISMATCH",
                           f"{key} must have {NCOMP[ty]} numbers", f"{ptr}/{key}")
                return False
        if "sparse" in a:
            self.r.info("SPARSE_NOT_CHECKED", "sparse accessor values aren't checked", ptr + "/sparse")
        if "bufferView" not in a:
            return "sparse" in a
        vi = a["bufferView"]
        v = self.D.get("bufferViews", vi, ptr + "/bufferView")
        if v is None:
            return False
        self.used["bufferViews"].add(vi)
        size = np.dtype(CTYPES[ct]).itemsize
        elem = size * NCOMP[ty]
        off = a.get("byteOffset", 0)
        if not isinstance(off, int) or off < 0:
            self.r.err("VALUE_NOT_IN_RANGE", f"byteOffset {off!r} is invalid", ptr + "/byteOffset")
            return False
        if off % size:
            self.r.err("ACCESSOR_OFFSET_ALIGNMENT", f"byteOffset {off} isn't a multiple of {size}", ptr)
            return False
        if vi not in self.views:
            return False
        voff, vlen, stride = self.views[vi]
        if (voff + off) % size:
            self.r.err("ACCESSOR_TOTAL_OFFSET_ALIGNMENT", f"offset {voff + off} isn't a multiple of {size}", ptr)
            return False
        if stride is not None and stride < elem:
            self.r.err("ACCESSOR_SMALL_BYTESTRIDE", f"byteStride {stride} < element size {elem}", ptr)
            return False
        need = off + (stride or elem) * (count - 1) + elem
        if need > vlen:
            self.r.err("ACCESSOR_TOO_LONG", f"{count} elements need {need} bytes, the view has {vlen}", ptr)
            return False
        return True

    def values(self, i: int) -> np.ndarray | None:
        """(count, n) array of accessor i as stored (not normalized), or None if it can't be read."""
        if not self.acc_ok.get(i) or "bufferView" not in self.D.d["accessors"][i]:
            return None
        a = self.D.d["accessors"][i]
        voff, vlen, stride = self.views[a["bufferView"]]
        dt, n, count = np.dtype(CTYPES[a["componentType"]]).newbyteorder("<"), NCOMP[a["type"]], a["count"]
        start = voff + a.get("byteOffset", 0)
        elem = dt.itemsize * n
        stride = stride or elem
        if stride == elem:
            return np.frombuffer(self.bin, dt, count * n, start).reshape(count, n)
        raw = np.frombuffer(self.bin, np.uint8, stride * (count - 1) + elem, start)
        rows = np.lib.stride_tricks.as_strided(raw, (count, elem), (stride, 1))
        return np.ascontiguousarray(rows).view(dt).reshape(count, n)

    def minmax(self, i: int, vals: np.ndarray, ptr: str):
        a = self.D.d["accessors"][i]
        for key, fn, code in (("min", np.min, "ACCESSOR_MIN_MISMATCH"), ("max", np.max, "ACCESSOR_MAX_MISMATCH")):
            if key not in a:
                continue
            want = np.asarray(a[key], np.float64)
            got = fn(vals.astype(np.float64), 0)
            if a["componentType"] == 5126:
                want = want.astype(np.float32).astype(np.float64)
            bad = np.nonzero(want != got)[0]
            for c in bad[:4]:
                self.r.err(code, f"declared {key} {want[c]:.9g}, actual {got[c]:.9g}", f"{ptr}/{key}/{c}")

    # ---- meshes
    def meshes(self):
        for mi, m in enumerate(self.D.arr("meshes")):
            prims = m.get("primitives")
            if not isinstance(prims, list) or not prims:
                self.r.err("UNDEFINED_PROPERTY", "a mesh needs primitives", f"/meshes/{mi}/primitives")
                continue
            for pi, p in enumerate(prims):
                self.primitive(p, f"/meshes/{mi}/primitives/{pi}")

    def primitive(self, p: dict, ptr: str):
        attrs = p.get("attributes")
        if not isinstance(attrs, dict):
            self.r.err("UNDEFINED_PROPERTY", "a primitive needs attributes", ptr + "/attributes")
            return
        mode = p.get("mode", 4)
        if mode not in range(7):
            self.r.err("VALUE_NOT_IN_LIST", f"mode {mode} isn't valid", ptr + "/mode")
        counts, vals, texcoords = {}, {}, set()
        for name, ai in attrs.items():
            aptr = f"{ptr}/attributes/{name}"
            a = self.accessor_meta(ai, aptr)
            if a is None:
                continue
            base = name.split("_")[0] if name.split("_")[-1].isdigit() else name
            if name.startswith("_"):
                continue  # application-specific
            if base not in ATTR_FORMATS:
                self.r.err("MESH_PRIMITIVE_INVALID_ATTRIBUTE", f"{name} isn't a glTF attribute", aptr)
                continue
            if base == "TEXCOORD":
                texcoords.add(int(name.split("_")[-1]))
            fmt = (a.get("type"), a.get("componentType"), bool(a.get("normalized", False)))
            if fmt not in ATTR_FORMATS[base]:
                self.r.err("MESH_PRIMITIVE_ATTRIBUTES_ACCESSOR_INVALID_FORMAT", f"{name} can't be {fmt}", aptr)
                continue
            counts[name] = a.get("count")
            view = self.D.arr("bufferViews")[a["bufferView"]] if isinstance(a.get("bufferView"), int) and \
                a["bufferView"] < len(self.D.arr("bufferViews")) else {}
            if view.get("target", ARRAY_BUFFER) != ARRAY_BUFFER:
                self.r.err("BUFFER_VIEW_TARGET_OVERRIDE", f"{name}'s view has target {view.get('target')}", aptr)
            v = self.values(ai)
            if v is not None:
                vals[name] = (ai, v)
        if "POSITION" not in attrs:
            self.r.warn("MESH_PRIMITIVE_NO_POSITION", "the primitive has no POSITION", ptr + "/attributes")
        if len(set(counts.values())) > 1:
            self.r.err("MESH_PRIMITIVE_UNEQUAL_ACCESSOR_COUNT", f"attribute counts differ: {counts}",
                       ptr + "/attributes")
        if "TANGENT" in attrs and "NORMAL" not in attrs:
            self.r.warn("MESH_PRIMITIVE_TANGENT_WITHOUT_NORMAL", "TANGENT without NORMAL", ptr + "/attributes")
        if "TANGENT" in attrs and mode in (0,):
            self.r.warn("MESH_PRIMITIVE_TANGENT_POINTS", "TANGENT on points", ptr + "/attributes")
        for name, (ai, v) in vals.items():
            aptr = f"/accessors/{ai}"
            if v.dtype == np.float32:
                bad = ~np.isfinite(v).all(1)
                if bad.any():
                    self.r.err("ACCESSOR_INVALID_FLOAT", f"{int(bad.sum())} {name} values are NaN or infinite "
                               f"(first at {int(np.argmax(bad))})", aptr)
                    continue
            self.minmax(ai, v, aptr)
            if name == "POSITION" and ("min" not in self.D.d["accessors"][ai] or
                                       "max" not in self.D.d["accessors"][ai]):
                self.r.err("MESH_PRIMITIVE_POSITION_ACCESSOR_WITHOUT_BOUNDS", "POSITION needs min and max", aptr)
            if name in ("NORMAL", "TANGENT"):
                ln = np.linalg.norm(v[:, :3].astype(np.float64), axis=1)
                bad = np.abs(ln - 1) > UNIT_TOL
                if bad.any():
                    k = int(np.argmax(bad))
                    self.r.err("ACCESSOR_VECTOR3_NON_UNIT", f"{int(bad.sum())} {name} vectors aren't unit length "
                               f"(element {k} has length {ln[k]:.6g})", aptr)
            if name == "TANGENT":
                bad = (v[:, 3] != 1) & (v[:, 3] != -1)
                if bad.any():
                    k = int(np.argmax(bad))
                    self.r.err("ACCESSOR_INVALID_SIGN", f"{int(bad.sum())} tangent w values aren't ±1 "
                               f"(element {k}: {v[k, 3]:.6g})", aptr)
        nvert = next(iter(counts.values()), None) if len(set(counts.values())) == 1 else None
        if "indices" in p:
            self.indices(p["indices"], nvert, mode, ptr + "/indices")
        elif nvert is not None and mode == 4 and nvert % 3:
            self.r.warn("MESH_PRIMITIVE_INCOMPATIBLE_MODE", f"{nvert} vertices isn't a multiple of 3", ptr)
        if "material" in p:
            mat = self.D.get("materials", p["material"], ptr + "/material")
            if mat is not None:
                self.used["materials"].add(p["material"])
                for key, tptr, tc in self.texture_infos(mat, f"/materials/{p['material']}"):
                    if tc not in texcoords:
                        self.r.err("MESH_PRIMITIVE_TOO_FEW_TEXCOORDS", f"{key} uses TEXCOORD_{tc}, the primitive "
                                   f"has {sorted(texcoords) or 'none'}", ptr + "/material")

    def indices(self, ai, nvert, mode, ptr):
        a = self.accessor_meta(ai, ptr)
        if a is None:
            return
        if a.get("type") != "SCALAR" or a.get("componentType") not in (5121, 5123, 5125) or a.get("normalized"):
            self.r.err("MESH_PRIMITIVE_INDICES_ACCESSOR_INVALID_FORMAT", "indices must be unsigned int scalars", ptr)
            return
        vi = a.get("bufferView")
        if isinstance(vi, int) and vi < len(self.D.arr("bufferViews")):
            v = self.D.arr("bufferViews")[vi]
            if v.get("byteStride") is not None:
                self.r.err("MESH_PRIMITIVE_INDICES_ACCESSOR_WITH_BYTESTRIDE", "an index view has byteStride", ptr)
            if v.get("target", ELEMENT_ARRAY_BUFFER) != ELEMENT_ARRAY_BUFFER:
                self.r.err("BUFFER_VIEW_TARGET_OVERRIDE", f"the index view has target {v.get('target')}", ptr)
        if mode == 4 and a.get("count", 0) % 3:
            self.r.warn("MESH_PRIMITIVE_INCOMPATIBLE_MODE", f"{a.get('count')} indices isn't a multiple of 3", ptr)
        vals = self.values(ai)
        if vals is None:
            return
        idx = vals[:, 0].astype(np.int64)
        self.minmax(ai, vals, f"/accessors/{ai}")
        restart = {5121: 255, 5123: 65535, 5125: 4294967295}[a["componentType"]]
        if (idx == restart).any():
            self.r.err("ACCESSOR_INDEX_PRIMITIVE_RESTART", f"index value {restart} is the primitive restart value",
                       f"/accessors/{ai}")
        if nvert is not None:
            bad = (idx >= nvert) & (idx != restart)
            if bad.any():
                k = int(np.argmax(bad))
                self.r.err("ACCESSOR_INDEX_OOB", f"{int(bad.sum())} indices are >= the vertex count {nvert} "
                           f"(element {k} is {idx[k]})", f"/accessors/{ai}")
        if mode == 4 and len(idx) % 3 == 0 and len(idx):
            t = idx.reshape(-1, 3)
            deg = (t[:, 0] == t[:, 1]) | (t[:, 1] == t[:, 2]) | (t[:, 0] == t[:, 2])
            if deg.any():
                self.r.info("ACCESSOR_INDEX_TRIANGLE_DEGENERATE", f"{int(deg.sum())} triangles repeat a vertex",
                            f"/accessors/{ai}")

    # ---- materials, textures, images
    def texture_infos(self, m: dict, ptr: str):
        pbr = m.get("pbrMetallicRoughness", {})
        for owner, key, optr in ((pbr, "baseColorTexture", ptr + "/pbrMetallicRoughness"),
                                 (pbr, "metallicRoughnessTexture", ptr + "/pbrMetallicRoughness"),
                                 (m, "normalTexture", ptr), (m, "occlusionTexture", ptr),
                                 (m, "emissiveTexture", ptr)):
            if key in owner and isinstance(owner[key], dict):
                yield key, f"{optr}/{key}", owner[key].get("texCoord", 0)

    def materials(self):
        for i, m in enumerate(self.D.arr("materials")):
            ptr = f"/materials/{i}"
            pbr = m.get("pbrMetallicRoughness", {})
            bc = pbr.get("baseColorFactor")
            if bc is not None:
                if not isinstance(bc, list) or len(bc) != 4:
                    self.r.err("ARRAY_LENGTH_NOT_IN_LIST", "baseColorFactor needs 4 numbers",
                               ptr + "/pbrMetallicRoughness/baseColorFactor")
                else:
                    for c, x in enumerate(bc):
                        _num(self.r, x, f"{ptr}/pbrMetallicRoughness/baseColorFactor/{c}", 0, 1)
            for key in ("metallicFactor", "roughnessFactor"):
                _num(self.r, pbr.get(key), f"{ptr}/pbrMetallicRoughness/{key}", 0, 1)
            ef = m.get("emissiveFactor")
            if ef is not None:
                if not isinstance(ef, list) or len(ef) != 3:
                    self.r.err("ARRAY_LENGTH_NOT_IN_LIST", "emissiveFactor needs 3 numbers", ptr + "/emissiveFactor")
                else:
                    for c, x in enumerate(ef):
                        _num(self.r, x, f"{ptr}/emissiveFactor/{c}", 0)
            _num(self.r, m.get("normalTexture", {}).get("scale"), ptr + "/normalTexture/scale")
            _num(self.r, m.get("occlusionTexture", {}).get("strength"), ptr + "/occlusionTexture/strength", 0, 1)
            if m.get("alphaMode", "OPAQUE") not in ("OPAQUE", "MASK", "BLEND"):
                self.r.err("VALUE_NOT_IN_LIST", f"alphaMode {m.get('alphaMode')!r} isn't valid", ptr + "/alphaMode")
            for key, tptr, tc in self.texture_infos(m, ptr):
                _num(self.r, tc, tptr + "/texCoord", 0, integer=True)
                ti = m.get(key, (pbr.get(key) or {})).get("index") if key in m else pbr[key].get("index")
                if ti is None:
                    self.r.err("UNDEFINED_PROPERTY", "a texture reference needs index", tptr + "/index")
                elif self.D.get("textures", ti, tptr + "/index") is not None:
                    self.used["textures"].add(ti)

    def textures(self):
        for i, t in enumerate(self.D.arr("textures")):
            ptr = f"/textures/{i}"
            if "sampler" in t and self.D.get("samplers", t["sampler"], ptr + "/sampler") is not None:
                self.used["samplers"].add(t["sampler"])
            if "source" in t and self.D.get("images", t["source"], ptr + "/source") is not None:
                self.used["images"].add(t["source"])
        for i, s in enumerate(self.D.arr("samplers")):
            ptr = f"/samplers/{i}"
            for key, ok in (("magFilter", (9728, 9729)), ("minFilter", (9728, 9729, 9984, 9985, 9986, 9987)),
                            ("wrapS", (33071, 33648, 10497)), ("wrapT", (33071, 33648, 10497))):
                if key in s and s[key] not in ok:
                    self.r.err("VALUE_NOT_IN_LIST", f"{key} {s[key]} isn't valid", f"{ptr}/{key}")

    def images(self):
        for i, im in enumerate(self.D.arr("images")):
            ptr = f"/images/{i}"
            if "uri" in im:
                if "bufferView" in im:
                    self.r.err("ONE_OF_MISMATCH", "an image has both uri and bufferView", ptr)
                elif not str(im["uri"]).startswith("data:"):
                    self.r.info("EXTERNAL_RESOURCE", "image files outside the .glb aren't checked", ptr + "/uri")
                continue
            vi = im.get("bufferView")
            if vi is None:
                self.r.err("UNDEFINED_PROPERTY", "an image needs uri or bufferView", ptr)
                continue
            if self.D.get("bufferViews", vi, ptr + "/bufferView") is None:
                continue
            self.used["bufferViews"].add(vi)
            mime = im.get("mimeType")
            if mime is None:
                self.r.err("UNDEFINED_PROPERTY", "an image in a bufferView needs mimeType", ptr + "/mimeType")
            if vi not in self.views:
                continue
            off, ln, _ = self.views[vi]
            head = bytes(self.bin[off:off + min(ln, 32)])
            fmt = ("image/png" if head.startswith(b"\x89PNG\r\n\x1a\n") else
                   "image/jpeg" if head.startswith(b"\xff\xd8\xff") else
                   "image/webp" if head[:4] == b"RIFF" and head[8:12] == b"WEBP" else
                   "image/ktx2" if head.startswith(b"\xabKTX 20\xbb") else None)
            if fmt is None:
                self.r.warn("IMAGE_UNRECOGNIZED_FORMAT", "the image bytes aren't PNG, JPEG, WebP or KTX2", ptr)
            elif mime is not None and fmt != mime:
                self.r.err("IMAGE_MIME_TYPE_INVALID", f"the bytes are {fmt}, mimeType says {mime}", ptr + "/mimeType")
            elif fmt == "image/png" and len(head) >= 24:
                w, h = struct.unpack(">II", head[16:24])
                if (w & (w - 1)) or (h & (h - 1)):
                    self.r.info("IMAGE_NPOT_DIMENSIONS", f"{w}x{h} isn't a power of two", ptr)

    # ---- nodes and scenes
    def nodes(self):
        nodes = self.D.arr("nodes")
        parent: dict[int, int] = {}
        for i, n in enumerate(nodes):
            ptr = f"/nodes/{i}"
            if "mesh" in n and self.D.get("meshes", n["mesh"], ptr + "/mesh") is not None:
                self.used["meshes"].add(n["mesh"])
            if "matrix" in n:
                if any(k in n for k in ("translation", "rotation", "scale")):
                    self.r.err("NODE_MATRIX_TRS", "a node has both matrix and TRS", ptr)
                mt = n["matrix"]
                if not isinstance(mt, list) or len(mt) != 16 or not all(isinstance(x, (int, float)) for x in mt):
                    self.r.err("ARRAY_LENGTH_NOT_IN_LIST", "matrix needs 16 numbers", ptr + "/matrix")
            for key, ln in (("translation", 3), ("rotation", 4), ("scale", 3)):
                if key in n and (not isinstance(n[key], list) or len(n[key]) != ln or
                                 not all(isinstance(x, (int, float)) and math.isfinite(x) for x in n[key])):
                    self.r.err("ARRAY_LENGTH_NOT_IN_LIST", f"{key} needs {ln} finite numbers", f"{ptr}/{key}")
            q = n.get("rotation")
            if isinstance(q, list) and len(q) == 4 and all(isinstance(x, (int, float)) for x in q):
                if abs(math.sqrt(sum(x * x for x in q)) - 1) > UNIT_TOL:
                    self.r.err("ROTATION_NON_UNIT", "the rotation quaternion isn't unit length", ptr + "/rotation")
            for c, ch in enumerate(n.get("children", [])):
                if self.D.get("nodes", ch, f"{ptr}/children/{c}") is None:
                    continue
                if ch in parent:
                    self.r.err("NODE_PARENT_OVERRIDE", f"node {ch} has two parents ({parent[ch]} and {i})",
                               f"{ptr}/children/{c}")
                parent[ch] = i
        for i in range(len(nodes)):  # a loop: following parents comes back to the start
            seen, j = {i}, i
            while j in parent:
                j = parent[j]
                if j in seen:
                    self.r.err("NODE_LOOP", f"node {i} is in a loop of parents", f"/nodes/{i}")
                    break
                seen.add(j)
        scenes = self.D.arr("scenes")
        if "scene" in self.D.d:
            self.D.get("scenes", self.D.d["scene"], "/scene")
        for s, sc in enumerate(scenes):
            for k, ni in enumerate(sc.get("nodes", [])):
                if self.D.get("nodes", ni, f"/scenes/{s}/nodes/{k}") is None:
                    continue
                if ni in parent:
                    self.r.err("SCENE_NON_ROOT_NODE", f"node {ni} has a parent, so it can't be a scene root",
                               f"/scenes/{s}/nodes/{k}")
                stack = [ni]
                while stack:
                    j = stack.pop()
                    if j in self.used["nodes"]:
                        continue
                    self.used["nodes"].add(j)
                    stack += [c for c in nodes[j].get("children", []) if isinstance(c, int) and c < len(nodes)]

    def unused(self):
        for kind, used in self.used.items():
            for i in range(len(self.D.arr(kind))):
                if i not in used:
                    self.r.info("UNUSED_OBJECT", f"{kind}[{i}] isn't used", f"/{kind}/{i}")


def check_bytes(data: bytes) -> dict:
    """The report for one .glb file's bytes (see the module doc)."""
    r = _Report()
    doc, bin_ = _container(data, r)
    if doc is not None:
        c = _Checker(doc, bin_, r)
        try:
            c.asset()
            c.extensions()
            c.buffers()
            c.accessors()
            c.nodes()
            c.meshes()
            c.materials()
            c.textures()
            c.images()
            c.unused()
        except (TypeError, AttributeError, KeyError, ValueError, IndexError) as e:
            # a property of the wrong JSON type somewhere this subset doesn't check by schema
            r.err("TYPE_MISMATCH", f"the document has a property of the wrong type ({type(e).__name__}: {e})")
    return r.result()


def validate(files: list[Path], out: Path | None = None) -> dict:
    """{str(file): report} for .glb files, written to `out` as JSON if given (as gltfcheck.validate does)."""
    res = {str(f): check_bytes(Path(f).read_bytes()) for f in files}
    if out is not None:
        Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res
